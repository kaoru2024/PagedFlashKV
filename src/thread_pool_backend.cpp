// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — Tier-2 storage backends: one worker-pool engine, two open(2) flag sets.
//
// Sixteen workers feed the IOPS budget and O_DIRECT stays fail-loud.
// ODirectThreadPoolBackend and BufferedThreadPoolBackend share this engine down
// to the queue and the completion trampoline on purpose: experiment 1 compares
// them, so any measured difference must come from the open flags and the page
// cache, never from a differently shaped I/O path. When open(2) refuses O_DIRECT
// the backend stays closed instead of quietly reading through the page cache.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "pfkv/storage_backend.hpp"
#include "pfkv/types.hpp"

namespace pfkv {
namespace {

using Clock = std::chrono::steady_clock;

// 64-bit copies of the frozen sizing constants: the manifest stores std::uint64_t
// offsets, and mixing those with std::size_t is where -Wconversion bugs hide.
constexpr std::uint64_t kBlockBytes64 = static_cast<std::uint64_t>(kBlockSizeBytes);
constexpr std::uint64_t kPageBytes64 = static_cast<std::uint64_t>(kPageSizeBytes);
// Largest BlockId for which id * block_size cannot wrap around.
constexpr std::uint64_t kMaxSyntheticId = (~std::uint64_t{0}) / kBlockBytes64;

// The flag set is derived from the kind in exactly one place so describe() can
// never claim a flag that open() did not actually pass.
constexpr int open_flags_for(BackendKind kind) noexcept {
  return O_RDONLY | O_CLOEXEC | (kind == BackendKind::ODirect ? O_DIRECT : 0);
}

std::string open_flag_text(int flags) {
  std::string text = "O_RDONLY|O_CLOEXEC";
  if ((flags & O_DIRECT) != 0) text += "|O_DIRECT";
  return text;
}

bool is_page_aligned(const void* ptr) noexcept {
  return (reinterpret_cast<std::uintptr_t>(ptr) &
          (static_cast<std::uintptr_t>(kPageSizeBytes) - 1u)) == 0u;
}

struct ReadOp {
  BlockId id = 0;
  std::uint64_t offset = 0;
  std::byte* dst = nullptr;
  std::size_t len = 0;
  void* ctx = nullptr;
  IStorageBackend::Completion done = nullptr;
};

// The whole implementation of both public backends. Keeping it in one class is
// what guarantees the buffered baseline differs from the O_DIRECT variant only in
// open(2) flags, which is the entire validity argument of experiment 1.
class Engine {
 public:
  Engine(BackendKind kind, BackendConfig config);
  ~Engine();

  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  Error open();
  void close() noexcept;
  Error submit(BlockId id, std::byte* dst, std::size_t len, void* ctx,
               IStorageBackend::Completion done);
  [[nodiscard]] bool has_block(BlockId id) const noexcept;
  [[nodiscard]] std::optional<std::uint64_t> expected_digest(BlockId id) const noexcept;
  [[nodiscard]] std::size_t block_count() const noexcept;
  [[nodiscard]] std::size_t block_size() const noexcept;
  [[nodiscard]] std::size_t io_threads() const noexcept;
  [[nodiscard]] bool is_open() const noexcept;
  [[nodiscard]] BackendKind kind() const noexcept { return kind_; }
  [[nodiscard]] IoStats stats() const noexcept;
  [[nodiscard]] std::string describe() const;

 private:
  [[nodiscard]] std::uint64_t offset_for(const ManifestEntry& entry) const noexcept;
  [[nodiscard]] Error validate_entry(const ManifestEntry& entry, std::uint64_t file_size) const;
  void worker_loop(std::stop_token token) noexcept;
  void execute(const ReadOp& op) noexcept;
  void shutdown_workers() noexcept;
  void fold_latency(std::uint64_t latency_ns) noexcept;
  [[nodiscard]] Error pread_failure(const ReadOp& op, int error_number) const noexcept;
  [[nodiscard]] Error short_read_failure(const ReadOp& op, std::size_t got) const noexcept;

  BackendKind kind_;
  BackendConfig config_;
  std::size_t block_size_ = kBlockSizeBytes;
  int fd_ = -1;
  Manifest manifest_{};

  mutable std::mutex mu_;
  std::condition_variable work_cv_;
  std::deque<ReadOp> queue_;
  std::vector<std::jthread> workers_;
  bool accepting_ = false; // mu_-guarded: open() succeeded and close() has not run
  bool stopping_ = false; // mu_-guarded: workers drain what is queued, then exit

  std::atomic<bool> opened_{false};
  std::atomic<bool> closed_{false};
  std::atomic<std::uint64_t> reads_submitted_{0};
  std::atomic<std::uint64_t> reads_completed_{0};
  std::atomic<std::uint64_t> read_errors_{0};
  std::atomic<std::uint64_t> bytes_read_{0};
  std::atomic<std::uint64_t> short_reads_{0};
  std::atomic<std::uint64_t> latency_ns_sum_{0};
  std::atomic<std::uint64_t> latency_ns_max_{0};
  std::atomic<std::uint64_t> queue_high_water_{0};
};

Engine::Engine(BackendKind kind, BackendConfig config)
    : kind_(kind), config_(std::move(config)) {
 // BackendConfig documents 16 threads. A zeroed aggregate must not produce a
 // backend that can never complete a read, so 0 means "use the documented
 // default" rather than an error nobody can recover from at this layer.
  if (config_.io_threads == 0) config_.io_threads = 16u;
}

Engine::~Engine() { close(); }

Error Engine::open() {
  if (opened_.load(std::memory_order_acquire)) {
    return Error(Errc::invalid_configuration, "open() was already called on this backend");
  }

  const std::string data_path = config_.data_path.string();
  const int flags = open_flags_for(kind_);
  int fd = -1;
  for (;;) {
    fd = ::open(data_path.c_str(), flags);
    if (fd >= 0) break;
    const int open_errno = errno;
    if (open_errno == EINTR) continue; // open(2) is interruptible and retry is lossless
 // "O_DIRECT is not possible here" is EINVAL on filesystems without direct I/O
 // and ENOTSUP/EOPNOTSUPP on ones that refuse it. Anything else (ENOENT,
 // EACCES, EMFILE) is an ordinary I/O error and must not be reported as a
 // capability verdict, or the caller would look for the wrong fix.
    const bool direct_io_refused =
        kind_ == BackendKind::ODirect &&
        (open_errno == EINVAL || open_errno == ENOTSUP || open_errno == EOPNOTSUPP);
 // EINVAL also means "not a regular file" (directories reject O_DIRECT), so a
 // misconfigured path must not be dressed up as a capability verdict: the caller
 // would go hunting for a different filesystem instead of fixing its config.
    if (direct_io_refused && open_errno == EINVAL) {
      struct stat path_stat {};
      if (::stat(data_path.c_str(), &path_stat) == 0 && S_ISREG(path_stat.st_mode) == 0) {
        return Error(Errc::invalid_configuration,
                     "data path \"" + data_path + "\" is not a regular file");
      }
    }
    Error err(direct_io_refused ? Errc::unsupported_direct_io : Errc::io_error,
              "open(\"" + data_path + "\", " + open_flag_text(flags) + ") failed");
    err.with_errno(open_errno, "open");
    return err;
  }

  struct stat file_stat {};
  if (::fstat(fd, &file_stat) != 0) {
    const int stat_errno = errno;
    Error err(Errc::io_error, "fstat(\"" + data_path + "\") failed");
    err.with_errno(stat_errno, "fstat");
    static_cast<void>(::close(fd));
    return err;
  }
  if (S_ISREG(file_stat.st_mode) == 0) {
    static_cast<void>(::close(fd));
    return Error(Errc::invalid_configuration,
                 "data path \"" + data_path + "\" is not a regular file");
  }
  const std::uint64_t file_size = static_cast<std::uint64_t>(file_stat.st_size);

  Result<Manifest> loaded = Manifest::load(config_.manifest_path);
  if (!loaded.ok()) {
    static_cast<void>(::close(fd));
    return loaded.error();
  }
  if (loaded.value().block_size_bytes != kBlockBytes64) {
    const std::string detail =
        "manifest block_size_bytes=" + std::to_string(loaded.value().block_size_bytes) +
        " does not match the " + std::to_string(kBlockBytes64) + " byte block this build reads";
    static_cast<void>(::close(fd));
    return Error(Errc::corrupted_manifest, detail);
  }
 // One bad entry poisons the whole store: an unaligned or truncated offset would
 // make pread(2) fail or, worse, return a silently shifted block.
  for (const ManifestEntry& entry : loaded.value().entries) {
    Error invalid = validate_entry(entry, file_size);
    if (invalid) {
      static_cast<void>(::close(fd));
      return invalid;
    }
  }

  fd_ = fd;
  bool started = true;
  std::string failure_detail;
  {
    std::lock_guard<std::mutex> lock(mu_);
    accepting_ = true;
    stopping_ = false;
    try {
      workers_.reserve(config_.io_threads);
      for (std::size_t i = 0; i < config_.io_threads; ++i) {
        workers_.emplace_back([this](std::stop_token token) { worker_loop(token); });
      }
    } catch (const std::exception& exception) {
      started = false;
      accepting_ = false;
      failure_detail = exception.what();
    }
  }
  if (!started) {
    shutdown_workers();
    static_cast<void>(::close(fd_));
    fd_ = -1;
    return Error(Errc::resource_exhausted,
                 "failed to start " + std::to_string(config_.io_threads) +
                     " I/O thread(s): " + failure_detail);
  }

  manifest_ = std::move(loaded).value();
  closed_.store(false, std::memory_order_release);
  opened_.store(true, std::memory_order_release);
  return Error{};
}

void Engine::close() noexcept {
  shutdown_workers();
  if (fd_ >= 0) {
 // Deliberately never retried on EINTR: Linux releases the descriptor even
 // when close(2) reports EINTR, so a retry could close an unrelated fd.
    static_cast<void>(::close(fd_));
    fd_ = -1;
  }
  opened_.store(false, std::memory_order_release);
  closed_.store(true, std::memory_order_release);
}

void Engine::shutdown_workers() noexcept {
  std::vector<std::jthread> workers;
  {
    std::lock_guard<std::mutex> lock(mu_);
    accepting_ = false;
    stopping_ = true;
    workers.swap(workers_);
  }
  work_cv_.notify_all();
 // Draining before joining is what makes close() lossless: stopping_ only turns
 // true after accepting_ is false, so every accepted request is already in the
 // queue and each worker exits only once the queue is empty.
  for (std::jthread& worker : workers) {
    worker.request_stop();
    if (worker.joinable()) worker.join();
  }
}

Error Engine::submit(BlockId id, std::byte* dst, std::size_t len, void* ctx,
                     IStorageBackend::Completion done) {
  if (!opened_.load(std::memory_order_acquire)) {
    return closed_.load(std::memory_order_acquire)
               ? Error(Errc::closed, "backend is closed")
               : Error(Errc::not_open, "backend has not been opened");
  }
  if (dst == nullptr) {
    return Error(Errc::invalid_argument, "destination buffer is null");
  }
 // Alignment and length are enforced for the buffered variant too: a buffered run
 // fed by unaligned buffers would silently measure memcpy instead of the device
 // and stop being a baseline for the O_DIRECT run.
  if (!is_page_aligned(dst)) {
    return Error(Errc::invalid_argument,
                 "destination buffer " + std::to_string(reinterpret_cast<std::uintptr_t>(dst)) +
                     " is not " + std::to_string(kPageBytes64) + " byte aligned");
  }
  if (len < block_size_) {
    return Error(Errc::invalid_argument,
                 "len=" + std::to_string(len) + " is smaller than block_size=" +
                     std::to_string(block_size_));
  }
  if (done == nullptr) {
    return Error(Errc::invalid_argument, "completion callback is null");
  }

 // The manifest is immutable once open() returns, so the lookup needs no lock and
 // the binary search never stretches the queue critical section.
  const ManifestEntry* entry = manifest_.find(id);
  if (entry == nullptr) {
    return Error(Errc::not_found, "block " + std::to_string(id) + " is not in the manifest");
  }

  ReadOp op;
  op.id = id;
  op.offset = offset_for(*entry);
  op.dst = dst;
  op.len = block_size_;
  op.ctx = ctx;
  op.done = done;

  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!accepting_) {
      return Error(Errc::closed, "backend stopped accepting reads");
    }
    try {
      queue_.push_back(op);
    } catch (const std::bad_alloc&) {
 // The request is rejected before it is counted, so the caller keeps its
 // failure path and no completion is owed for it.
      return Error(Errc::resource_exhausted, "I/O queue allocation failed");
    }
 // Submitted is counted under the lock, before any worker can pop, so
 // reads_completed can never appear to run ahead of reads_submitted.
    reads_submitted_.fetch_add(1, std::memory_order_relaxed);
    const std::uint64_t depth = static_cast<std::uint64_t>(queue_.size());
    std::uint64_t previous = queue_high_water_.load(std::memory_order_relaxed);
    while (depth > previous &&
           !queue_high_water_.compare_exchange_weak(previous, depth, std::memory_order_relaxed)) {
    }
  }
  work_cv_.notify_one();
  return Error{};
}

bool Engine::has_block(BlockId id) const noexcept { return manifest_.find(id) != nullptr; }

std::optional<std::uint64_t> Engine::expected_digest(BlockId id) const noexcept {
  const ManifestEntry* entry = manifest_.find(id);
  if (entry == nullptr) return std::nullopt;
  return entry->digest;
}

std::size_t Engine::block_count() const noexcept { return manifest_.size(); }

std::size_t Engine::block_size() const noexcept { return block_size_; }

std::size_t Engine::io_threads() const noexcept { return config_.io_threads; }

bool Engine::is_open() const noexcept { return opened_.load(std::memory_order_acquire); }

IoStats Engine::stats() const noexcept {
  IoStats out{};
  out.reads_submitted = reads_submitted_.load(std::memory_order_relaxed);
  out.reads_completed = reads_completed_.load(std::memory_order_relaxed);
  out.read_errors = read_errors_.load(std::memory_order_relaxed);
  out.bytes_read = bytes_read_.load(std::memory_order_relaxed);
  out.short_reads = short_reads_.load(std::memory_order_relaxed);
  out.latency_ns_sum = latency_ns_sum_.load(std::memory_order_relaxed);
  out.latency_ns_max = latency_ns_max_.load(std::memory_order_relaxed);
  out.queue_high_water = queue_high_water_.load(std::memory_order_relaxed);
  return out;
}

std::string Engine::describe() const {
  const char* type_name =
      kind_ == BackendKind::ODirect ? "ODirectThreadPoolBackend" : "BufferedThreadPoolBackend";
  std::ostringstream out;
  out << type_name << "(path=" << config_.data_path.string() << ", blocks=" << manifest_.size()
      << ", block=" << format_bytes(block_size_) << ", threads=" << config_.io_threads
      << ", flags=" << open_flag_text(open_flags_for(kind_)) << ')';
  return out.str();
}

std::uint64_t Engine::offset_for(const ManifestEntry& entry) const noexcept {
 // The synthetic store carries no per-block offsets: pfkv_ingest lays the file
 // out contiguously, so id * block_size is the offset. validate_entry() proves the
 // product cannot wrap before any request can compute it.
  return config_.use_manifest_offsets ? entry.offset_bytes : entry.id * kBlockBytes64;
}

Error Engine::validate_entry(const ManifestEntry& entry, std::uint64_t file_size) const {
  if (!config_.use_manifest_offsets && entry.id > kMaxSyntheticId) {
    return Error(Errc::corrupted_manifest, "block id " + std::to_string(entry.id) +
                                               " overflows the synthetic offset id * block_size");
  }
  const std::uint64_t offset = offset_for(entry);
  if (offset % kPageBytes64 != 0) {
    return Error(Errc::corrupted_manifest, "block " + std::to_string(entry.id) + " offset " +
                                               std::to_string(offset) + " is not " +
                                               std::to_string(kPageBytes64) + " byte aligned");
  }
  if (offset > file_size || file_size - offset < kBlockBytes64) {
    return Error(Errc::corrupted_manifest,
                 "block " + std::to_string(entry.id) + " at offset " + std::to_string(offset) +
                     " runs past the end of the " + std::to_string(file_size) + " byte data file");
  }
  return Error{};
}

void Engine::worker_loop(std::stop_token token) noexcept {
  for (;;) {
    ReadOp op;
    {
      std::unique_lock<std::mutex> lock(mu_);
 // wait() releases mu_ for the duration of the sleep; no PagedFlashKV lock is held
 // while this worker is off the CPU.
      work_cv_.wait(lock, [this, &token] {
        return stopping_ || token.stop_requested() || !queue_.empty();
      });
      if (queue_.empty()) return;
      op = queue_.front();
      queue_.pop_front();
    }
 // pread(2) and the completion callback both run with mu_ released (I4).
    execute(op);
  }
}

void Engine::execute(const ReadOp& op) noexcept {
  const Clock::time_point started = Clock::now();
  ssize_t result = -1;
  int call_errno = 0;
  for (;;) {
    result = ::pread(fd_, op.dst, op.len, static_cast<off_t>(op.offset));
    if (result >= 0) break;
    call_errno = errno;
    if (call_errno != EINTR) break;
  }
  const std::uint64_t latency_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count());

  Error err;
  std::size_t transferred = 0;
  if (result < 0) {
    err = pread_failure(op, call_errno);
    read_errors_.fetch_add(1, std::memory_order_relaxed);
  } else {
    transferred = static_cast<std::size_t>(result);
    if (transferred != op.len) {
 // A short read is a data-integrity event, not a retryable hiccup: the caller
 // must see the exact byte count so it can distinguish truncation from an
 // I/O error.
      err = short_read_failure(op, transferred);
      short_reads_.fetch_add(1, std::memory_order_relaxed);
      read_errors_.fetch_add(1, std::memory_order_relaxed);
    } else {
      bytes_read_.fetch_add(static_cast<std::uint64_t>(transferred), std::memory_order_relaxed);
    }
  }

  fold_latency(latency_ns);
  reads_completed_.fetch_add(1, std::memory_order_relaxed);
  op.done(op.ctx, err, transferred);
}

void Engine::fold_latency(std::uint64_t latency_ns) noexcept {
  latency_ns_sum_.fetch_add(latency_ns, std::memory_order_relaxed);
  std::uint64_t previous = latency_ns_max_.load(std::memory_order_relaxed);
  while (latency_ns > previous &&
         !latency_ns_max_.compare_exchange_weak(previous, latency_ns, std::memory_order_relaxed)) {
  }
}

Error Engine::pread_failure(const ReadOp& op, int error_number) const noexcept {
  try {
    Error err(Errc::io_error, "pread(block=" + std::to_string(op.id) +
                                  ", offset=" + std::to_string(op.offset) +
                                  ", len=" + std::to_string(op.len) + ") failed");
    err.with_errno(error_number, "pread");
    return err;
  } catch (const std::bad_alloc&) {
 // Formatting the detail must never break "exactly one completion per accepted
 // request", so an allocation failure degrades to a detail-less error instead of
 // std::terminate (this runs on a noexcept worker thread).
    return Error(make_error_code(Errc::io_error));
  }
}

Error Engine::short_read_failure(const ReadOp& op, std::size_t got) const noexcept {
  try {
    return Error(Errc::short_read, "pread(block=" + std::to_string(op.id) + ", offset=" +
                                       std::to_string(op.offset) + ") returned " +
                                       std::to_string(got) + " of " + std::to_string(op.len) +
                                       " bytes");
  } catch (const std::bad_alloc&) {
    return Error(make_error_code(Errc::short_read));
  }
}

} // namespace

// Thin shells: the frozen header exposes two classes, but the only difference that
// matters is the set of open(2) flags, so both forward into one engine and can never
// diverge in queueing, statistics or completion behaviour.
struct ODirectThreadPoolBackend::Impl {
  explicit Impl(BackendConfig config) : engine(BackendKind::ODirect, std::move(config)) {}
  Engine engine;
};

ODirectThreadPoolBackend::ODirectThreadPoolBackend(BackendConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

ODirectThreadPoolBackend::~ODirectThreadPoolBackend() { close(); }

Error ODirectThreadPoolBackend::open() { return impl_->engine.open(); }

void ODirectThreadPoolBackend::close() noexcept { impl_->engine.close(); }

Error ODirectThreadPoolBackend::submit_read(BlockId id, std::byte* dst, std::size_t len, void* ctx,
                                            Completion done) {
  return impl_->engine.submit(id, dst, len, ctx, done);
}

bool ODirectThreadPoolBackend::has_block(BlockId id) const noexcept {
  return impl_->engine.has_block(id);
}

std::optional<std::uint64_t> ODirectThreadPoolBackend::expected_digest(BlockId id) const noexcept {
  return impl_->engine.expected_digest(id);
}

std::size_t ODirectThreadPoolBackend::block_count() const noexcept {
  return impl_->engine.block_count();
}

std::size_t ODirectThreadPoolBackend::block_size() const noexcept {
  return impl_->engine.block_size();
}

std::size_t ODirectThreadPoolBackend::io_threads() const noexcept {
  return impl_->engine.io_threads();
}

bool ODirectThreadPoolBackend::is_open() const noexcept { return impl_->engine.is_open(); }

IoStats ODirectThreadPoolBackend::stats() const noexcept { return impl_->engine.stats(); }

std::string ODirectThreadPoolBackend::describe() const { return impl_->engine.describe(); }

struct BufferedThreadPoolBackend::Impl {
  explicit Impl(BackendConfig config) : engine(BackendKind::Buffered, std::move(config)) {}
  Engine engine;
};

BufferedThreadPoolBackend::BufferedThreadPoolBackend(BackendConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

BufferedThreadPoolBackend::~BufferedThreadPoolBackend() { close(); }

Error BufferedThreadPoolBackend::open() { return impl_->engine.open(); }

void BufferedThreadPoolBackend::close() noexcept { impl_->engine.close(); }

Error BufferedThreadPoolBackend::submit_read(BlockId id, std::byte* dst, std::size_t len, void* ctx,
                                             Completion done) {
  return impl_->engine.submit(id, dst, len, ctx, done);
}

bool BufferedThreadPoolBackend::has_block(BlockId id) const noexcept {
  return impl_->engine.has_block(id);
}

std::optional<std::uint64_t> BufferedThreadPoolBackend::expected_digest(BlockId id) const noexcept {
  return impl_->engine.expected_digest(id);
}

std::size_t BufferedThreadPoolBackend::block_count() const noexcept {
  return impl_->engine.block_count();
}

std::size_t BufferedThreadPoolBackend::block_size() const noexcept {
  return impl_->engine.block_size();
}

std::size_t BufferedThreadPoolBackend::io_threads() const noexcept {
  return impl_->engine.io_threads();
}

bool BufferedThreadPoolBackend::is_open() const noexcept { return impl_->engine.is_open(); }

IoStats BufferedThreadPoolBackend::stats() const noexcept { return impl_->engine.stats(); }

std::string BufferedThreadPoolBackend::describe() const { return impl_->engine.describe(); }

Result<std::unique_ptr<IStorageBackend>> make_backend(const BackendConfig& config) {
  std::unique_ptr<IStorageBackend> backend;
  switch (config.kind) {
    case BackendKind::ODirect:
      backend = std::make_unique<ODirectThreadPoolBackend>(config);
      break;
    case BackendKind::IoUring:
      backend = std::make_unique<IoUringBackend>(config);
      break;
    case BackendKind::Buffered:
      backend = std::make_unique<BufferedThreadPoolBackend>(config);
      break;
  }
  if (!backend) {
    return Error(Errc::invalid_configuration, "unknown BackendKind value");
  }
  return Result<std::unique_ptr<IStorageBackend>>(std::move(backend));
}

Error IStorageBackend::read_sync(BlockId id, std::byte* dst, std::size_t len) {
 // Blocking convenience for pfkv_ingest and experiment 1 teardown.
 //
 // The waiter is reference counted rather than stack allocated: the caller may
 // return the instant "done" becomes visible, and destroying the condition
 // variable while a backend thread is still inside notify_all() is a real
 // use-after-destroy (TSan caught exactly that). The completion therefore holds
 // its own reference across the notify, and the last owner destroys the state.
  struct Waiter {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    Error err{};
  };

  struct Ctx {
    std::shared_ptr<Waiter> waiter;

    static void complete(void* raw, const Error& err, std::size_t /*bytes_read*/) noexcept {
      auto* ctx = static_cast<Ctx*>(raw);
      std::shared_ptr<Waiter> waiter = ctx->waiter; // outlives notify_all()
      {
        std::lock_guard<std::mutex> lock(waiter->mu);
        waiter->err = err;
        waiter->done = true;
      }
      waiter->cv.notify_all();
      delete ctx;
    }
  };

  auto ctx = std::make_unique<Ctx>();
  ctx->waiter = std::make_shared<Waiter>();
  const std::shared_ptr<Waiter> waiter = ctx->waiter;

  const Error submit_error = submit_read(id, dst, len, ctx.get(), &Ctx::complete);
  if (submit_error) return submit_error; // nothing was enqueued: ctx dies with the unique_ptr
  ctx.release(); // the completion owns it from here on

  std::unique_lock<std::mutex> lock(waiter->mu);
  waiter->cv.wait(lock, [&waiter] { return waiter->done; });
  return waiter->err;
}

} // namespace pfkv
