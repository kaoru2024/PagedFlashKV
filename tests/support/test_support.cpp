// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — test support implementation: mock backend, O_DIRECT environment, store fixture.
//
// The mock backend is the only place in the tree where a read can be made to fail
// on demand, so it is deliberately literal about the backend contract: every
// accepted submission gets exactly one completion, the payload is materialised
// outside the mutex, and no lock is held while the completion door or a delay is
// being waited on (invariant I4 would otherwise be violated by the *fixture*).

#include "support/test_support.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "pfkv/xxhash64.hpp"

namespace pfkv::test {

namespace {

// Payload rule shared by MockBackend and create_store: the first word is the
// little-endian BlockId, everything after it is a SplitMix64 stream seeded with
// (id ^ seed).
//
// The id word keeps a block identifiable in a hexdump without knowing the
// generator. The stream is what makes the payload usable as a benchmark input: a
// block that is mostly zero bytes can be compressed or de-duplicated inside the
// SSD controller, and experiment 1 must measure the device, not its inline
// compression. SplitMix64 is used instead of XXH64 because it is one multiply per
// 8 bytes rather than a full hash pass over 256 KiB.
std::string hex64(std::uint64_t value) {
  char buffer[20];
  std::snprintf(buffer, sizeof(buffer), "0x%016llx", static_cast<unsigned long long>(value));
  return buffer;
}

void store_le64(std::byte* dst, std::uint64_t value) noexcept {
  for (unsigned i = 0; i < 8; ++i) {
    dst[i] = static_cast<std::byte>((value >> (8u * i)) & 0xFFu);
  }
}

// SplitMix64 (Steele/Lea/Flood): fixed, portable, and short enough to keep the
// generator auditable - the payload only has to be deterministic and incompressible.
std::uint64_t splitmix64_next(std::uint64_t& state) noexcept {
  state += 0x9E3779B97F4A7C15ull;
  std::uint64_t mixed = state;
  mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ull;
  mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBull;
  return mixed ^ (mixed >> 31);
}

void fill_block_pattern(BlockId id, std::uint64_t seed, std::size_t block_size,
                        std::byte* out) noexcept {
  std::byte stamp[8];
  store_le64(stamp, id);
  const std::size_t stamp_bytes = block_size < 8 ? block_size : 8;
  std::memcpy(out, stamp, stamp_bytes);
  if (block_size <= 8) {
    return;
  }

  std::uint64_t state = id ^ seed;
  std::size_t off = 8;
  for (; off + 8 <= block_size; off += 8) {
    store_le64(out + off, splitmix64_next(state));
  }
  if (off < block_size) {
 // A block size that is not a multiple of 8 still gets stream bytes, never zero
 // padding, so the tail cannot be compressed either.
    std::byte tail[8];
    store_le64(tail, splitmix64_next(state));
    std::memcpy(out + off, tail, block_size - off);
  }
}

// A one-line POSIX failure with the syscall name and errno preserved: a test that
// fails on EINVAL because the filesystem ignores O_DIRECT must say so, not just
// "open failed".
Error posix_error(Errc code, const char* what, int err) {
  Error failure(code, what);
  failure.with_errno(err, what);
  return failure;
}

class ScopedFd {
 public:
  explicit ScopedFd(int fd) noexcept : fd_(fd) {}
  ~ScopedFd() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }

  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;

  [[nodiscard]] int get() const noexcept { return fd_; }

 private:
  int fd_;
};

Result<void> write_all_at(int fd, const std::byte* data, std::size_t len, std::uint64_t offset,
                          const char* what) {
  std::size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pwrite(fd, data + done, len - done,
                               static_cast<off_t>(offset + static_cast<std::uint64_t>(done)));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return posix_error(Errc::io_error, what, errno);
    }
    if (n == 0) {
      return Error(Errc::io_error, std::string(what) + ": pwrite returned 0");
    }
    done += static_cast<std::size_t>(n);
  }
  return Result<void>{};
}

Result<void> read_all_at(int fd, std::byte* data, std::size_t len, std::uint64_t offset,
                         const char* what) {
  std::size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pread(fd, data + done, len - done,
                              static_cast<off_t>(offset + static_cast<std::uint64_t>(done)));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return posix_error(Errc::io_error, what, errno);
    }
    if (n == 0) {
      return Error(Errc::short_read, std::string(what) + ": file ended after " +
                                        std::to_string(offset + static_cast<std::uint64_t>(done)) +
                                        " bytes");
    }
    done += static_cast<std::size_t>(n);
  }
  return Result<void>{};
}

Result<std::string> read_proc_file(const char* path, const char* what) {
  const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return posix_error(Errc::io_error, what, errno);
  }
  ScopedFd guard(fd);

  std::string text;
  char buffer[4096];
  for (;;) {
    const ssize_t n = ::read(fd, buffer, sizeof(buffer));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return posix_error(Errc::io_error, what, errno);
    }
    if (n == 0) {
      break;
    }
    text.append(buffer, static_cast<std::size_t>(n));
  }
  return text;
}

// /proc/meminfo lines look like "MemAvailable:   12345 kB" and /proc/vmstat lines
// like "pgmajfault 12345"; both reduce to "name[,:] <integer>", so one parser
// serves both and the unit (kB) is the caller's business.
std::optional<std::uint64_t> find_proc_field(std::string_view text, std::string_view field) {
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t eol = text.find('\n', pos);
    if (eol == std::string_view::npos) {
      eol = text.size();
    }
    const std::string_view line = text.substr(pos, eol - pos);
    pos = eol + 1;

    const std::size_t split = line.find_first_of(" \t");
    std::string_view name = line.substr(0, split);
    if (!name.empty() && name.back() == ':') {
      name.remove_suffix(1);
    }
    if (name != field) {
      continue;
    }
    std::size_t value_begin = (split == std::string_view::npos) ? line.size()
                                                               : line.find_first_not_of(" \t", split);
    if (value_begin == std::string_view::npos) {
      return std::nullopt;
    }
    const std::size_t value_end = line.find_first_of(" \t", value_begin);
    const std::string_view number =
        line.substr(value_begin, value_end == std::string_view::npos ? std::string_view::npos
                                                                    : value_end - value_begin);
    std::uint64_t value = 0;
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size()) {
      return std::nullopt;
    }
    return value;
  }
  return std::nullopt;
}

Result<std::uint64_t> lookup_proc_field(const char* path, const char* what,
                                        const std::string& field) {
  const Result<std::string> text = read_proc_file(path, what);
  if (!text.ok()) {
    return text.error();
  }
  const std::optional<std::uint64_t> value = find_proc_field(text.value(), field);
  if (!value.has_value()) {
    return Error(Errc::not_found, std::string("no field \"") + field + "\" in " + path);
  }
  return *value;
}

std::string describe_env(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) {
    return "<unset>";
  }
  if (*value == '\0') {
    return "<empty>";
  }
  return std::string(value);
}

// The probe result is process-wide so every suite in one test binary agrees on
// where the store lives; a second probe inside a fixture would additionally cost
// a 256 KiB O_DIRECT write+read per suite.
std::once_flag g_direct_io_once;
const DirectIoEnvironment* g_direct_io = nullptr;

} // namespace

MockBackend::MockBackend(std::size_t block_size)
    : block_size_(block_size == 0 ? kBlockSizeBytes : block_size) {
 // Started here rather than in the member-init list: the loop touches members
 // declared after the thread object, so the thread must not exist before the
 // whole object is built.
  worker_ = std::jthread([this](std::stop_token stop) { worker_loop(stop); });
}

MockBackend::~MockBackend() { close(); }

Error MockBackend::open() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    open_ = true;
  }
 // close() joins the worker; reopen has to revive it so a test can run two
 // independent phases against one backend instance.
  if (!worker_.joinable()) {
    worker_ = std::jthread([this](std::stop_token stop) { worker_loop(stop); });
  }
  return Error{};
}

void MockBackend::close() noexcept {
  {
    std::lock_guard<std::mutex> lock(mu_);
    open_ = false;
  }
  work_cv_.notify_all();
  worker_.request_stop();
  work_cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
}

Error MockBackend::submit_read(BlockId id, std::byte* dst, std::size_t len, void* ctx,
                               Completion done) {
  if (dst == nullptr) {
    return Error(Errc::invalid_argument, "MockBackend::submit_read: null destination buffer");
  }
  if (done == nullptr) {
    return Error(Errc::invalid_argument, "MockBackend::submit_read: null completion");
  }

  Op op;
  op.id = id;
  op.dst = dst;
  op.len = len;
  op.ctx = ctx;
  op.done = done;

  bool run_inline = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!open_) {
      return Error(Errc::not_open, "MockBackend::submit_read before open() or after close()");
    }
    if (digests_.find(id) == digests_.end()) {
      return Error(Errc::not_found, "MockBackend::submit_read: unknown block " + std::to_string(id));
    }
    if (len < block_size_) {
      return Error(Errc::invalid_argument,
                   "MockBackend::submit_read: destination of " + std::to_string(len) +
                       " bytes is smaller than the " + std::to_string(block_size_) +
                       "-byte block");
    }
    ++submits_[id];
    submitted_order_.push_back(id);
    run_inline = sync_completion_;
    if (!run_inline) {
      queue_.push_back(op);
    }
  }

  if (run_inline) {
    execute(op);
    return Error{};
  }
  work_cv_.notify_one();
  return Error{};
}

bool MockBackend::has_block(BlockId id) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return digests_.find(id) != digests_.end();
}

std::optional<std::uint64_t> MockBackend::expected_digest(BlockId id) const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = digests_.find(id);
  if (it == digests_.end()) {
    return std::nullopt;
  }
  return it->second;
}

std::size_t MockBackend::block_count() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return digests_.size();
}

std::size_t MockBackend::block_size() const noexcept { return block_size_; }

std::size_t MockBackend::io_threads() const noexcept { return 1; }

bool MockBackend::is_open() const noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  return open_;
}

IoStats MockBackend::stats() const noexcept {
  IoStats out;
  {
    std::lock_guard<std::mutex> lock(mu_);
    out.reads_submitted = static_cast<std::uint64_t>(submitted_order_.size());
  }
  out.reads_completed = reads_completed_.load(std::memory_order_relaxed);
  out.read_errors = read_errors_.load(std::memory_order_relaxed);
  out.bytes_read = bytes_read_.load(std::memory_order_relaxed);
 // latency_ns_sum / latency_ns_max / queue_high_water / short_reads have no
 // storage in the frozen header; the mock exists for fault injection, not for
 // statistics, so they stay zero rather than being faked.
  return out;
}

std::string MockBackend::describe() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::ostringstream out;
  out << "MockBackend{blocks=" << digests_.size() << " block_size=" << format_bytes(block_size_)
      << " sync_completion=" << (sync_completion_ ? "on" : "off") << " queued=" << queue_.size()
      << " submitted=" << submitted_order_.size() << '}';
  return out.str();
}

void MockBackend::add_block(BlockId id) {
 // Hash before taking the lock: the digest covers 256 KiB and the lock is the
 // thing every submit wants.
  std::vector<std::byte> payload(block_size_);
  fill_block_pattern(id, 0, block_size_, payload.data());
  const std::uint64_t digest = xxh64(payload.data(), payload.size());
  std::lock_guard<std::mutex> lock(mu_);
  digests_[id] = digest;
}

void MockBackend::add_blocks(std::size_t count, BlockId first_id) {
  for (std::size_t i = 0; i < count; ++i) {
    add_block(first_id + static_cast<BlockId>(i));
  }
}

void MockBackend::fill_payload(BlockId id, std::byte* out) const {
  fill_block_pattern(id, 0, block_size_, out);
}

std::uint64_t MockBackend::digest_for(BlockId id) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = digests_.find(id);
  return it == digests_.end() ? 0 : it->second;
}

void MockBackend::set_fault(BlockId id, Error err) {
  std::lock_guard<std::mutex> lock(mu_);
  faults_[id] = std::move(err);
}

void MockBackend::clear_fault(BlockId id) {
  std::lock_guard<std::mutex> lock(mu_);
  faults_.erase(id);
}

void MockBackend::set_short_read(BlockId id, std::size_t bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  short_reads_[id] = bytes;
}

void MockBackend::set_corrupt_payload(BlockId id, bool corrupt) {
 // Sticky, unlike the one-shot faults: corruption is a property of the bytes on
 // the "device", so a retry must see it again until the test clears it.
  std::lock_guard<std::mutex> lock(mu_);
  corrupt_[id] = corrupt;
}

void MockBackend::set_delay(BlockId id, std::chrono::milliseconds delay) {
  std::lock_guard<std::mutex> lock(mu_);
  delays_[id] = delay;
}

void MockBackend::set_default_delay(std::chrono::milliseconds delay) {
  std::lock_guard<std::mutex> lock(mu_);
  default_delay_ = delay;
}

void MockBackend::set_sync_completion(bool sync) {
  std::lock_guard<std::mutex> lock(mu_);
  sync_completion_ = sync;
}

void MockBackend::set_pre_completion_hook(void (*fn)(void*), void* ctx) {
  std::lock_guard<std::mutex> lock(mu_);
  pre_completion_hook_ = fn;
  pre_completion_ctx_ = ctx;
}

std::uint64_t MockBackend::submit_count(BlockId id) const {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = submits_.find(id);
  return it == submits_.end() ? 0 : it->second;
}

std::uint64_t MockBackend::total_submits() const {
  std::lock_guard<std::mutex> lock(mu_);
  return static_cast<std::uint64_t>(submitted_order_.size());
}

std::vector<BlockId> MockBackend::submitted_ids() const {
  std::lock_guard<std::mutex> lock(mu_);
  return submitted_order_;
}

void MockBackend::worker_loop(std::stop_token stop) {
  for (;;) {
    Op op;
    {
      std::unique_lock<std::mutex> lock(mu_);
      work_cv_.wait(lock, [this, &stop] { return stop.stop_requested() || !queue_.empty(); });
      if (queue_.empty()) {
        return;
      }
      op = queue_.front();
      queue_.erase(queue_.begin());
    }
    execute(op);
  }
}

void MockBackend::execute(Op op) {
  Error planned_error{};
  std::size_t reported = block_size_;
  bool have_fault = false;
  bool have_short = false;
  bool corrupt = false;
  std::chrono::milliseconds delay{0};
  void (*hook)(void*) = nullptr;
  void* hook_ctx = nullptr;
  {
    std::lock_guard<std::mutex> lock(mu_);
    const auto fault = faults_.find(op.id);
    if (fault != faults_.end()) {
      planned_error = fault->second;
      have_fault = true;
      faults_.erase(fault); // one-shot: a re-armed read sees a healthy block again
    }
    const auto short_read = short_reads_.find(op.id);
    if (short_read != short_reads_.end()) {
      have_short = true;
      reported = std::min(short_read->second, block_size_);
      short_reads_.erase(short_read);
    }
    const auto corrupt_it = corrupt_.find(op.id);
    if (corrupt_it != corrupt_.end()) {
      corrupt = corrupt_it->second;
    }
    const auto delay_it = delays_.find(op.id);
    delay = (delay_it != delays_.end()) ? delay_it->second : default_delay_;
    hook = pre_completion_hook_;
    hook_ctx = pre_completion_ctx_;
  }

  if (delay.count() > 0) {
    std::this_thread::sleep_for(delay);
  }

  if (!have_fault) {
    if (have_short) {
 // A real short pread leaves the tail of the destination untouched; copying
 // only the prefix keeps a caller that ignores the error from reading bytes
 // the "device" never delivered.
      std::vector<std::byte> payload(block_size_);
      fill_payload(op.id, payload.data());
      std::memcpy(op.dst, payload.data(), reported);
    } else {
      fill_payload(op.id, op.dst);
      if (corrupt) {
 // One flipped bit keeps the block plausible and only the digest wrong, so
 // the pool's own verifier - not the mock - is what must catch it.
        op.dst[block_size_ - 1] ^= std::byte{0xFF};
      }
    }
  }

  Error error = planned_error;
  if (have_short && !have_fault) {
    error = Error(Errc::short_read, "MockBackend: short read of " + std::to_string(reported) +
                                        " of " + std::to_string(block_size_) + " bytes");
  }

 // The door is deliberately outside the lock: it exists so a test can hold N
 // waiters inside the pool's LOADING window, and the pool must be free to
 // register them while we sit here.
  completion_door_.wait();
  if (hook != nullptr) {
    hook(hook_ctx);
  }

  reads_completed_.fetch_add(1, std::memory_order_relaxed);
  if (error) {
    read_errors_.fetch_add(1, std::memory_order_relaxed);
  }
  if (!have_fault) {
    bytes_read_.fetch_add(static_cast<std::uint64_t>(reported), std::memory_order_relaxed);
  }
  op.done(op.ctx, error, reported);
}

const DirectIoEnvironment& DirectIoEnvironment::instance() {
 // Deliberately never destroyed: the probe result stays valid for the life of the
 // process, and a static destructor here could run after a suite's own statics.
 // The pointer lives in the data segment, so LeakSanitizer sees it as reachable.
  std::call_once(g_direct_io_once, [] { g_direct_io = new DirectIoEnvironment(); });
  return *g_direct_io;
}

DirectIoEnvironment::DirectIoEnvironment() : probe_(probe_direct_io_default()) {
  std::ostringstream out;
  out << (probe_.supported ? "O_DIRECT support: SUPPORTED" : "O_DIRECT support: UNSUPPORTED");
  out << "\n  env consulted: PFKV_TEST_DIR=" << describe_env("PFKV_TEST_DIR")
      << " RUNNER_TEMP=" << describe_env("RUNNER_TEMP");
  out << "\n  candidates (in probe order):";
  for (const std::filesystem::path& candidate : direct_io_probe_candidates()) {
    out << ' ' << candidate.string();
  }
  out << "\n  chosen dir: " << (probe_.dir.empty() ? std::string("<none>") : probe_.dir.string());
  out << "\n  alignments: mem=" << probe_.mem_align << " offset=" << probe_.offset_align;
  if (probe_.errnum != 0) {
    out << "\n  first hard failure: errno=" << probe_.errnum << " (" << std::strerror(probe_.errnum)
        << ')';
  }
  if (!probe_.detail.empty()) {
    out << "\n  detail: " << probe_.detail;
  }
  out << "\n  per-candidate matrix:\n" << probe_.matrix;
  skip_reason_ = out.str();
}

std::filesystem::path make_scratch_dir(const std::string& name) {
  static std::atomic<unsigned> sequence{0};
  const unsigned index = sequence.fetch_add(1, std::memory_order_relaxed);
  const std::string leaf = "pfkv-" + name + "-" + std::to_string(::getpid()) + "-" +
                           std::to_string(index);

 // The probe winner comes first: tests that want the store on an O_DIRECT-capable
 // filesystem get it without repeating the probe. The remaining candidates keep
 // buffered-only suites working on machines where O_DIRECT is impossible.
  std::vector<std::filesystem::path> roots;
  const DirectIoEnvironment& environment = DirectIoEnvironment::instance();
  if (environment.supported()) {
    roots.push_back(environment.probe().dir);
  }
  for (const std::filesystem::path& candidate : direct_io_probe_candidates()) {
    roots.push_back(candidate);
  }
  std::error_code temp_error;
  const std::filesystem::path temp_dir = std::filesystem::temp_directory_path(temp_error);
  if (!temp_error) {
    roots.push_back(temp_dir);
  }
  roots.emplace_back("/tmp");

  for (const std::filesystem::path& root : roots) {
    if (root.empty()) {
      continue;
    }
    std::error_code create_error;
    const std::filesystem::path dir = root / leaf;
    std::filesystem::create_directories(dir, create_error);
    if (!create_error) {
      return dir;
    }
  }

 // No error channel in the frozen signature and no usable temporary directory:
 // continuing would make every later assertion fail for an unrelated reason, so
 // fail once with the reason on stderr (same policy as allocate_or_die).
  std::fprintf(stderr, "pfkv test support: no writable scratch directory for '%s'\n",
               name.c_str());
  std::abort();
}

Result<StoreFixture> create_store(const std::filesystem::path& parent, std::size_t blocks,
                                  std::size_t block_size, std::uint64_t seed) {
  if (block_size == 0 || block_size % kPageSizeBytes != 0) {
    return Error(Errc::invalid_argument,
                 "create_store: block size must be a non-zero multiple of the " +
                     std::to_string(kPageSizeBytes) +
                     "-byte page, otherwise the store cannot be read with O_DIRECT");
  }
  if (parent.empty()) {
    return Error(Errc::invalid_argument, "create_store: empty parent directory");
  }

  static std::atomic<unsigned> sequence{0};
  StoreFixture fixture;
  fixture.dir = parent / ("store-" + std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)));
  fixture.data_path = fixture.dir / "blocks.dat";
  fixture.manifest_path = fixture.dir / "manifest.bin";
  fixture.blocks = blocks;
  fixture.block_size = block_size;

  std::error_code create_error;
  std::filesystem::create_directories(fixture.dir, create_error);
  if (create_error) {
    return Error(Errc::io_error, "create_store: cannot create " + fixture.dir.string() + ": " +
                                     create_error.message());
  }

  std::vector<ManifestEntry> entries;
  entries.reserve(blocks);
  {
    const int fd = ::open(fixture.data_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
      return posix_error(Errc::io_error, "create_store: open(blocks.dat)", errno);
    }
    ScopedFd data_fd(fd);

    std::vector<std::byte> buffer(block_size);
    for (std::size_t i = 0; i < blocks; ++i) {
 // BlockIds are 0..blocks-1 and every offset is exactly id * block_size, so
 // the fixture reads identically whether a backend uses the manifest offsets
 // or the contiguous id*block_size rule; callers never have to care.
      const BlockId id = static_cast<BlockId>(i);
      fill_block_pattern(id, seed, block_size, buffer.data());
      ManifestEntry entry;
      entry.id = id;
      entry.offset_bytes = static_cast<std::uint64_t>(i) * static_cast<std::uint64_t>(block_size);
      entry.digest = xxh64(buffer.data(), buffer.size());
      entry.flags = kManifestFlagTrusted;
      const Result<void> written =
          write_all_at(data_fd.get(), buffer.data(), block_size, entry.offset_bytes, "create_store: pwrite");
      if (!written.ok()) {
        return written.error();
      }
      entries.push_back(entry);
    }

 // One barrier after the last block is enough for a sequentially written file,
 // and it must come before the manifest: a manifest naming digests of data that
 // never reached the device is the one corruption this fixture must not create.
    if (::fdatasync(data_fd.get()) != 0) {
      return posix_error(Errc::io_error, "create_store: fdatasync(blocks.dat)", errno);
    }
  }

  {
 // Verify through a separate descriptor: the contract is about the bytes the
 // kernel kept, not about the buffer that was just handed to pwrite.
    const int fd = ::open(fixture.data_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      return posix_error(Errc::io_error, "create_store: open(blocks.dat) for verification", errno);
    }
    ScopedFd verify_fd(fd);
    std::vector<std::byte> buffer(block_size);
    for (const ManifestEntry& entry : entries) {
      const Result<void> read_back = read_all_at(verify_fd.get(), buffer.data(), block_size,
                                                 entry.offset_bytes, "create_store: pread");
      if (!read_back.ok()) {
        return read_back.error();
      }
      const std::uint64_t digest = xxh64(buffer.data(), buffer.size());
      if (digest != entry.digest) {
        return Error(Errc::checksum_mismatch,
                     "create_store: block " + std::to_string(entry.id) + " read back as " +
                         hex64(digest) + " but was written as " + hex64(entry.digest));
      }
    }
  }

  Manifest manifest;
  manifest.block_size_bytes = static_cast<std::uint64_t>(block_size);
  manifest.entries = std::move(entries);
  const Result<void> sealed = manifest.seal();
  if (!sealed.ok()) {
    return sealed.error();
  }
  const Result<void> saved = manifest.save(fixture.manifest_path);
  if (!saved.ok()) {
    return saved.error();
  }
  return fixture;
}

Result<std::uint64_t> read_meminfo_kb(const std::string& field) {
  return lookup_proc_field("/proc/meminfo", "read_meminfo_kb: open(/proc/meminfo)", field);
}

Result<std::uint64_t> read_vmstat(const std::string& field) {
  return lookup_proc_field("/proc/vmstat", "read_vmstat: open(/proc/vmstat)", field);
}

std::string stats_summary(const BlockPoolStats& stats) {
  std::ostringstream out;
  out << "acq=" << stats.acquisitions << " hit=" << stats.hits << " miss=" << stats.misses
      << " dedup=" << stats.dedup_waits << " tombstone=" << stats.tombstone_waits
      << " space=" << stats.space_waits << " evict=" << stats.evictions
      << " load_ok=" << stats.loads_ok << " load_err=" << stats.load_errors
      << " csum_err=" << stats.checksum_errors << " short=" << stats.short_reads
      << " timeout=" << stats.timeouts << " prefetch=" << stats.prefetches
      << " prefetch_skip=" << stats.prefetch_skips
      << " bytes=" << format_bytes(static_cast<std::size_t>(stats.bytes_read));
  return out.str();
}

} // namespace pfkv::test
