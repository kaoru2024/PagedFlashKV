// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — io_uring storage backend.
//
// The thread-pool backend gives each read to a worker thread. This backend hands
// submissions to the kernel instead: one ring, one completion thread, and the
// caller only fills a submission queue entry. At 256 KiB the per-request cost is
// dominated by the device, so the interesting question is whether removing the
// thread handoff moves the QD curve at all — experiment 9 answers it.
#include "pfkv/storage_backend.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "pfkv/xxhash64.hpp"

#if PFKV_HAVE_IO_URING
#include <liburing.h>
#endif

namespace pfkv {

namespace {

std::string errno_detail(const char* what, int err) {
  return std::string(what) + ": " + std::generic_category().message(err) + " (errno=" +
         std::to_string(err) + ")";
}

} // namespace

struct IoUringBackend::Impl {
  BackendConfig config;
  int fd = -1;
  bool open = false;
  pfkv::Manifest manifest;
  std::size_t block_size = 0;

  std::atomic<std::uint64_t> submitted{0};
  std::atomic<std::uint64_t> completed{0};
  std::atomic<std::uint64_t> errors{0};
  std::atomic<std::uint64_t> bytes{0};
  std::atomic<std::uint64_t> latency_ns_sum{0};
  std::atomic<std::uint64_t> latency_ns_max{0};
  std::atomic<std::uint64_t> queue_high_water{0};

#if PFKV_HAVE_IO_URING
  struct Op {
    void* ctx = nullptr;
    Completion done = nullptr;
    std::uint64_t start_ns = 0;
  };

  io_uring ring{};
  bool ring_ready = false;
  std::mutex sq_mu; // guards the submission queue + op table
  std::vector<Op> ops;
  std::vector<std::size_t> free_slots;
  std::atomic<std::int64_t> inflight{0};
  std::atomic<bool> stopping{false};
  std::jthread completer;
  std::size_t sq_pending = 0; // prepared but not yet handed to the kernel
  std::size_t batch_threshold = 1;

  std::uint64_t now_ns() const noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
 .count());
  }

  void completion_loop(std::stop_token token) {
    while (!token.stop_requested() && !stopping.load(std::memory_order_relaxed)) {
      struct io_uring_cqe* cqe = nullptr;
      struct __kernel_timespec timeout {};
      timeout.tv_sec = 0;
      timeout.tv_nsec = 100'000'000; // 100 ms, so shutdown is not a busy wait
      const int rc = io_uring_wait_cqe_timeout(&ring, &cqe, &timeout);
      if (rc == -ETIME) continue;
      if (rc < 0) break;

 // Drain everything that is ready; one syscall per batch of completions.
      unsigned head = 0;
      unsigned count = 0;
      struct io_uring_cqe* c = nullptr;
      io_uring_for_each_cqe(&ring, head, c) {
        const std::size_t slot = static_cast<std::size_t>(c->user_data);
        if (slot >= ops.size()) {
          ++errors;
          continue;
        }
 // The slot is handed back under the submission lock: the completion thread and
 // submit_read() both touch the op table, and TSan is right that the kernel's
 // completion ordering is not a C++ happens-before edge.
        Op op;
        {
          std::lock_guard<std::mutex> lock(sq_mu);
          op = ops[slot];
          ops[slot] = Op{};
          free_slots.push_back(slot);
        }
        Error err;
        if (c->res < 0) {
          err = Error{Errc::io_error, errno_detail("io_uring read", -c->res)};
          ++errors;
        } else if (static_cast<std::size_t>(c->res) != block_size) {
          err = Error{Errc::short_read, "io_uring completed " + std::to_string(c->res) + " of " +
                                            std::to_string(block_size) + " bytes"};
        }
        const std::uint64_t elapsed = now_ns() - op.start_ns;
        latency_ns_sum += elapsed;
        std::uint64_t previous = latency_ns_max.load(std::memory_order_relaxed);
        while (elapsed > previous && !latency_ns_max.compare_exchange_weak(previous, elapsed)) {
        }
        if (!static_cast<bool>(err.code)) bytes += static_cast<std::uint64_t>(c->res);
        ++completed;
        inflight.fetch_sub(1, std::memory_order_relaxed);

        void* user_ctx = op.ctx;
        Completion done = op.done;
        if (done != nullptr) done(user_ctx, err, c->res > 0 ? static_cast<std::size_t>(c->res) : 0);
        ++count;
      }
      io_uring_cq_advance(&ring, count);
    }
  }
#endif

  Error open_impl() {
    if (open) return {};
    fd = ::open(config.data_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) {
      if (errno == EINVAL) {
        return Error{Errc::unsupported_direct_io,
                     errno_detail("open(O_DIRECT)", errno) + " for " + config.data_path.string()};
      }
      return Error{Errc::io_error, errno_detail("open", errno) + " for " + config.data_path.string()};
    }

    auto loaded = pfkv::Manifest::load(config.manifest_path);
    if (!loaded.ok()) {
      ::close(fd);
      fd = -1;
      return loaded.error();
    }
    manifest = std::move(loaded).value();
    block_size = static_cast<std::size_t>(manifest.block_size_bytes);
    if (block_size != kBlockSizeBytes) {
      ::close(fd);
      fd = -1;
      return Error{Errc::invalid_configuration, "manifest block size differs from the frozen 256 KiB"};
    }

#if !PFKV_HAVE_IO_URING
    ::close(fd);
    fd = -1;
    return Error{Errc::unsupported,
                 "this build has no liburing: rebuild with liburing-dev installed to use the io_uring backend"};
#else
    const unsigned depth = static_cast<unsigned>(std::clamp<std::size_t>(config.io_threads * 16, 32, 1024));
    const int rc = io_uring_queue_init(depth, &ring, 0);
    if (rc < 0) {
      ::close(fd);
      fd = -1;
      return Error{Errc::unsupported, errno_detail("io_uring_queue_init", -rc)};
    }
    ring_ready = true;
    batch_threshold = std::max<std::size_t>(1, config.io_batch);
    ops.assign(depth, Op{});
    free_slots.clear();
    free_slots.reserve(depth);
    for (std::size_t i = 0; i < depth; ++i) free_slots.push_back(i);
    completer = std::jthread([this](std::stop_token token) { completion_loop(token); });
    open = true;
    return {};
#endif
  }

  void close_impl() noexcept {
#if PFKV_HAVE_IO_URING
    if (ring_ready) {
      stopping.store(true, std::memory_order_relaxed);
      if (completer.joinable()) completer.request_stop();
 // Wait for in-flight reads so no completion fires after close().
      while (inflight.load(std::memory_order_relaxed) > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      if (completer.joinable()) completer.join();
      io_uring_queue_exit(&ring);
      ring_ready = false;
    }
#endif
    if (fd >= 0) ::close(fd);
    fd = -1;
    open = false;
  }
};

IoUringBackend::IoUringBackend(BackendConfig config) : impl_(std::make_unique<Impl>()) {
  impl_->config = std::move(config);
}

IoUringBackend::~IoUringBackend() { impl_->close_impl(); }

void IoUringBackend::flush() {
#if PFKV_HAVE_IO_URING
  if (!impl_->open) return;
  std::lock_guard<std::mutex> lock(impl_->sq_mu);
  if (impl_->sq_pending == 0) return;
  const int rc = io_uring_submit(&impl_->ring);
  impl_->sq_pending = 0;
  if (rc < 0) ++impl_->errors;
#endif
}

Error IoUringBackend::open() { return impl_->open_impl(); }

void IoUringBackend::close() noexcept { impl_->close_impl(); }

Error IoUringBackend::submit_read(BlockId id, std::byte* dst, std::size_t len, void* ctx,
                                  Completion done) {
 // Only the liburing branch below touches these two, so a build without liburing would
 // trip -Wunused-parameter (and -Werror) on exactly the code path CI exercises.
  (void)ctx;
  (void)done;
  if (!impl_->open) return Error{Errc::not_open, "io_uring backend is not open"};
  if (dst == nullptr || len < impl_->block_size) {
    return Error{Errc::invalid_argument, "destination buffer smaller than one block"};
  }
  if ((reinterpret_cast<std::uintptr_t>(dst) % kPageSizeBytes) != 0) {
    return Error{Errc::invalid_argument, "destination buffer is not page aligned"};
  }
  const pfkv::ManifestEntry* entry = impl_->manifest.find(id);
  if (entry == nullptr) return Error{Errc::not_found, "block " + std::to_string(id) + " is not in the manifest"};
  if ((entry->offset_bytes % kPageSizeBytes) != 0) {
    return Error{Errc::corrupted_manifest, "manifest offset for block " + std::to_string(id) + " is unaligned"};
  }

#if !PFKV_HAVE_IO_URING
  return Error{Errc::unsupported, "built without liburing"};
#else
  std::lock_guard<std::mutex> lock(impl_->sq_mu);
  if (impl_->free_slots.empty()) {
    return Error{Errc::resource_exhausted, "io_uring submission queue is full (raise io_threads)"};
  }
  struct io_uring_sqe* sqe = io_uring_get_sqe(&impl_->ring);
  if (sqe == nullptr) {
    return Error{Errc::resource_exhausted, "io_uring_get_sqe returned null"};
  }
  const std::size_t slot = impl_->free_slots.back();
  impl_->free_slots.pop_back();
  impl_->ops[slot].ctx = ctx;
  impl_->ops[slot].done = done;
  impl_->ops[slot].start_ns = impl_->now_ns();

  io_uring_prep_read(sqe, impl_->fd, dst, static_cast<unsigned>(impl_->block_size),
                     static_cast<__u64>(entry->offset_bytes));
  sqe->user_data = slot;
 // Batch submissions: calling io_uring_submit() after every prep hands the kernel
 // one request at a time, so the device queue never fills and the ring loses to a
 // thread pool by double digits. Submit when the batch is worth a syscall.
  ++impl_->sq_pending;
  if (impl_->sq_pending >= impl_->batch_threshold) {
    const int rc = io_uring_submit(&impl_->ring);
    impl_->sq_pending = 0;
    if (rc < 0) {
      impl_->free_slots.push_back(slot);
      return Error{Errc::io_error, errno_detail("io_uring_submit", -rc)};
    }
  }
  ++impl_->submitted;
  const std::int64_t depth_now = impl_->inflight.fetch_add(1, std::memory_order_relaxed) + 1;
  const std::uint64_t high = static_cast<std::uint64_t>(depth_now);
  std::uint64_t previous = impl_->queue_high_water.load(std::memory_order_relaxed);
  while (high > previous && !impl_->queue_high_water.compare_exchange_weak(previous, high)) {
  }
  return {};
#endif
}

bool IoUringBackend::has_block(BlockId id) const noexcept {
  return impl_->manifest.find(id) != nullptr;
}

std::optional<std::uint64_t> IoUringBackend::expected_digest(BlockId id) const noexcept {
  const pfkv::ManifestEntry* entry = impl_->manifest.find(id);
  if (entry == nullptr) return std::nullopt;
  return entry->digest;
}

std::size_t IoUringBackend::block_count() const noexcept { return impl_->manifest.size(); }

std::size_t IoUringBackend::block_size() const noexcept { return impl_->block_size; }

std::size_t IoUringBackend::io_threads() const noexcept {
#if PFKV_HAVE_IO_URING
  return 1; // one completion thread; the queue depth comes from the ring
#else
  return 0;
#endif
}

bool IoUringBackend::is_open() const noexcept { return impl_->open; }

IoStats IoUringBackend::stats() const noexcept {
  IoStats out;
  out.reads_submitted = impl_->submitted.load();
  out.reads_completed = impl_->completed.load();
  out.read_errors = impl_->errors.load();
  out.bytes_read = impl_->bytes.load();
  out.queue_high_water = impl_->queue_high_water.load();
  out.latency_ns_sum = impl_->latency_ns_sum.load();
  out.latency_ns_max = impl_->latency_ns_max.load();
  return out;
}

std::string IoUringBackend::describe() const {
#if PFKV_HAVE_IO_URING
  return "IoUringBackend(path=" + impl_->config.data_path.string() + ", blocks=" +
         std::to_string(impl_->manifest.size()) + ", block=" + format_bytes(impl_->block_size) +
         ", completion_threads=1, flags=O_DIRECT)";
#else
  return "IoUringBackend(unavailable: built without liburing)";
#endif
}

} // namespace pfkv