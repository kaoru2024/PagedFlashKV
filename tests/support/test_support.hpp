// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — test support: deterministic fault injection, latches, store fixture.
//
// Everything in this header exists to make a concurrency invariant provable
// instead of "observed to pass". Each invariant has exactly one owning suite, and
// that mapping is asserted by the suites themselves.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "pfkv/block_pool.hpp"
#include "pfkv/storage_backend.hpp"
#include "pfkv/types.hpp"
#include "pfkv/xxhash64.hpp"

namespace pfkv::test {

// ---------------------------------------------------------------------------
// Latch: a reusable, counted door. open() releases every waiter permanently
// until close() is called. wait(deadline) reports whether the door was open.
// ---------------------------------------------------------------------------
class Latch {
 public:
  explicit Latch(bool open = false) : open_(open) {}
  void open() {
    std::lock_guard<std::mutex> lk(mu_);
    open_ = true;
    cv_.notify_all();
  }
  void close() {
    std::lock_guard<std::mutex> lk(mu_);
    open_ = false;
  }
  [[nodiscard]] bool is_open() const {
    std::lock_guard<std::mutex> lk(mu_);
    return open_;
  }
  bool wait(std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(mu_);
    return cv_.wait_for(lk, timeout, [this] { return open_; });
  }
  void wait() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this] { return open_; });
  }

 private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  bool open_ = false;
};

// Start pistol: N threads block until fire(), then all proceed.
class StartGate {
 public:
  StartGate() = default;
  void fire() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      fired_ = true;
    }
    cv_.notify_all();
  }
  void arrive_and_wait() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this] { return fired_; });
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool fired_ = false;
};

// ---------------------------------------------------------------------------
// MockBackend: an in-memory IStorageBackend with deterministic content and
// scriptable faults. Payloads are generated from the BlockId, so a data-identity
// assertion is exact and cheap.
//
// Threading: reads are executed by a single worker thread (so multiple submits
// genuinely overlap and de-duplication is observable). When sync_completion is
// enabled the read runs inline on the submitting thread instead — this keeps
// single-threaded invariants deterministic.
// ---------------------------------------------------------------------------
class MockBackend final : public IStorageBackend {
 public:
  explicit MockBackend(std::size_t block_size = kBlockSizeBytes);
  ~MockBackend() override;

 // -- IStorageBackend ------------------------------------------------------
  Error open() override;
  void close() noexcept override;
  Error submit_read(BlockId id, std::byte* dst, std::size_t len, void* ctx,
                    Completion done) override;
  bool has_block(BlockId id) const noexcept override;
  std::optional<std::uint64_t> expected_digest(BlockId id) const noexcept override;
  std::size_t block_count() const noexcept override;
  std::size_t block_size() const noexcept override;
  std::size_t io_threads() const noexcept override;
  bool is_open() const noexcept override;
  BackendKind kind() const noexcept override { return BackendKind::Buffered; }
  IoStats stats() const noexcept override;
  std::string describe() const override;

 // -- Scripting ------------------------------------------------------------
 // Registers a block and returns the payload the backend would serve.
  void add_block(BlockId id);
  void add_blocks(std::size_t count, BlockId first_id = 1);
 // Deterministic payload for id, written into out (sized block_size()).
  void fill_payload(BlockId id, std::byte* out) const;
  std::uint64_t digest_for(BlockId id) const;

  void set_fault(BlockId id, Error err); // next read fails with err
  void clear_fault(BlockId id);
  void set_short_read(BlockId id, std::size_t bytes); // reports fewer bytes
  void set_corrupt_payload(BlockId id, bool corrupt); // digest will not match
  void set_delay(BlockId id, std::chrono::milliseconds delay);
 // Delay applied to every read that has no per-id delay (lock-discipline suite).
  void set_default_delay(std::chrono::milliseconds delay);
  void set_sync_completion(bool sync);
 // Holds every completion at the door until open() — makes the "N waiters on
 // one in-flight load" window arbitrarily wide.
  Latch& completion_door() { return completion_door_; }
 // Called right before a completion is invoked; lets a test assert that no pool
 // lock is held. May be null.
  void set_pre_completion_hook(void (*fn)(void*), void* ctx);

  std::uint64_t submit_count(BlockId id) const;
  std::uint64_t total_submits() const;
  std::vector<BlockId> submitted_ids() const;

 private:
  struct Op {
    BlockId id = 0;
    std::byte* dst = nullptr;
    std::size_t len = 0;
    void* ctx = nullptr;
    Completion done = nullptr;
  };
  void worker_loop(std::stop_token st);
  void execute(Op op);

  mutable std::mutex mu_;
  std::condition_variable work_cv_;
  std::vector<Op> queue_;
  std::map<BlockId, std::uint64_t> digests_;
  std::map<BlockId, Error> faults_;
  std::map<BlockId, std::size_t> short_reads_;
  std::map<BlockId, bool> corrupt_;
  std::map<BlockId, std::chrono::milliseconds> delays_;
  std::map<BlockId, std::uint64_t> submits_;
  std::vector<BlockId> submitted_order_;
  std::chrono::milliseconds default_delay_{0};
  bool sync_completion_ = false;
  bool open_ = false;
  std::size_t block_size_;
  Latch completion_door_{true};
  void (*pre_completion_hook_)(void*) = nullptr;
  void* pre_completion_ctx_ = nullptr;
  std::jthread worker_;
  std::atomic<std::uint64_t> reads_completed_{0};
  std::atomic<std::uint64_t> read_errors_{0};
  std::atomic<std::uint64_t> bytes_read_{0};
};

// ---------------------------------------------------------------------------
// DirectIoEnvironment: probe once per process, mirror the GTEST_SKIP policy of
// On an unsupported environment the diagnostic must say which
// candidate failed and why (errno included) — a skip without a reason is a bug.
// ---------------------------------------------------------------------------
class DirectIoEnvironment {
 public:
  static const DirectIoEnvironment& instance();
  [[nodiscard]] bool supported() const noexcept { return probe_.supported; }
  [[nodiscard]] const DirectIoProbe& probe() const noexcept { return probe_; }
 // Multi-line reason suitable for GTEST_SKIP() << ...
  [[nodiscard]] const std::string& skip_reason() const noexcept { return skip_reason_; }

 private:
  DirectIoEnvironment();
  DirectIoProbe probe_;
  std::string skip_reason_;
};

// Creates a scratch directory under the first O_DIRECT-capable candidate.
std::filesystem::path make_scratch_dir(const std::string& name);

// On-disk store fixture: data file + manifest, laid out exactly like the output
// of pfkv_ingest. Used by the O_DIRECT probe suite, the pool integration
// suite and experiment 1.
struct StoreFixture {
  std::filesystem::path dir;
  std::filesystem::path data_path;
  std::filesystem::path manifest_path;
  std::size_t blocks = 0;
  std::size_t block_size = kBlockSizeBytes;
};

Result<StoreFixture> create_store(const std::filesystem::path& parent, std::size_t blocks,
                                  std::size_t block_size = kBlockSizeBytes,
                                  std::uint64_t seed = 0x7a6b);

// Reads /proc/meminfo into a simple key lookup (kB values).
Result<std::uint64_t> read_meminfo_kb(const std::string& field);
// Reads a field out of /proc/vmstat (e.g. "pgmajfault").
Result<std::uint64_t> read_vmstat(const std::string& field);

// Compact human-readable summary of pool stats for failure messages.
std::string stats_summary(const BlockPoolStats& stats);

} // namespace pfkv::test
