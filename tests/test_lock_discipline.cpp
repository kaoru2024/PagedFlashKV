// SPDX-License-Identifier: Apache-2.0
// Invariant I4 — nothing blocks while the meta-lock is held.
//
// Two independent proofs:
//  1. mechanical: every call-out (storage submit, completion, reclamation, the
//     determinism hooks) asserts that the calling thread holds no pool lock;
//  2. behavioural: an unrelated acquire and a metadata snapshot both complete
//     while another thread is stuck inside a deliberately slow read. If the
//     lock leaked into the I/O path, both would have to wait for that read.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "support/test_support.hpp"
#include "support/wait_utils.hpp"
#include "pfkv/block_pool.hpp"

namespace pfkv {
namespace {

class LockProbeReclaimer : public IBlockReclaimer {
 public:
  void reclaim_slot(std::size_t, BlockId) noexcept override {
    if (BlockPool::meta_lock_held_by_current_thread()) seen_lock_.store(true);
    ++calls_;
  }
  [[nodiscard]] bool seen_lock() const { return seen_lock_.load(); }
  [[nodiscard]] int calls() const { return calls_.load(); }

 private:
  std::atomic<bool> seen_lock_{false};
  std::atomic<int> calls_{0};
};

class RecordingHook : public IBlockPoolHook {
 public:
  void on_load_submit(std::size_t, BlockId) override { note(); ++submits_; }
  void on_load_complete(std::size_t, BlockId, const Error&) override { note(); ++completions_; }
  void on_evicting_enter(std::size_t, BlockId) override { note(); ++evict_enters_; }
  void on_evicting_leave(std::size_t, BlockId) override { note(); ++evict_leaves_; }

  [[nodiscard]] bool seen_lock() const { return seen_lock_.load(); }
  [[nodiscard]] bool all_callouts_seen() const {
    return submits_.load() > 0 && completions_.load() > 0 && evict_enters_.load() > 0 &&
           evict_leaves_.load() > 0;
  }

 private:
  void note() {
    if (BlockPool::meta_lock_held_by_current_thread()) seen_lock_.store(true);
  }
  std::atomic<bool> seen_lock_{false};
  std::atomic<int> submits_{0};
  std::atomic<int> completions_{0};
  std::atomic<int> evict_enters_{0};
  std::atomic<int> evict_leaves_{0};
};

TEST(LockDiscipline, CallOutsNeverHoldTheMetaLock) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(4, 1); // single worker: completions land on the backend thread

  RecordingHook hook;
  LockProbeReclaimer reclaimer;
  BlockPoolConfig config;
  config.slot_count = 1;
  BlockPool pool(config, backend, &reclaimer);
  pool.set_hook(&hook);

  {
    auto first = pool.acquire(1);
    ASSERT_TRUE(first.ok()) << first.error().detail;
  }
  {
    auto second = pool.acquire(2); // forces an eviction, so the reclaimer runs
    ASSERT_TRUE(second.ok()) << second.error().detail;
  }

  EXPECT_TRUE(hook.all_callouts_seen()) << "the scenario did not exercise every call-out";
  EXPECT_FALSE(hook.seen_lock()) << "a hook observed the pool meta-lock held";
  EXPECT_EQ(reclaimer.calls(), 1);
  EXPECT_FALSE(reclaimer.seen_lock()) << "reclaim_slot() ran with the pool meta-lock held";
}

TEST(LockDiscipline, SlowReadDoesNotSerializeOtherWork) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(8, 1);

  BlockPoolConfig config;
  config.slot_count = 4;
  BlockPool pool(config, backend);

 // Warm block 3 so the probe below is a pure cache hit: its latency then depends
 // only on the metadata lock, never on the backend thread.
  {
    auto warm = pool.acquire(3);
    ASSERT_TRUE(warm.ok()) << warm.error().detail;
  }
  backend.set_delay(1, std::chrono::milliseconds(400));

  std::vector<std::thread> threads;
  threads.emplace_back([&] {
    auto result = pool.acquire(1);
    EXPECT_TRUE(result.ok()) << result.error().detail;
  });
  test::ThreadJoiner joiner(threads);
  ASSERT_TRUE(test::wait_until([&] { return backend.submit_count(1) == 1; }));
  test::sleep_ms(50);

 // A hit on another block must not queue behind the 400 ms read that a
 // different thread is performing right now.
  const auto acquire_start = std::chrono::steady_clock::now();
  auto hit = pool.acquire(3);
  const auto acquire_elapsed = std::chrono::steady_clock::now() - acquire_start;
  ASSERT_TRUE(hit.ok()) << hit.error().detail;
  EXPECT_LT(acquire_elapsed, std::chrono::milliseconds(100))
      << "I4: a cache hit waited for another thread's pread";

 // Metadata access must stay latency-free while I/O is in flight.
  const auto snapshot_start = std::chrono::steady_clock::now();
  const auto snapshot = pool.snapshot();
  const auto snapshot_elapsed = std::chrono::steady_clock::now() - snapshot_start;
  EXPECT_EQ(snapshot.size(), config.slot_count);
  EXPECT_LT(snapshot_elapsed, std::chrono::milliseconds(100))
      << "I4: the metadata lock was held across the in-flight read";

  joiner.join_all();
}

TEST(LockDiscipline, ShutdownReleasesBlockedWaiters) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(4, 1);

  BlockPoolConfig config;
  config.slot_count = 1;
  BlockPool pool(config, backend);

  auto pin = pool.acquire(1); // occupies the only slot
  ASSERT_TRUE(pin.ok()) << pin.error().detail;

  std::atomic<bool> finished{false};
  std::error_code observed{};
  std::thread waiter([&] {
    auto result = pool.acquire(2);
    observed = result.ok() ? std::error_code{} : result.error().code;
    finished.store(true);
  });
  ASSERT_TRUE(test::wait_until([&] { return pool.stats().space_waits >= 1; }));

  pool.shutdown();
  waiter.join();

  EXPECT_TRUE(finished.load());
  EXPECT_EQ(observed, make_error_code(Errc::closed));

  auto rejected = pool.acquire(1);
  ASSERT_FALSE(rejected.ok());
  EXPECT_EQ(rejected.error().code, make_error_code(Errc::closed));
}

} // namespace
} // namespace pfkv
