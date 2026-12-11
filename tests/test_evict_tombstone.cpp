// SPDX-License-Identifier: Apache-2.0
// Invariant I1 (+I6) — the EVICTING tombstone.
//
// Once a victim has been flipped to EVICTING, any request for that same BlockId
// must wait for the eviction to finish and then miss anew. Resurrecting the
// half-retired slot is the failure this suite exists to make impossible: the
// assertions below prove the reload really happened by forcing the *next* read
// to fail, so a stale-data shortcut cannot pass silently.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <semaphore>
#include <thread>
#include <vector>

#include "support/test_support.hpp"
#include "support/wait_utils.hpp"
#include "pfkv/block_pool.hpp"

namespace pfkv {
namespace {

// Holds the eviction window open until the test says otherwise. Reclaim is the
// exact moment between "victim chosen" and "slot reusable", so this is the only
// deterministic place to observe the tombstone.
class BlockingReclaimer : public IBlockReclaimer {
 public:
  void reclaim_slot(std::size_t slot, BlockId id) noexcept override {
 // Only the first eviction parks. With a single-slot pool the *parked*
 // requester legitimately evicts whatever block won the race for the slot, and
 // a second parked reclamation would deadlock against the one release() the
 // test performs.
    if (!parks_first_.exchange(false, std::memory_order_acq_rel)) return;
    slot_.store(slot, std::memory_order_relaxed);
    id_.store(id, std::memory_order_relaxed);
    entered_.release(); // publish "we are inside the tombstone window"
    release_.acquire(); // keep it open until the test says otherwise
  }

  bool wait_entered(std::chrono::milliseconds timeout) { return entered_.try_acquire_for(timeout); }
  void release() { release_.release(); }
  [[nodiscard]] BlockId evicted_id() const { return id_.load(std::memory_order_relaxed); }
  [[nodiscard]] std::size_t evicted_slot() const { return slot_.load(std::memory_order_relaxed); }

 private:
  std::atomic<bool> parks_first_{true};
  std::atomic<std::size_t> slot_{0};
  std::atomic<BlockId> id_{0};
 // Semaphores rather than a condition variable: this is a one-shot doorbell, and
 // a hand-rolled cv+flag pair here only adds state the test has to keep honest.
  std::binary_semaphore entered_{0};
  std::binary_semaphore release_{0};
};

std::size_t count_state(const BlockPool& pool, BlockState state) {
  std::size_t count = 0;
  for (const auto& slot : pool.snapshot()) {
    if (slot.state == state) ++count;
  }
  return count;
}

TEST(EvictTombstone, RequestsForTheVictimParkUntilTheEvictionCompletes) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(4, 1);

  BlockingReclaimer reclaimer;
  BlockPoolConfig config;
  config.slot_count = 1; // force every acquisition through eviction
  BlockPool pool(config, backend, &reclaimer);

  {
    auto resident = pool.acquire(1);
    ASSERT_TRUE(resident.ok()) << resident.error().detail;
  }

  std::vector<std::thread> threads;
  threads.emplace_back([&] {
    auto loaded = pool.acquire(2);
    EXPECT_TRUE(loaded.ok()) << loaded.error().detail;
  });
  test::ThreadJoiner joiner(threads);
  ASSERT_TRUE(reclaimer.wait_entered(std::chrono::seconds(5))) << "eviction never started";
  EXPECT_EQ(reclaimer.evicted_id(), 1u);
  EXPECT_EQ(count_state(pool, BlockState::Evicting), 1u);

 // The victim is mid-retirement: a request for it must park, not resurrect.
  const auto started = std::chrono::steady_clock::now();
  auto blocked = pool.acquire_for(1, std::chrono::milliseconds(150));
  const auto waited = std::chrono::steady_clock::now() - started;
  ASSERT_FALSE(blocked.ok());
  EXPECT_EQ(blocked.error().code, make_error_code(Errc::timeout));
  EXPECT_GE(waited, std::chrono::milliseconds(100)) << "the request returned before the tombstone could clear";
  EXPECT_GE(pool.stats().tombstone_waits, 1u) << test::stats_summary(pool.stats());
  EXPECT_EQ(backend.submit_count(1), 1u) << "no reload may be issued while the slot is EVICTING";

  reclaimer.release();
  joiner.join_all();
  EXPECT_EQ(count_state(pool, BlockState::Evicting), 0u);
}

TEST(EvictTombstone, ParkedRequestReloadsAfterTheTombstoneClears) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(4, 1);

  BlockingReclaimer reclaimer;
  BlockPoolConfig config;
  config.slot_count = 1;
  BlockPool pool(config, backend, &reclaimer);

  {
    auto resident = pool.acquire(1);
    ASSERT_TRUE(resident.ok()) << resident.error().detail;
  }

  std::vector<std::thread> threads;
  threads.emplace_back([&] {
    auto result = pool.acquire(2);
    EXPECT_TRUE(result.ok()) << result.error().detail;
  });
  test::ThreadJoiner joiner(threads);
  ASSERT_TRUE(reclaimer.wait_entered(std::chrono::seconds(5)));

 // Arm a one-shot fault: if the pool handed back the retired bytes instead of
 // re-reading, this fault would never be observed and the assertion below fails.
  backend.set_fault(1, Error{Errc::io_error, "reload after eviction"});

  std::atomic<bool> finished{false};
  std::error_code observed{};
  threads.emplace_back([&] {
    auto result = pool.acquire(1); // must wait for the tombstone, then re-read
    observed = result.ok() ? std::error_code{} : result.error().code;
    finished.store(true);
  });

  test::sleep_ms(50);
  EXPECT_FALSE(finished.load()) << "the parked request must not complete while the slot is EVICTING";

  reclaimer.release();
  joiner.join_all();

  EXPECT_TRUE(finished.load());
  EXPECT_EQ(observed, make_error_code(Errc::io_error))
      << "the parked request must issue a fresh read (and therefore see the injected fault)";
  EXPECT_EQ(backend.submit_count(1), 2u);
}

// I6: a slot that still has a load fan-out waiting on it is not a victim, and a
// LOADING slot is never evictable at all.
TEST(EvictTombstone, InFlightLoadIsNeverSelectedAsVictim) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(4, 1);
  backend.completion_door().close();

  BlockPoolConfig config;
  config.slot_count = 1;
  BlockPool pool(config, backend);

  std::vector<std::thread> threads;
  threads.emplace_back([&] {
    auto result = pool.acquire(1);
    EXPECT_TRUE(result.ok()) << result.error().detail;
  });
  test::ThreadJoiner joiner(threads);
  ASSERT_TRUE(test::wait_until([&] { return backend.submit_count(1) == 1; }));
  threads.emplace_back([&] {
    auto result = pool.acquire(1);
    EXPECT_TRUE(result.ok()) << result.error().detail;
  });
  ASSERT_TRUE(test::wait_until([&] { return pool.stats().dedup_waits >= 1; }));

  EXPECT_EQ(count_state(pool, BlockState::Loading), 1u);
  auto blocked = pool.acquire_for(2, std::chrono::milliseconds(120));
  ASSERT_FALSE(blocked.ok());
  EXPECT_EQ(blocked.error().code, make_error_code(Errc::timeout));
  EXPECT_EQ(pool.stats().evictions, 0u) << "an in-flight load must never be evicted";
  EXPECT_EQ(backend.submit_count(2), 0u);
  EXPECT_EQ(count_state(pool, BlockState::Loading), 1u);

  backend.completion_door().open();
  joiner.join_all();

  auto after = pool.acquire(2);
  ASSERT_TRUE(after.ok()) << after.error().detail;
  EXPECT_EQ(pool.stats().evictions, 1u);
}

} // namespace
} // namespace pfkv
