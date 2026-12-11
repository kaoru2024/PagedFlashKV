// SPDX-License-Identifier: Apache-2.0
// Invariant I2 — LOADING de-duplication.
//
// Racing misses of the same BlockId must collapse into exactly one backend read;
// every other requester attaches to that read and reuses its bytes. The proof is
// the backend's own submit counter, not the pool's self-reported statistics.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "support/test_support.hpp"
#include "support/wait_utils.hpp"
#include "pfkv/block_pool.hpp"
#include "pfkv/xxhash64.hpp"

namespace pfkv {
namespace {

struct Outcome {
  bool ok = false;
  std::error_code code{};
  std::uint64_t digest = 0;
};

TEST(LoadingDedup, ConcurrentMissesShareOneRead) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(8, 1);
  backend.completion_door().close(); // widen the fan-out window arbitrarily

  BlockPoolConfig config;
  config.slot_count = 4;
  BlockPool pool(config, backend);

  constexpr int kThreads = 8;
  test::StartGate gate;
  std::vector<Outcome> outcomes(kThreads);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&, i] {
      gate.arrive_and_wait();
      auto result = pool.acquire(7);
      outcomes[static_cast<std::size_t>(i)].ok = result.ok();
      if (result.ok()) {
        outcomes[static_cast<std::size_t>(i)].digest =
            xxh64(result.value().bytes(), result.value().size());
      } else {
        outcomes[static_cast<std::size_t>(i)].code = result.error().code;
      }
    });
  }
  test::ThreadJoiner joiner(threads);
  gate.fire();

  const bool attached = test::wait_until([&] {
    const BlockPoolStats stats = pool.stats();
    return stats.misses >= 1 && stats.dedup_waits >= static_cast<std::uint64_t>(kThreads - 1);
  });

  backend.completion_door().open();
  joiner.join_all();
  ASSERT_TRUE(attached) << test::stats_summary(pool.stats());

  for (const Outcome& outcome : outcomes) {
    ASSERT_TRUE(outcome.ok);
    EXPECT_EQ(outcome.digest, backend.digest_for(7));
  }
  EXPECT_EQ(backend.submit_count(7), 1u) << "I2: the storage layer must see exactly one read";
  EXPECT_EQ(pool.stats().misses, 1u);
  EXPECT_EQ(pool.stats().dedup_waits, static_cast<std::uint64_t>(kThreads - 1));
  EXPECT_EQ(pool.stats().acquisitions, static_cast<std::uint64_t>(kThreads));
}

TEST(LoadingDedup, DistinctBlocksAreNotDeduplicated) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(8, 1);
  backend.completion_door().close();

  BlockPoolConfig config;
  config.slot_count = 8;
  BlockPool pool(config, backend);

  constexpr int kThreads = 4;
  test::StartGate gate;
  std::vector<std::thread> threads;
  std::vector<Outcome> outcomes(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&, i] {
      gate.arrive_and_wait();
      auto result = pool.acquire(static_cast<BlockId>(i + 1));
      outcomes[static_cast<std::size_t>(i)].ok = result.ok();
    });
  }
  test::ThreadJoiner joiner(threads);
  gate.fire();

  const bool all_in_flight = test::wait_until([&] { return backend.total_submits() == kThreads; });
  backend.completion_door().open();
  joiner.join_all();
  ASSERT_TRUE(all_in_flight);

  for (const Outcome& outcome : outcomes) EXPECT_TRUE(outcome.ok);
  for (int i = 0; i < kThreads; ++i) {
    EXPECT_EQ(backend.submit_count(static_cast<BlockId>(i + 1)), 1u);
  }
  EXPECT_EQ(pool.stats().dedup_waits, 0u) << "different ids must never share a read";
}

TEST(LoadingDedup, SecondWaveHitsTheResidentBlock) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(2, 1);

  BlockPoolConfig config;
  config.slot_count = 2;
  BlockPool pool(config, backend);

  const std::uint64_t before = backend.total_submits();
  {
    auto first = pool.acquire(1);
    ASSERT_TRUE(first.ok()) << first.error().detail;
  }
  for (int i = 0; i < 4; ++i) {
    auto again = pool.acquire(1);
    ASSERT_TRUE(again.ok()) << again.error().detail;
    EXPECT_EQ(xxh64(again.value().bytes(), again.value().size()), backend.digest_for(1));
  }
  EXPECT_EQ(backend.total_submits(), before + 1u);
  EXPECT_EQ(pool.stats().hits, 4u);
}

} // namespace
} // namespace pfkv
