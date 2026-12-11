// SPDX-License-Identifier: Apache-2.0
// Single-threaded semantics of the block pool: pin/unpin, hits, prefetch,
// eviction pressure and the LRU/Clock policy switch. The concurrency invariants
// live in the sibling suites; this one pins down the contract a reader can check
// by hand.
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "support/test_support.hpp"
#include "support/wait_utils.hpp"
#include "pfkv/block_pool.hpp"
#include "pfkv/xxhash64.hpp"

namespace pfkv {
namespace {

BlockPoolConfig make_config(std::size_t slots, EvictionPolicy policy = EvictionPolicy::Clock) {
  BlockPoolConfig config;
  config.slot_count = slots;
  config.policy = policy;
  return config;
}

std::uint64_t digest_of(const PinnedBlock& pin) { return xxh64(pin.bytes(), pin.size()); }

class BlockPoolSemantics : public ::testing::Test {
 protected:
  void SetUp() override {
    backend_.set_sync_completion(true); // deterministic for the single-threaded cases
    ASSERT_FALSE(static_cast<bool>(backend_.open()));
    backend_.add_blocks(8, 1);
  }

  test::MockBackend backend_{kBlockSizeBytes};
};

TEST_F(BlockPoolSemantics, AcquireMissThenHitThenUnpin) {
  BlockPool pool(make_config(4), backend_);
  auto first = pool.acquire(1);
  ASSERT_TRUE(first.ok()) << first.error().detail;
  EXPECT_EQ(digest_of(first.value()), backend_.digest_for(1));
  EXPECT_EQ(pool.stats().misses, 1u);
  EXPECT_EQ(pool.stats().hits, 0u);
  EXPECT_EQ(backend_.submit_count(1), 1u);

  {
    auto second = pool.acquire(1);
    ASSERT_TRUE(second.ok()) << second.error().detail;
    EXPECT_EQ(digest_of(second.value()), backend_.digest_for(1));
    EXPECT_EQ(pool.stats().hits, 1u);
    EXPECT_EQ(backend_.submit_count(1), 1u) << "a hit must never reach the storage backend";
  }

  first.value().reset(); // release the pin before checking the resting state
  auto snapshot = pool.snapshot();
  ASSERT_EQ(snapshot.size(), 4u);
  std::size_t resident = 0;
  for (const auto& slot : snapshot) {
    if (slot.id == 1 && slot.state == BlockState::ResidentEvictable) {
      ++resident;
      EXPECT_EQ(slot.refcount, 0u);
    }
  }
  EXPECT_EQ(resident, 1u);
}

TEST_F(BlockPoolSemantics, UnknownBlockPropagatesBackendError) {
  BlockPool pool(make_config(4), backend_);
  auto result = pool.acquire(999);
  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.error().code, make_error_code(Errc::not_found));
  EXPECT_EQ(pool.stats().load_errors, 1u);

 // The failed slot must be reusable, not stranded.
  auto ok = pool.acquire(1);
  ASSERT_TRUE(ok.ok()) << ok.error().detail;
}

TEST_F(BlockPoolSemantics, PrefetchWarmsWithoutPinning) {
  BlockPool pool(make_config(2), backend_);
  ASSERT_TRUE(pool.prefetch(3).ok());
  ASSERT_TRUE(test::wait_until([&] { return pool.stats().loads_ok == 1; }));

  auto snapshot = pool.snapshot();
  bool seen = false;
  for (const auto& slot : snapshot) {
    if (slot.id == 3) {
      seen = true;
      EXPECT_EQ(slot.state, BlockState::ResidentEvictable);
      EXPECT_EQ(slot.refcount, 0u);
    }
  }
  EXPECT_TRUE(seen);

  ASSERT_TRUE(pool.prefetch(3).ok());
  EXPECT_EQ(backend_.submit_count(3), 1u) << "prefetch of a resident block must not reload it";
  EXPECT_EQ(pool.stats().prefetch_skips, 1u);
}

TEST_F(BlockPoolSemantics, PinnedSlotIsNeverEvictedAndTimesOut) {
  BlockPool pool(make_config(1), backend_);
  auto pinned = pool.acquire(1);
  ASSERT_TRUE(pinned.ok()) << pinned.error().detail;

  auto blocked = pool.acquire_for(2, std::chrono::milliseconds(80));
  ASSERT_FALSE(blocked.ok());
  EXPECT_EQ(blocked.error().code, make_error_code(Errc::timeout));
  EXPECT_EQ(pool.stats().evictions, 0u) << "a pinned slot must not be selected as a victim";
  EXPECT_EQ(backend_.submit_count(2), 0u);
}

TEST_F(BlockPoolSemantics, EvictionReclaimsUnpinnedSlot) {
  BlockPool pool(make_config(1), backend_);
  {
    auto first = pool.acquire(1);
    ASSERT_TRUE(first.ok()) << first.error().detail;
  }
  auto second = pool.acquire(2);
  ASSERT_TRUE(second.ok()) << second.error().detail;
  EXPECT_EQ(digest_of(second.value()), backend_.digest_for(2));
  EXPECT_EQ(pool.stats().evictions, 1u);
  EXPECT_EQ(backend_.submit_count(1), 1u);
  EXPECT_EQ(backend_.submit_count(2), 1u);
}

TEST_F(BlockPoolSemantics, LruPolicyEvictsLeastRecentlyUsedSlot) {
  BlockPool pool(make_config(2, EvictionPolicy::Lru), backend_);
  {
    auto one = pool.acquire(1);
    ASSERT_TRUE(one.ok());
  }
  {
    auto two = pool.acquire(2);
    ASSERT_TRUE(two.ok());
  }
 // Touch 1 again so 2 becomes the least recently used slot.
  {
    auto one = pool.acquire(1);
    ASSERT_TRUE(one.ok());
  }
  auto three = pool.acquire(3);
  ASSERT_TRUE(three.ok()) << three.error().detail;

  bool still_has_one = false;
  bool still_has_two = false;
  for (const auto& slot : pool.snapshot()) {
    if (slot.id == 1) still_has_one = true;
    if (slot.id == 2) still_has_two = true;
  }
  EXPECT_TRUE(still_has_one) << "LRU must keep the recently touched block";
  EXPECT_FALSE(still_has_two) << "LRU must evict the least recently used block";
}

TEST_F(BlockPoolSemantics, PinnedBlockMoveKeepsSinglePin) {
  BlockPool pool(make_config(2), backend_);
  auto original = pool.acquire(1);
  ASSERT_TRUE(original.ok()) << original.error().detail;
  const std::size_t slot = original.value().slot();

  PinnedBlock moved = std::move(original.value());
  EXPECT_TRUE(moved.valid());
  EXPECT_FALSE(original.value().valid());

  auto snapshot = pool.snapshot();
  ASSERT_GT(snapshot.size(), slot);
  EXPECT_EQ(snapshot[slot].refcount, 1u);
  EXPECT_EQ(snapshot[slot].state, BlockState::ResidentPinned);

  moved.reset();
  snapshot = pool.snapshot();
  EXPECT_EQ(snapshot[slot].refcount, 0u);
  EXPECT_EQ(snapshot[slot].state, BlockState::ResidentEvictable);
}

TEST_F(BlockPoolSemantics, InvalidConfigurationFailsLoud) {
  BlockPoolConfig config;
  config.slot_count = 0;
  BlockPool pool(config, backend_);
  auto result = pool.acquire(1);
  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.error().code, make_error_code(Errc::closed));
  EXPECT_NE(pool.describe().find("FAILED"), std::string::npos);
}

TEST_F(BlockPoolSemantics, ClosedBackendIsRejectedBeforeAnyIo) {
  BlockPool pool(make_config(2), backend_);
  backend_.close();
  auto result = pool.acquire(1);
  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.error().code, make_error_code(Errc::not_open));
}

} // namespace
} // namespace pfkv
