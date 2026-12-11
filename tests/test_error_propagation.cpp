// SPDX-License-Identifier: Apache-2.0
// Invariant I3 — deterministic error propagation.
//
// A failed load must (a) push the slot back to FREE, (b) hand the *same*
// std::error_code to everyone waiting on that load, and (c) leave no zombie
// LOADING slot behind. A single stuck slot is enough to deadlock the pool later,
// which is why this suite checks the post-conditions rather than the message.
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

struct Outcome {
  bool ok = false;
  std::error_code code{};
};

std::size_t count_state(const BlockPool& pool, BlockState state) {
  std::size_t count = 0;
  for (const auto& slot : pool.snapshot()) {
    if (slot.state == state) ++count;
  }
  return count;
}

TEST(ErrorPropagation, IoErrorSurfacesAndTheSlotRecovers) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(4, 1);

  BlockPoolConfig config;
  config.slot_count = 2;
  BlockPool pool(config, backend);

  backend.set_fault(1, Error{Errc::io_error, "injected EIO"});
  auto failed = pool.acquire(1);
  ASSERT_FALSE(failed.ok());
  EXPECT_EQ(failed.error().code, make_error_code(Errc::io_error));
  EXPECT_TRUE(failed.error().detail.find("injected EIO") != std::string::npos)
      << "the backend's detail must survive to the caller: " << failed.error().detail;

  EXPECT_EQ(count_state(pool, BlockState::Loading), 0u) << "I3: no zombie LOADING slot";

 // The one-shot fault is consumed, so the same id must load successfully now.
  auto recovered = pool.acquire(1);
  ASSERT_TRUE(recovered.ok()) << recovered.error().detail;
  EXPECT_EQ(backend.submit_count(1), 2u);
  EXPECT_EQ(pool.stats().load_errors, 1u);
}

TEST(ErrorPropagation, ShortReadIsNotSilentlyAccepted) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(2, 1);

  BlockPoolConfig config;
  config.slot_count = 2;
  BlockPool pool(config, backend);

  backend.set_short_read(1, kBlockSizeBytes / 2);
  auto failed = pool.acquire(1);
  ASSERT_FALSE(failed.ok());
  EXPECT_EQ(failed.error().code, make_error_code(Errc::short_read));
  EXPECT_GE(pool.stats().short_reads, 1u);
  EXPECT_EQ(count_state(pool, BlockState::Loading), 0u);

  auto recovered = pool.acquire(1);
  ASSERT_TRUE(recovered.ok()) << recovered.error().detail;
}

TEST(ErrorPropagation, ChecksumMismatchIsDetected) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(2, 1);

  BlockPoolConfig config;
  config.slot_count = 2;
  BlockPool pool(config, backend);

  backend.set_corrupt_payload(1, true);
  auto failed = pool.acquire(1);
  ASSERT_FALSE(failed.ok());
  EXPECT_EQ(failed.error().code, make_error_code(Errc::checksum_mismatch));
  EXPECT_GE(pool.stats().checksum_errors, 1u);

  backend.set_corrupt_payload(1, false);
  auto recovered = pool.acquire(1);
  ASSERT_TRUE(recovered.ok()) << recovered.error().detail;
}

TEST(ErrorPropagation, ChecksumVerificationCanBeDisabled) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(2, 1);

  BlockPoolConfig config;
  config.slot_count = 2;
  config.verify_checksums = false; // documented escape hatch, never the default
  BlockPool pool(config, backend);

  backend.set_corrupt_payload(1, true);
  auto accepted = pool.acquire(1);
  EXPECT_TRUE(accepted.ok()) << "with verification off the payload is trusted blindly";
}

TEST(ErrorPropagation, EveryWaiterSeesTheSameError) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(4, 1);
 // A corrupted payload fails deterministically on every read, so the assertion
 // does not depend on how the threads happen to interleave.
  backend.set_corrupt_payload(3, true);

  BlockPoolConfig config;
  config.slot_count = 4;
  BlockPool pool(config, backend);

  constexpr int kThreads = 6;
  test::StartGate gate;
  std::vector<Outcome> outcomes(kThreads);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&, i] {
      gate.arrive_and_wait();
      auto result = pool.acquire(3);
      outcomes[static_cast<std::size_t>(i)].ok = result.ok();
      if (!result.ok()) outcomes[static_cast<std::size_t>(i)].code = result.error().code;
    });
  }
  gate.fire();
  for (auto& thread : threads) thread.join();

  for (const Outcome& outcome : outcomes) {
    ASSERT_FALSE(outcome.ok);
    EXPECT_EQ(outcome.code, make_error_code(Errc::checksum_mismatch));
  }
  EXPECT_GE(pool.stats().load_errors, 1u);
  EXPECT_EQ(count_state(pool, BlockState::Loading), 0u);
  EXPECT_TRUE(pool.wait_for_idle(std::chrono::seconds(2)));

  backend.set_corrupt_payload(3, false);
  auto recovered = pool.acquire(3);
  ASSERT_TRUE(recovered.ok()) << recovered.error().detail;
}

TEST(ErrorPropagation, RejectedSubmissionNeverLeavesTheSlotLoading) {
  test::MockBackend backend;
  ASSERT_FALSE(static_cast<bool>(backend.open()));
  backend.add_blocks(2, 1);

  BlockPoolConfig config;
  config.slot_count = 2;
  BlockPool pool(config, backend);
  backend.close(); // every further submit is rejected

  auto failed = pool.acquire(1);
  ASSERT_FALSE(failed.ok());
  EXPECT_EQ(failed.error().code, make_error_code(Errc::not_open));
  EXPECT_EQ(count_state(pool, BlockState::Loading), 0u);
  EXPECT_TRUE(pool.wait_for_idle(std::chrono::seconds(2)));
}

} // namespace
} // namespace pfkv
