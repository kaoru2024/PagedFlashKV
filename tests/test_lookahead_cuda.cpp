// SPDX-License-Identifier: Apache-2.0
// Phase 2 smoke coverage of the dual-stream lookahead engine.
//
// This suite runs on any CUDA-capable machine (WSL2 included) and asserts the
// lifecycle and the observable bookkeeping, not device throughput: the numbers
// live in benchmarks/exp3_lookahead_overlap.cpp. The host side is driven by
// MockBackend so no store is needed.
#include <gtest/gtest.h>

#include "support/test_support.hpp"
#include "pfkv/block_pool.hpp"
#include "pfkv/lookahead_scheduler.hpp"

#if PFKV_ENABLE_CUDA

namespace pfkv {
namespace {

struct CudaFixture {
  test::MockBackend backend{kBlockSizeBytes};
  BlockPoolConfig pool_config{};
  std::unique_ptr<BlockPool> pool;

  CudaFixture() {
    backend.set_sync_completion(true);
    EXPECT_FALSE(static_cast<bool>(backend.open()));
    backend.add_blocks(8, 1);
    pool_config.slot_count = 4;
    pool = std::make_unique<BlockPool>(pool_config, backend);
  }
};

LookaheadConfig base_config() {
  LookaheadConfig config;
  config.slot_count = 4;
  config.gemm_m = 128;
  config.gemm_n = 256;
  config.gemm_k = 256;
  config.cublas_workspace_bytes = 1u << 20;
  config.staging_slots = 4;
  return config;
}

TEST(LookaheadCuda, PathAStagingRingRestoresAndDrains) {
  CudaFixture fixture;
  LookaheadConfig config = base_config();
  config.register_host_memory = false; // Path A
  config.lookahead_k = 2;

  LookaheadScheduler scheduler(config, *fixture.pool);
  ASSERT_FALSE(static_cast<bool>(scheduler.open())) << "open() failed";
  for (BlockId id = 1; id <= 6; ++id) {
    ASSERT_FALSE(static_cast<bool>(scheduler.restore_block(id))) << "restore " << id;
  }
  ASSERT_FALSE(static_cast<bool>(scheduler.drain()));

  const auto& stamps = scheduler.completion_timestamps_ns();
  ASSERT_EQ(stamps.size(), 6u);
  for (std::size_t i = 1; i < stamps.size(); ++i) EXPECT_GE(stamps[i], stamps[i - 1]);

  const std::string description = scheduler.describe();
  EXPECT_NE(description.find("path=A"), std::string::npos) << description;
  EXPECT_NE(description.find("k=2"), std::string::npos) << description;

  scheduler.close();
  scheduler.close(); // idempotent
}

TEST(LookaheadCuda, PathBRegisteredHostMemoryRestores) {
  CudaFixture fixture;
  LookaheadConfig config = base_config();
  config.register_host_memory = true; // Path B
  config.lookahead_k = 1;

  LookaheadScheduler scheduler(config, *fixture.pool);
  const Error open_error = scheduler.open();
  ASSERT_FALSE(static_cast<bool>(open_error)) << open_error.detail;
  ASSERT_FALSE(static_cast<bool>(scheduler.restore_block(3)));
  ASSERT_FALSE(static_cast<bool>(scheduler.drain()));
  EXPECT_EQ(scheduler.completion_timestamps_ns().size(), 1u);
  EXPECT_NE(scheduler.describe().find("path=B"), std::string::npos);
}

TEST(LookaheadCuda, ZeroLookaheadIsSerialAndStillCorrect) {
  CudaFixture fixture;
  LookaheadConfig config = base_config();
  config.register_host_memory = false;
  config.lookahead_k = 0;

  LookaheadScheduler scheduler(config, *fixture.pool);
  ASSERT_FALSE(static_cast<bool>(scheduler.open()));
  for (BlockId id = 1; id <= 4; ++id) {
    ASSERT_FALSE(static_cast<bool>(scheduler.restore_block(id)));
    ASSERT_FALSE(static_cast<bool>(scheduler.run_gemm(2)));
  }
  ASSERT_FALSE(static_cast<bool>(scheduler.drain()));
 // k = 0 keeps at most one copy in flight, so each restore is accounted for
 // as soon as the next one starts.
  EXPECT_EQ(scheduler.completion_timestamps_ns().size(), 4u);
}

TEST(LookaheadCuda, MissingBlockSurfacesThePoolError) {
  CudaFixture fixture;
  LookaheadConfig config = base_config();
  config.register_host_memory = false;

  LookaheadScheduler scheduler(config, *fixture.pool);
  ASSERT_FALSE(static_cast<bool>(scheduler.open()));
  const Error error = scheduler.restore_block(999);
  ASSERT_TRUE(static_cast<bool>(error));
  EXPECT_EQ(error.code, make_error_code(Errc::not_found));
  ASSERT_FALSE(static_cast<bool>(scheduler.drain()));
}

TEST(LookaheadCuda, OperationsBeforeOpenAreRejected) {
  CudaFixture fixture;
  LookaheadConfig config = base_config();
  LookaheadScheduler scheduler(config, *fixture.pool);
  EXPECT_EQ(scheduler.restore_block(1).code, make_error_code(Errc::not_open));
  EXPECT_EQ(scheduler.run_gemm(1).code, make_error_code(Errc::not_open));
}

} // namespace
} // namespace pfkv

#endif // PFKV_ENABLE_CUDA
