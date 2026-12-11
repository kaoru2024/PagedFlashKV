// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — trace loading and open-loop replay, exercised on a hand-written trace.
//
// Three properties matter and are asserted here rather than by running a full
// benchmark: the loader is key-order independent and line-number diagnosable, the
// hash_id -> block_id mapping is a pure function, and the driver offers every
// request in trace order even when the trace is compressed by the speed knob.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"
#include "pfkv/replay.hpp"
#include "pfkv/types.hpp"

namespace {

using pfkv::BlockId;
using pfkv::OpenLoopDriver;
using pfkv::ReplayStats;
using pfkv::TraceRequest;

std::filesystem::path write_trace(const std::filesystem::path& dir, const std::string& name,
                                const std::string& body) {
  const std::filesystem::path path = dir / name;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << body;
  out.close();
  return path;
}

class ReplayTraceTest : public ::testing::Test {
 protected:
  void SetUp() override { dir_ = pfkv::test::make_scratch_dir("replay"); }
  void TearDown() override {
    std::error_code error;
    if (!dir_.empty()) {
      std::filesystem::remove_all(dir_, error);
    }
  }
  std::filesystem::path dir_;
};

} // namespace

TEST_F(ReplayTraceTest, LoadsRequestsWithKeysInAnyOrder) {
 // Three lines: keys shuffled, an unknown key on lines 1 and 3, and a flat
 // hash_ids array (the Mooncake export has no nesting there).
  const std::string body =
      "{\"hash_ids\": [11, 22], \"timestamp\": 1000, \"tenant\": \"a\"}\n"
      "{\"timestamp\": 2500, \"hash_ids\": [33]}\n"
      "{\"note\": \"third\", \"hash_ids\": [44, 55, 66], \"timestamp\": 2600, \"priority\": 7}\n";
  const std::filesystem::path path = write_trace(dir_, "trace.jsonl", body);

  pfkv::Result<std::vector<TraceRequest>> loaded = pfkv::load_mooncake_trace(path, 100, 4);
  ASSERT_TRUE(loaded.ok()) << loaded.error().to_string();
  const std::vector<TraceRequest>& trace = loaded.value();
  ASSERT_EQ(trace.size(), 3u);

  EXPECT_EQ(trace[0].timestamp_us, 1000u);
  EXPECT_EQ(trace[1].timestamp_us, 2500u);
  EXPECT_EQ(trace[2].timestamp_us, 2600u);

 // Each hash_id chunk expands to block_ids_per_request blocks, so a request of n
 // chunks costs n * 4 block ids: 2 chunks -> 8, 1 -> 4, 3 -> 12.
  EXPECT_EQ(trace[0].block_ids.size(), 8u);
  EXPECT_EQ(trace[1].block_ids.size(), 4u);
  EXPECT_EQ(trace[2].block_ids.size(), 12u);
}

TEST_F(ReplayTraceTest, MaxRequestsCapsTheTrace) {
  const std::string body =
      "{\"timestamp\": 1, \"hash_ids\": [1]}\n"
      "{\"timestamp\": 2, \"hash_ids\": [2]}\n"
      "{\"timestamp\": 3, \"hash_ids\": [3]}\n";
  const std::filesystem::path path = write_trace(dir_, "three.jsonl", body);

  pfkv::Result<std::vector<TraceRequest>> limited = pfkv::load_mooncake_trace(path, 2, 1);
  ASSERT_TRUE(limited.ok()) << limited.error().to_string();
  EXPECT_EQ(limited.value().size(), 2u);
  EXPECT_EQ(limited.value().front().timestamp_us, 1u);
  EXPECT_EQ(limited.value().back().timestamp_us, 2u);
}

TEST_F(ReplayTraceTest, MalformedLineNamesItsLineNumber) {
  const std::string body =
      "{\"timestamp\": 1, \"hash_ids\": [1]}\n"
      "{\"timestamp\": 2, \"hash_ids\": [2]}\n"
      "{\"timestamp\": 3, \"hash_ids\": [3]}\n"
      "{\"timestamp\": 4, \"hash_ids\": [4, 5\n"; // array never closed
  const std::filesystem::path path = write_trace(dir_, "broken.jsonl", body);

  pfkv::Result<std::vector<TraceRequest>> failed = pfkv::load_mooncake_trace(path, 100, 4);
  ASSERT_FALSE(failed.ok());
  EXPECT_EQ(failed.error().code, pfkv::make_error_code(pfkv::Errc::replay_format_error));
  EXPECT_NE(failed.error().detail.find("line 4"), std::string::npos) << failed.error().detail;

 // The same class of defect further down the file must name its own line; a
 // hard-coded line number would make the diagnostic useless on a real trace.
  const std::string later_body =
      "{\"timestamp\": 1, \"hash_ids\": [1]}\n"
      "{\"timestamp\": 2, \"hash_ids\": [2]}\n"
      "{\"timestamp\": 3, \"hash_ids\": [3]}\n"
      "{\"timestamp\": 4, \"hash_ids\": [4]}\n"
      "{\"timestamp\": 5, \"hash_ids\": [5]}\n"
      "{\"timestamp\": 6, \"hash_ids\": [6]}\n"
      "{\"timestamp\": 7}\n"; // no hash_ids at all
  const std::filesystem::path later_path = write_trace(dir_, "later.jsonl", later_body);

  pfkv::Result<std::vector<TraceRequest>> later = pfkv::load_mooncake_trace(later_path, 100, 4);
  ASSERT_FALSE(later.ok());
  EXPECT_EQ(later.error().code, pfkv::make_error_code(pfkv::Errc::replay_format_error));
  EXPECT_NE(later.error().detail.find("line 7"), std::string::npos) << later.error().detail;
  EXPECT_EQ(later.error().detail.find("line 4"), std::string::npos)
      << "the diagnostic must name the failing line only: " << later.error().detail;
}

TEST_F(ReplayTraceTest, MissingTraceFileIsNotFound) {
  pfkv::Result<std::vector<TraceRequest>> missing =
      pfkv::load_mooncake_trace(dir_ / "absent.jsonl", 10, 4);
  ASSERT_FALSE(missing.ok());
  EXPECT_EQ(missing.error().code, pfkv::make_error_code(pfkv::Errc::not_found))
      << missing.error().to_string();
}

TEST(TraceDerivation, IsStableAndOrderPreserving) {
  const std::vector<std::uint64_t> chunks{0x1111, 0x2222};
  const std::vector<BlockId> twice_a = pfkv::derive_block_ids(chunks, 3);
  const std::vector<BlockId> twice_b = pfkv::derive_block_ids(chunks, 3);
  ASSERT_EQ(twice_a.size(), 6u);
  EXPECT_EQ(twice_a, twice_b) << "the mapping must be a pure function of the trace";

 // Order: the blocks of chunk 0 come first, then those of chunk 1, so a replay can
 // correlate a block with the chunk it was derived from.
  const std::vector<BlockId> first_only = pfkv::derive_block_ids({0x1111}, 3);
  ASSERT_EQ(first_only.size(), 3u);
  EXPECT_TRUE(std::equal(first_only.begin(), first_only.end(), twice_a.begin()));

  const std::vector<BlockId> second_only = pfkv::derive_block_ids({0x2222}, 3);
  ASSERT_EQ(second_only.size(), 3u);
  EXPECT_TRUE(std::equal(second_only.begin(), second_only.end(), twice_a.begin() + 3));

 // Distinct within a chunk, or one chunk would alias another block's bytes.
  const std::set<BlockId> unique_ids(twice_a.begin(), twice_a.end());
  EXPECT_EQ(unique_ids.size(), twice_a.size());

 // Prefix stable: the id of block j is a function of (chunk, j) alone, so a trace
 // re-read with a smaller expansion still names the same first blocks.
  const std::vector<BlockId> single = pfkv::derive_block_ids({0x1111}, 1);
  ASSERT_EQ(single.size(), 1u);
  EXPECT_EQ(single.front(), twice_a.front());

  EXPECT_TRUE(pfkv::derive_block_ids({}, 4).empty());
  EXPECT_TRUE(pfkv::derive_block_ids({7}, 0).empty());
}

TEST(OpenLoopReplay, IssuesEveryRequestInTraceOrder) {
  std::vector<TraceRequest> trace(3);
  trace[0].timestamp_us = 0;
  trace[0].block_ids = pfkv::derive_block_ids({10}, 2);
  trace[1].timestamp_us = 1000;
  trace[1].block_ids = pfkv::derive_block_ids({20}, 2);
  trace[2].timestamp_us = 2000;
  trace[2].block_ids = pfkv::derive_block_ids({30}, 2);

  std::vector<std::uint64_t> schedule_ns;
  std::vector<BlockId> first_block;
  OpenLoopDriver driver;
  const ReplayStats stats = driver.run(
      trace,
      [&schedule_ns, &first_block](const TraceRequest& request, std::uint64_t scheduled_ns) {
        schedule_ns.push_back(scheduled_ns);
        first_block.push_back(request.block_ids.front());
      },
      1000.0);

  EXPECT_EQ(stats.requests_issued, 3u);
  EXPECT_EQ(stats.requests_completed, 3u);
  ASSERT_EQ(schedule_ns.size(), 3u);
  ASSERT_EQ(first_block.size(), 3u);
  EXPECT_EQ(first_block[0], trace[0].block_ids.front());
  EXPECT_EQ(first_block[1], trace[1].block_ids.front());
  EXPECT_EQ(first_block[2], trace[2].block_ids.front());

 // 1000 us of trace time at speed 1000 is 1 us on the wall clock: the schedule is
 // proportional to the trace, which is what the speed knob promises.
  EXPECT_NEAR(static_cast<double>(schedule_ns[0]), 0.0, 1.0);
  EXPECT_NEAR(static_cast<double>(schedule_ns[1]), 1000.0, 1.0);
  EXPECT_NEAR(static_cast<double>(schedule_ns[2]), 2000.0, 1.0);
  EXPECT_EQ(stats.total_scheduled.count(), 2000000);
  EXPECT_GT(stats.total_elapsed.count(), 0);
  EXPECT_LE(stats.schedule_lag_violations, stats.requests_issued);
}

TEST(OpenLoopReplay, SpeedCompressesButRealTimeDoesNot) {
  std::vector<TraceRequest> trace(2);
  trace[0].timestamp_us = 0;
  trace[1].timestamp_us = 4000; // 4 ms of recorded trace time

  OpenLoopDriver driver;
  const ReplayStats real_time =
      driver.run(trace, [](const TraceRequest&, std::uint64_t) {}, 1.0);
  EXPECT_EQ(real_time.requests_issued, 2u);
  EXPECT_EQ(real_time.total_scheduled.count(), 4000000);
  EXPECT_GE(real_time.total_elapsed.count(), 4000000)
      << "at speed 1.0 the driver must actually wait out the trace span";

  const ReplayStats compressed =
      driver.run(trace, [](const TraceRequest&, std::uint64_t) {}, 1000.0);
  EXPECT_EQ(compressed.requests_issued, 2u);
  EXPECT_LT(compressed.total_elapsed.count(), real_time.total_elapsed.count());
}

TEST(OpenLoopReplay, EmptyTraceIssuesNothing) {
  std::size_t calls = 0;
  OpenLoopDriver driver;
  const ReplayStats stats =
      driver.run({}, [&calls](const TraceRequest&, std::uint64_t) { ++calls; }, 1.0);
  EXPECT_EQ(calls, 0u);
  EXPECT_EQ(stats.requests_issued, 0u);
  EXPECT_EQ(stats.requests_completed, 0u);
  EXPECT_EQ(stats.total_scheduled.count(), 0);
  EXPECT_EQ(stats.total_elapsed.count(), 0);
}
