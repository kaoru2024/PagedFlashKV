// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — the honesty rules of  are code, so they are tested here.
//
// The failure mode this suite exists to prevent is a benchmark table that reports
// 140% overlap efficiency and a 3x speedup over serial execution. Both are measured
// lies with the same root cause: comparing incompatible numbers without clamping.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "pfkv/lookahead_scheduler.hpp"

namespace {

using pfkv::timing::compute_overlap_report;
using pfkv::timing::steady_state_io_period;
using pfkv::timing::summarize_latencies;

std::chrono::nanoseconds ms(std::int64_t milliseconds) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::milliseconds(milliseconds));
}

std::vector<std::uint64_t> ramp(std::size_t count) {
  std::vector<std::uint64_t> samples(count);
  for (std::size_t i = 0; i < count; ++i) {
    samples[i] = static_cast<std::uint64_t>(i) + 1;
  }
  return samples;
}

} // namespace

TEST(TimingModel, PerfectOverlapIsOneHundredPercent) {
  const pfkv::timing::OverlapReport report =
      compute_overlap_report(ms(100), ms(100), ms(100));
  EXPECT_EQ(report.t_compute, ms(100));
  EXPECT_EQ(report.t_io_pipe, ms(100));
  EXPECT_EQ(report.t_actual, ms(100));
  EXPECT_EQ(report.t_serial_baseline, ms(200));
  EXPECT_DOUBLE_EQ(report.overlap_efficiency_pct, 100.0);
  EXPECT_DOUBLE_EQ(report.speedup_serial, 2.0);
  EXPECT_FALSE(report.physically_impossible) << "two 100 ms stages finishing in 100 ms is legal";
  EXPECT_FALSE(report.worse_than_serial);
  EXPECT_STREQ(report.bottleneck, "balanced");
  EXPECT_FALSE(report.explain().empty());
}

TEST(TimingModel, NoOverlapIsZeroPercent) {
  const pfkv::timing::OverlapReport report =
      compute_overlap_report(ms(100), ms(100), ms(200));
  EXPECT_NEAR(report.overlap_efficiency_pct, 0.0, 1e-9);
  EXPECT_DOUBLE_EQ(report.speedup_serial, 1.0);
  EXPECT_FALSE(report.physically_impossible);
 // Serial execution is the worst legal outcome, not a regression below it.
  EXPECT_FALSE(report.worse_than_serial);
  EXPECT_EQ(report.t_serial_baseline, ms(200));
}

TEST(TimingModel, FasterThanTheSlowerStageIsReportedAndClamped) {
 // 60 ms of wall clock for two 100 ms stages: no schedule can do that, so the
 // number is a measurement error and must never surface as a headline.
  const pfkv::timing::OverlapReport report = compute_overlap_report(ms(100), ms(100), ms(60));
  EXPECT_TRUE(report.physically_impossible);
  EXPECT_DOUBLE_EQ(report.overlap_efficiency_pct, 100.0);
  EXPECT_LE(report.overlap_efficiency_pct, 100.0);
  EXPECT_FALSE(report.explain().empty());

 // Asymmetric stages: the clamp is driven by max(compute, io), not by their sum.
  const pfkv::timing::OverlapReport asymmetric =
      compute_overlap_report(ms(10), ms(100), ms(50));
  EXPECT_TRUE(asymmetric.physically_impossible);
  EXPECT_DOUBLE_EQ(asymmetric.overlap_efficiency_pct, 100.0);
  EXPECT_GE(asymmetric.overlap_efficiency_pct, 0.0);

 // 50 us under a 100 ms stage is timer noise, not evidence of a better-than-
 // physical schedule, so the flag must stay clear.
  const std::chrono::nanoseconds near_miss = ms(100) - std::chrono::microseconds(50);
  const pfkv::timing::OverlapReport noisy = compute_overlap_report(ms(100), ms(100), near_miss);
  EXPECT_FALSE(noisy.physically_impossible);
  EXPECT_DOUBLE_EQ(noisy.overlap_efficiency_pct, 100.0);
}

TEST(TimingModel, WorseThanSerialIsZeroPercent) {
  const pfkv::timing::OverlapReport report = compute_overlap_report(ms(100), ms(50), ms(200));
  EXPECT_TRUE(report.worse_than_serial);
  EXPECT_NEAR(report.overlap_efficiency_pct, 0.0, 1e-9);
  EXPECT_DOUBLE_EQ(report.speedup_serial, 0.75);
  EXPECT_FALSE(report.physically_impossible) << "slow is not impossible";
}

TEST(TimingModel, BottleneckLabels) {
  EXPECT_STREQ(compute_overlap_report(ms(1000), ms(10), ms(1010)).bottleneck, "compute-bound");
  EXPECT_STREQ(compute_overlap_report(ms(10), ms(1000), ms(1010)).bottleneck, "io-bound");
  EXPECT_STREQ(compute_overlap_report(ms(500), ms(500), ms(500)).bottleneck, "balanced");
}

TEST(TimingModel, DegenerateDurationsAreFinite) {
  const pfkv::timing::OverlapReport all_zero = compute_overlap_report(ms(0), ms(0), ms(0));
  EXPECT_TRUE(std::isfinite(all_zero.overlap_efficiency_pct));
  EXPECT_TRUE(std::isfinite(all_zero.speedup_serial));
  EXPECT_GE(all_zero.overlap_efficiency_pct, 0.0);
  EXPECT_LE(all_zero.overlap_efficiency_pct, 100.0);
  EXPECT_FALSE(all_zero.physically_impossible);
  EXPECT_FALSE(all_zero.worse_than_serial);
  ASSERT_NE(all_zero.bottleneck, nullptr);

  const pfkv::timing::OverlapReport no_compute = compute_overlap_report(ms(0), ms(100), ms(100));
  EXPECT_TRUE(std::isfinite(no_compute.overlap_efficiency_pct));
  EXPECT_TRUE(std::isfinite(no_compute.speedup_serial));
  EXPECT_GE(no_compute.overlap_efficiency_pct, 0.0);
  EXPECT_LE(no_compute.overlap_efficiency_pct, 100.0);
  EXPECT_FALSE(no_compute.physically_impossible);
  EXPECT_FALSE(no_compute.worse_than_serial);

  const pfkv::timing::OverlapReport no_io = compute_overlap_report(ms(100), ms(0), ms(100));
  EXPECT_TRUE(std::isfinite(no_io.overlap_efficiency_pct));
  EXPECT_TRUE(std::isfinite(no_io.speedup_serial));
  EXPECT_GE(no_io.overlap_efficiency_pct, 0.0);
  EXPECT_LE(no_io.overlap_efficiency_pct, 100.0);
  EXPECT_FALSE(no_io.physically_impossible);

  const pfkv::timing::OverlapReport zero_actual = compute_overlap_report(ms(100), ms(100), ms(0));
  EXPECT_TRUE(std::isfinite(zero_actual.overlap_efficiency_pct));
  EXPECT_TRUE(std::isfinite(zero_actual.speedup_serial));
  EXPECT_GE(zero_actual.overlap_efficiency_pct, 0.0);
  EXPECT_LE(zero_actual.overlap_efficiency_pct, 100.0);
}

TEST(TimingModel, PercentilesOfAKnownRamp) {
  const pfkv::timing::LatencySummary summary = summarize_latencies(ramp(100000));
  EXPECT_EQ(summary.count, 100000u);
  EXPECT_EQ(summary.min_ns, 1u);
  EXPECT_EQ(summary.max_ns, 100000u);
  EXPECT_DOUBLE_EQ(summary.mean_ns, 50000.5);

 // Nearest-rank percentiles of 1..100000 sit within one rank of the exact value,
 // which tolerates both the ceil(rank) and the n*p index conventions.
  EXPECT_NEAR(static_cast<double>(summary.p50_ns), 50000.0, 1.0);
  EXPECT_NEAR(static_cast<double>(summary.p90_ns), 90000.0, 1.0);
  EXPECT_NEAR(static_cast<double>(summary.p99_ns), 99000.0, 1.0);
  EXPECT_NEAR(static_cast<double>(summary.p999_ns), 99900.0, 1.0);

  EXPECT_LE(summary.min_ns, summary.p50_ns);
  EXPECT_LE(summary.p50_ns, summary.p90_ns);
  EXPECT_LE(summary.p90_ns, summary.p99_ns);
  EXPECT_LE(summary.p99_ns, summary.p999_ns);
  EXPECT_LE(summary.p999_ns, summary.max_ns);
}

TEST(TimingModel, SummaryHandlesTinyAndEmptySamples) {
  std::vector<std::uint64_t> single{42};
  const pfkv::timing::LatencySummary one = summarize_latencies(single);
  EXPECT_EQ(one.count, 1u);
  EXPECT_EQ(one.min_ns, 42u);
  EXPECT_EQ(one.max_ns, 42u);
  EXPECT_DOUBLE_EQ(one.mean_ns, 42.0);
  EXPECT_EQ(one.p50_ns, 42u);
  EXPECT_EQ(one.p90_ns, 42u);
  EXPECT_EQ(one.p99_ns, 42u);
  EXPECT_EQ(one.p999_ns, 42u);

  const pfkv::timing::LatencySummary none = summarize_latencies({});
  EXPECT_EQ(none.count, 0u);
  EXPECT_EQ(none.min_ns, 0u);
  EXPECT_EQ(none.max_ns, 0u);
  EXPECT_DOUBLE_EQ(none.mean_ns, 0.0);
  EXPECT_FALSE(std::isnan(none.mean_ns));
}

TEST(TimingModel, CsvRowMatchesTheHeaderShape) {
  std::vector<std::uint64_t> samples{1, 2, 3, 4, 5};
  const pfkv::timing::LatencySummary summary = summarize_latencies(samples);
  const std::string header = summary.to_csv_header();
  const std::string row = summary.to_csv_row();
  EXPECT_FALSE(header.empty());
  EXPECT_FALSE(row.empty());
  EXPECT_EQ(std::count(header.begin(), header.end(), ','), std::count(row.begin(), row.end(), ','));
}

TEST(TimingModel, SteadyStatePeriodDropsTheWarmupSample) {
 // The first gap is the pipeline fill (1000 ns); the steady cadence is 100 ns.
  const std::vector<std::uint64_t> completions{0, 1000, 1100, 1200, 1300};
  EXPECT_EQ(steady_state_io_period(completions, 1).count(), 100);
  EXPECT_EQ(steady_state_io_period(completions, 2).count(), 100);
  EXPECT_EQ(steady_state_io_period(completions, 0).count(), 325)
      << "without warmup the fill gap dominates the mean";

 // Nothing left to average: a period must be reported as zero, never as NaN or as
 // a negative duration from an empty range.
  EXPECT_EQ(steady_state_io_period(completions, 5).count(), 0);
  EXPECT_EQ(steady_state_io_period(completions, 99).count(), 0);
  EXPECT_EQ(steady_state_io_period({}, 1).count(), 0);
  EXPECT_EQ(steady_state_io_period({7}, 0).count(), 0);
}

TEST(TimingModel, SteadyStatePeriodOfUniformSpacing) {
  std::vector<std::uint64_t> completions;
  completions.reserve(100);
  for (std::size_t i = 0; i < 100; ++i) {
    completions.push_back(static_cast<std::uint64_t>(i) * 250);
  }
  EXPECT_EQ(steady_state_io_period(completions, 1).count(), 250);
  EXPECT_EQ(steady_state_io_period(completions, 0).count(), 250);
}
