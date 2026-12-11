// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — the measurement model of 
//
// This file exists so that the honesty rules of the project are enforceable
// code, not prose: an overlap efficiency above 100% is clamped and flagged, a
// measurement that beats physics is reported as such, and the steady-state I/O
// period is derived from completion spacing rather than hop-by-hop latency sums.
#include "pfkv/lookahead_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace pfkv::timing {

namespace {

std::uint64_t nearest_rank(const std::vector<std::uint64_t>& sorted, double percentile) {
  if (sorted.empty()) return 0;
  if (percentile <= 0.0) return sorted.front();
  if (percentile >= 100.0) return sorted.back();
  const double rank = std::ceil(percentile / 100.0 * static_cast<double>(sorted.size()));
  std::size_t index = rank <= 1.0 ? 0 : static_cast<std::size_t>(rank) - 1;
  if (index >= sorted.size()) index = sorted.size() - 1;
  return sorted[index];
}

std::uint64_t to_ns(std::chrono::nanoseconds d) noexcept {
  const auto count = d.count();
  return count > 0 ? static_cast<std::uint64_t>(count) : 0;
}

} // namespace

LatencySummary summarize_latencies(std::vector<std::uint64_t> samples_ns) {
  LatencySummary summary;
  if (samples_ns.empty()) return summary;

  std::sort(samples_ns.begin(), samples_ns.end());
  summary.count = static_cast<std::uint64_t>(samples_ns.size());
  summary.min_ns = samples_ns.front();
  summary.max_ns = samples_ns.back();
  summary.p50_ns = nearest_rank(samples_ns, 50.0);
  summary.p90_ns = nearest_rank(samples_ns, 90.0);
  summary.p99_ns = nearest_rank(samples_ns, 99.0);
  summary.p999_ns = nearest_rank(samples_ns, 99.9);

  double total = 0.0;
  for (std::uint64_t sample : samples_ns) total += static_cast<double>(sample);
  summary.mean_ns = total / static_cast<double>(samples_ns.size());
  return summary;
}

std::chrono::nanoseconds steady_state_io_period(const std::vector<std::uint64_t>& completion_ns,
                                               std::size_t warmup_samples) {
 // The pipeline needs to fill before completions arrive at a fixed cadence; the
 // first N completions are dominated by the latency of the individual stages.
  if (completion_ns.size() < warmup_samples + 2) return std::chrono::nanoseconds{0};
  std::uint64_t previous = completion_ns[warmup_samples];
  std::uint64_t total = 0;
  std::size_t gaps = 0;
  for (std::size_t i = warmup_samples + 1; i < completion_ns.size(); ++i) {
    const std::uint64_t current = completion_ns[i];
    if (current > previous) {
      total += current - previous;
      ++gaps;
    }
    previous = current;
  }
  if (gaps == 0) return std::chrono::nanoseconds{0};
  const std::uint64_t mean_gap = total / static_cast<std::uint64_t>(gaps);
  return std::chrono::nanoseconds{static_cast<std::int64_t>(mean_gap)};
}

OverlapReport compute_overlap_report(std::chrono::nanoseconds compute, std::chrono::nanoseconds io_pipe,
                                     std::chrono::nanoseconds actual) {
  OverlapReport report;
  report.t_compute = compute;
  report.t_io_pipe = io_pipe;
  report.t_actual = actual;
  report.t_serial_baseline = compute + io_pipe;

  const double c = static_cast<double>(to_ns(compute));
  const double i = static_cast<double>(to_ns(io_pipe));
  const double a = static_cast<double>(to_ns(actual));

  if (c <= 0.0 || i <= 0.0 || a <= 0.0) {
 // A stage that did not run cannot be overlapped; report zeros instead of a
 // NaN that would silently propagate into a README table.
    report.overlap_efficiency_pct = 0.0;
    report.speedup_serial = 0.0;
    report.bottleneck = "undefined";
    return report;
  }

  report.bottleneck = (c > i * 1.1) ? "compute-bound" : ((i > c * 1.1) ? "io-bound" : "balanced");
  report.speedup_serial = (c + i) / a;

  const double longest = std::max(c, i);
 // Tolerance: 1 us or 0.1% of the longest stage. Anything below that is timer
 // noise, not evidence that two stages overlapped better than physics permits.
  const double tolerance = std::max(1000.0, longest / 1000.0);
  report.physically_impossible = (a < longest - tolerance);
  report.worse_than_serial = (a > c + i);

  double efficiency = (c + i - a) / std::min(c, i) * 100.0;
  if (efficiency > 100.0) efficiency = 100.0;
  if (efficiency < 0.0) efficiency = 0.0;
  report.overlap_efficiency_pct = efficiency;
  return report;
}

std::string OverlapReport::explain() const {
  char buffer[512];
  std::snprintf(buffer, sizeof(buffer),
                "compute=%.3f ms io_pipe=%.3f ms actual=%.3f ms serial=%.3f ms | "
                "overlap=%.1f%% speedup=%.2fx (%s)%s",
                static_cast<double>(t_compute.count()) / 1e6,
                static_cast<double>(t_io_pipe.count()) / 1e6,
                static_cast<double>(t_actual.count()) / 1e6,
                static_cast<double>(t_serial_baseline.count()) / 1e6, overlap_efficiency_pct,
                speedup_serial, bottleneck,
                physically_impossible ? " [IMPOSSIBLE: faster than the slower stage]" : "");
  return std::string(buffer);
}

std::string LatencySummary::to_csv_header() const {
  return "count,min_ns,p50_ns,p90_ns,p99_ns,p999_ns,max_ns,mean_ns";
}

std::string LatencySummary::to_csv_row() const {
  char buffer[256];
  std::snprintf(buffer, sizeof(buffer), "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%.1f",
                static_cast<unsigned long long>(count), static_cast<unsigned long long>(min_ns),
                static_cast<unsigned long long>(p50_ns), static_cast<unsigned long long>(p90_ns),
                static_cast<unsigned long long>(p99_ns), static_cast<unsigned long long>(p999_ns),
                static_cast<unsigned long long>(max_ns), mean_ns);
  return std::string(buffer);
}

} // namespace pfkv::timing
