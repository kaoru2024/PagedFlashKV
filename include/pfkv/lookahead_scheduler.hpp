// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — Phase 2 compute/IO lookahead scheduler (CUDA) and the measurement
// model behind experiment 3.
//
// Two things live here on purpose:
//  1. pfkv::timing — the honest overlap arithmetic. Pure host code with no
//     CUDA dependency, so it is unit-tested in every CI run. This is what stops
//     the project from ever printing a >100% "overlap efficiency".
//  2. LookaheadScheduler — the dual-stream engine. Compiled only when
//     PFKV_ENABLE_CUDA=ON (Phase 2); the Phase 1 build ships the interface
//     frozen and nothing else.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pfkv/types.hpp"

namespace pfkv::timing {

// Latency distribution over a sample set (destructive: sorts the vector).
struct LatencySummary {
  std::uint64_t count = 0;
  std::uint64_t min_ns = 0;
  std::uint64_t p50_ns = 0;
  std::uint64_t p90_ns = 0;
  std::uint64_t p99_ns = 0;
  std::uint64_t p999_ns = 0; // P99.9 needs at least 1e5 samples to be meaningful
  std::uint64_t max_ns = 0;
  double mean_ns = 0.0;
  std::string to_csv_header() const;
  std::string to_csv_row() const;
};

LatencySummary summarize_latencies(std::vector<std::uint64_t> samples_ns);

// Steady-state pipeline I/O period T_io_pipe:
//  given monotonic completion timestamps of a k=0, saturated, compute-free
//  restore stream, the period is the mean inter-completion gap after dropping
//  the first warmup_samples completions (pipeline fill). It is NOT the sum of
//  per-hop latencies; in saturation it approaches
//  max(T_ssd_stage, T_staging_and_h2d).
// Returns zero when fewer than warmup_samples + 2 completions are available: a
// cadence cannot be estimated from a single interval.
std::chrono::nanoseconds steady_state_io_period(const std::vector<std::uint64_t>& completion_ns,
                                               std::size_t warmup_samples = 1);

struct OverlapReport {
  std::chrono::nanoseconds t_compute{};
  std::chrono::nanoseconds t_io_pipe{};
  std::chrono::nanoseconds t_actual{};
  std::chrono::nanoseconds t_serial_baseline{}; // t_compute + t_io_pipe
  double overlap_efficiency_pct = 0.0; // clamped to [0, 100]
  double speedup_serial = 1.0; // t_serial_baseline / t_actual
  bool physically_impossible = false; // t_actual < max(t_compute, t_io_pipe)
  bool worse_than_serial = false; // t_actual > t_serial_baseline
 // "compute-bound" | "io-bound" | "balanced"; degenerate inputs (a stage that
 // did not run) report "undefined" and leave efficiency/speedup at 0.
  const char* bottleneck = "balanced";
  std::string explain() const;
};

// Overlap Efficiency = (T_comp + T_io_pipe - T_actual) / min(T_comp, T_io_pipe),
// as a percentage, clamped to [0, 100]. A measurement that would yield >100%
// (because T_actual < max(T_comp, T_io_pipe), i.e. the two stages overlapped
// better than physics allows for that pair of measurements) is reported as
// physically_impossible with the clamp applied, never as a headline number.
OverlapReport compute_overlap_report(std::chrono::nanoseconds compute,
                                     std::chrono::nanoseconds io_pipe,
                                     std::chrono::nanoseconds actual);

} // namespace pfkv::timing

#if PFKV_ENABLE_CUDA
namespace pfkv {

struct LookaheadConfig {
  int device = 0;
  std::size_t slot_count = 32; // VRAM block pool size
  std::size_t block_size_bytes = kBlockSizeBytes;
  int lookahead_k = 0; // k in {0, 1, 2} — 
  std::size_t gemm_m = 1024;
  std::size_t gemm_n = 8192;
  std::size_t gemm_k = 4096; // compute-intensity knob for exp 3
  std::size_t cublas_workspace_bytes = 32ull << 20;
  bool register_host_memory = true; // Path B; false => Path A staging ring
  std::size_t staging_slots = 4;
};

class BlockPool;

// Dual-stream engine. Zero dynamic allocation after open(): streams, events and
// cuBLAS workspace are pre-allocated, so timings never include lazy allocation.
class LookaheadScheduler {
 public:
  LookaheadScheduler(LookaheadConfig config, BlockPool& pool);
  ~LookaheadScheduler();

  LookaheadScheduler(const LookaheadScheduler&) = delete;
  LookaheadScheduler& operator=(const LookaheadScheduler&) = delete;

  Error open();
  void close() noexcept;

 // Issue the NVMe read for id ahead of time without blocking. Without
 // this, restore_block() blocks on its own pool acquire and the I/O stage never
 // has more than one request in flight, however large lookahead_k is.
  Error prefetch_block(BlockId id);
  Error restore_block(BlockId id); // NVMe -> host slot -> VRAM slot (copy_stream)
  Error run_gemm(std::uint64_t iterations); // compute_stream, real cublasGemmEx FP16
  Error drain();

  [[nodiscard]] const std::vector<std::uint64_t>& completion_timestamps_ns() const noexcept;
  [[nodiscard]] std::string describe() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace pfkv
#endif // PFKV_ENABLE_CUDA
