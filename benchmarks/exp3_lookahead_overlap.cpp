// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — experiment 3: compute/I/O overlap versus lookahead depth.
//
// For each compute intensity the driver measures three numbers and hands them to
// pfkv::timing::compute_overlap_report(), which is the only place allowed to
// turn them into an overlap percentage (and which clamps that percentage, so a
// measurement artefact can never be published as >100% masking):
//
//  T_comp     N GEMMs alone, no restores
//  T_io_pipe  saturated restore-only run: per-block steady-state period x N
//  T_actual   interleaved restore + GEMM at lookahead k
//
// Numbers come from a WSL2 guest here and are labelled accordingly: the shape of
// the curve is the result, the absolute milliseconds are not device truth.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "pfkv/block_pool.hpp"
#include "pfkv/lookahead_scheduler.hpp"
#include "pfkv/storage_backend.hpp"
#include "pfkv/store_layout.hpp"
#include "pfkv/types.hpp"

namespace {

using pfkv::BackendConfig;
using pfkv::BackendKind;
using pfkv::BlockPool;
using pfkv::BlockPoolConfig;
using pfkv::Error;
using pfkv::Errc;
using pfkv::ODirectThreadPoolBackend;

constexpr int kExitUsage = 2;
constexpr int kExitNoDirect = 3;
constexpr int kExitFailure = 4;

struct Options {
  std::string dir;
  std::size_t blocks = 256;
  std::size_t slot_count = 8;
  std::size_t repeats = 3;
  std::string out = "results/exp3_lookahead.csv";
  bool help = false;
};

void print_usage(std::FILE* out) {
  std::fprintf(out,
               "usage: pfkv_bench_lookahead --dir <store> [options]\n"
               "  --dir <store>    store directory produced by pfkv_ingest\n"
               "  --blocks <n>     blocks per measured run (default %zu)\n"
               "  --slot-count <n> host and VRAM slots (default %zu)\n"
               "  --repeat <n>     repeats per configuration (default %zu)\n"
               "  --out <path>     CSV output (default results/exp3_lookahead.csv)\n"
               "  --help           this text\n"
               "exit codes: 0 ok, 2 usage, 3 O_DIRECT unsupported, 4 CUDA or I/O error\n",
               Options{}.blocks, Options{}.slot_count, Options{}.repeats);
}

void fail(int code, const std::string& message) {
  std::fprintf(stderr, "pfkv_bench_lookahead: %s\n", message.c_str());
  std::exit(code);
}

bool parse_size(const char* text, std::size_t& out) {
  if (text == nullptr || *text == '\0') return false;
  errno = 0;
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0') return false;
  out = static_cast<std::size_t>(value);
  return true;
}

Options parse_args(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    const auto value = [&]() -> const char* {
      if (i + 1 >= argc) fail(kExitUsage, "missing value for " + flag);
      return argv[++i];
    };
    if (flag == "--dir") {
      options.dir = value();
    } else if (flag == "--blocks") {
      if (!parse_size(value(), options.blocks)) fail(kExitUsage, "invalid --blocks");
    } else if (flag == "--slot-count") {
      if (!parse_size(value(), options.slot_count)) fail(kExitUsage, "invalid --slot-count");
    } else if (flag == "--repeat") {
      if (!parse_size(value(), options.repeats)) fail(kExitUsage, "invalid --repeat");
    } else if (flag == "--out") {
      options.out = value();
    } else if (flag == "--help" || flag == "-h") {
      options.help = true;
    } else {
      fail(kExitUsage, "unknown option: " + flag);
    }
  }
  return options;
}

std::uint64_t now_ns() noexcept {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
 .count());
}

std::string kernel_tag() {
  std::FILE* version = std::fopen("/proc/version", "rb");
  if (version == nullptr) return "unknown";
  char buffer[512] = {};
  const std::size_t read = std::fread(buffer, 1, sizeof(buffer) - 1, version);
  std::fclose(version);
  const std::string text(buffer, read);
  if (text.find("microsoft") != std::string::npos || text.find("Microsoft") != std::string::npos) {
    return "WSL2-NON-DEVICE";
  }
  return "native";
}

struct ComputePreset {
  const char* name;
  std::uint64_t iterations;
};

// One 1024^3 FP16 GEMM per iteration keeps the footprint constant, so only the
// compute intensity changes between presets and the VRAM budget stays fixed.
constexpr ComputePreset kPresets[] = {
    {"small", 4},
    {"medium", 16},
    {"large", 64},
};

struct Measurement {
  std::uint64_t comp_ns = 0;
  std::uint64_t io_total_ns = 0;
  std::uint64_t actual_ns = 0;
  bool ok = false;
  std::uint64_t err = 0;
};

std::uint64_t median(std::vector<std::uint64_t> samples) {
  if (samples.empty()) return 0;
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

struct Runner {
  const Options& options;
  BlockPool& pool;
  pfkv::LookaheadConfig base_config;

  pfkv::BlockId id_at(std::size_t index) const { return static_cast<pfkv::BlockId>(index + 1); }

 // Restore-only pass with a deep prefetch window: this is what "saturated" means
 // for the I/O stage, and its completion spacing is the steady-state period.
  Measurement measure_io_only() {
    Measurement out;
    pfkv::LookaheadConfig config = base_config;
    config.lookahead_k = static_cast<int>(options.slot_count); // copy queue may run deep
    const std::size_t window = options.slot_count > 2 ? options.slot_count - 2 : 1;

    pfkv::LookaheadScheduler scheduler(config, pool);
    if (Error open_error = scheduler.open(); open_error) {
      ++out.err;
      return out;
    }
    for (std::size_t i = 0; i < options.blocks; ++i) {
      const std::size_t ahead = i + window;
      if (ahead < options.blocks) (void)scheduler.prefetch_block(id_at(ahead));
      if (scheduler.restore_block(id_at(i))) {
        ++out.err;
        break;
      }
    }
    if (Error err = scheduler.drain(); err) ++out.err;
    const std::vector<std::uint64_t> stamps = scheduler.completion_timestamps_ns();
    scheduler.close();
    if (out.err != 0 || stamps.size() < 4) return out;

    const std::chrono::nanoseconds period = pfkv::timing::steady_state_io_period(stamps, window);
    out.io_total_ns = static_cast<std::uint64_t>(period.count()) * static_cast<std::uint64_t>(stamps.size());
    out.ok = period.count() > 0;
    return out;
  }

 // Compute-only pass: the same GEMM count with no restores at all.
  std::uint64_t measure_compute_only(std::uint64_t iterations, std::uint64_t* errors) {
    pfkv::LookaheadConfig config = base_config;
 // k = 0 makes run_gemm() synchronise after every GEMM (that is what "serial"
 // means for the interleaved loop). Using it here would bake 64 extra stream
 // synchronisations into the compute baseline and make any overlapped run look
 // faster than compute alone. The baseline therefore enqueues back-to-back and
 // synchronises once, which is what "N GEMMs of work" actually costs.
    config.lookahead_k = 2;
    pfkv::LookaheadScheduler scheduler(config, pool);
    if (Error open_error = scheduler.open(); open_error) {
      ++*errors;
      return 0;
    }
    const std::uint64_t start = now_ns();
    for (std::size_t i = 0; i < options.blocks; ++i) {
      if (scheduler.run_gemm(iterations)) {
        ++*errors;
        break;
      }
    }
    if (Error err = scheduler.drain(); err) ++*errors;
    const std::uint64_t elapsed = now_ns() - start;
    scheduler.close();
    return elapsed;
  }

 // Interleaved pass: the measurement experiment 3 exists for.
  std::uint64_t measure_interleaved(int lookahead_k, std::uint64_t iterations, std::uint64_t* errors) {
    pfkv::LookaheadConfig config = base_config;
    config.lookahead_k = lookahead_k;
    pfkv::LookaheadScheduler scheduler(config, pool);
    if (Error open_error = scheduler.open(); open_error) {
      ++*errors;
      return 0;
    }
    const std::uint64_t start = now_ns();
    for (std::size_t i = 0; i < options.blocks; ++i) {
      const std::size_t ahead = i + static_cast<std::size_t>(lookahead_k) + 1;
      if (ahead < options.blocks) (void)scheduler.prefetch_block(id_at(ahead));
      if (scheduler.restore_block(id_at(i))) {
        ++*errors;
        break;
      }
      if (scheduler.run_gemm(iterations)) {
        ++*errors;
        break;
      }
    }
    if (Error err = scheduler.drain(); err) ++*errors;
    const std::uint64_t elapsed = now_ns() - start;
    scheduler.close();
    return elapsed;
  }
};

std::string csv_header() {
  return "# PagedFlashKV experiment 3: compute/IO overlap versus lookahead depth\n"
         "# comp_ms is N GEMMs alone, io_ms is the saturated per-block I/O period times N,\n"
         "# actual_ms is the interleaved restore+GEMM loop. overlap_pct comes from\n"
         "# pfkv::timing::compute_overlap_report(), which clamps it to [0,100].\n"
         "# speedup is the measured T_actual(k=0)/T_actual(k); impossible=yes means the\n"
         "# measurement beat physics and must be treated as timer noise, not as masking.\n"
         "preset,k,blocks,comp_ms,io_ms,actual_ms,overlap_pct,speedup_vs_k0,bottleneck,impossible,err\n";
}

} // namespace

int main(int argc, char** argv) {
  const Options options = parse_args(argc, argv);
  if (options.help) {
    print_usage(stdout);
    return 0;
  }
  if (options.dir.empty()) fail(kExitUsage, "--dir is required");

  const pfkv::StorePaths paths = pfkv::store_paths(options.dir);
  if (!std::filesystem::exists(paths.dir)) fail(kExitUsage, "store directory not found: " + paths.dir.string());
  if (!std::filesystem::exists(paths.data)) fail(kExitUsage, "store data file not found: " + paths.data.string());

  BackendConfig backend_config;
  backend_config.kind = BackendKind::ODirect;
  backend_config.data_path = paths.data;
  backend_config.manifest_path = paths.manifest;

  ODirectThreadPoolBackend backend(backend_config);
  const Error backend_error = backend.open();
  if (backend_error) {
    if (backend_error.code == pfkv::make_error_code(Errc::unsupported_direct_io)) {
      std::fprintf(stderr, "O_DIRECT unsupported: %s\n", backend_error.detail.c_str());
      return kExitNoDirect;
    }
    fail(kExitFailure, "backend.open(): " + backend_error.detail);
  }

  BlockPoolConfig pool_config;
  pool_config.slot_count = options.slot_count;
  BlockPool pool(pool_config, backend);

  pfkv::LookaheadConfig base_config;
  base_config.gemm_m = 1024;
  base_config.gemm_n = 1024;
  base_config.gemm_k = 1024;
  base_config.slot_count = options.slot_count;
  base_config.staging_slots = options.slot_count;
  base_config.register_host_memory = false; // Path A: the conservative baseline
  base_config.cublas_workspace_bytes = 32ull << 20;

  Runner runner{options, pool, base_config};

  std::printf("store=%s blocks=%zu slots=%zu repeats=%zu kernel=%s gemm=%zux%zux%zu fp16\n",
              options.dir.c_str(), options.blocks, options.slot_count, options.repeats, kernel_tag().c_str(),
              base_config.gemm_m, base_config.gemm_n, base_config.gemm_k);
  std::printf("%-6s %-2s %-10s %-10s %-10s %-9s %-8s %s\n", "preset", "k", "comp_ms", "io_ms", "actual_ms",
              "overlap%", "speedup", "bottleneck");

  std::string csv = csv_header();
  for (const ComputePreset& preset : kPresets) {
    std::vector<std::uint64_t> comp_samples;
    std::vector<std::uint64_t> io_samples;
    std::uint64_t errors = 0;
    for (std::size_t repeat = 0; repeat < options.repeats; ++repeat) {
      comp_samples.push_back(runner.measure_compute_only(preset.iterations, &errors));
      const Measurement io = runner.measure_io_only();
      if (io.ok) io_samples.push_back(io.io_total_ns);
      errors += io.err;
    }
    const std::uint64_t comp_ns = median(comp_samples);
    const std::uint64_t io_ns = median(io_samples);

    std::vector<std::uint64_t> actual_by_k;
    for (const int lookahead : {0, 1, 2}) {
      std::vector<std::uint64_t> samples;
      for (std::size_t repeat = 0; repeat < options.repeats; ++repeat) {
        samples.push_back(runner.measure_interleaved(lookahead, preset.iterations, &errors));
      }
      const std::uint64_t actual_ns = median(samples);
      actual_by_k.push_back(actual_ns);

      const double speedup_vs_k0 = lookahead == 0 || actual_by_k[0] == 0
                                       ? 1.0
                                       : static_cast<double>(actual_by_k[0]) / static_cast<double>(actual_ns);
      const pfkv::timing::OverlapReport report =
          pfkv::timing::compute_overlap_report(std::chrono::nanoseconds(comp_ns),
                                                 std::chrono::nanoseconds(io_ns),
                                                 std::chrono::nanoseconds(actual_ns));
      std::printf("%-6s %-2d %-10.3f %-10.3f %-10.3f %-9.1f %-8.2f %s%s\n", preset.name, lookahead,
                  static_cast<double>(comp_ns) / 1e6, static_cast<double>(io_ns) / 1e6,
                  static_cast<double>(actual_ns) / 1e6, report.overlap_efficiency_pct, speedup_vs_k0,
                  report.bottleneck, report.physically_impossible ? " (impossible)" : "");

      char row[384];
      std::snprintf(row, sizeof(row), "%s,%d,%zu,%.3f,%.3f,%.3f,%.1f,%.3f,%s,%s,%llu\n", preset.name, lookahead,
                    options.blocks, static_cast<double>(comp_ns) / 1e6, static_cast<double>(io_ns) / 1e6,
                    static_cast<double>(actual_ns) / 1e6, report.overlap_efficiency_pct, speedup_vs_k0,
                    report.bottleneck, report.physically_impossible ? "yes" : "no",
                    static_cast<unsigned long long>(errors));
      csv += row;

      std::printf(
          "SUMMARY exp=3 size=%s k=%d blocks=%zu repeats=%zu comp_ms=%.3f io_ms=%.3f actual_ms=%.3f "
          "overlap_pct=%.1f speedup=%.3f impossible=%s err=%llu\n",
          preset.name, lookahead, options.blocks, options.repeats, static_cast<double>(comp_ns) / 1e6,
          static_cast<double>(io_ns) / 1e6, static_cast<double>(actual_ns) / 1e6,
          report.overlap_efficiency_pct, speedup_vs_k0, report.physically_impossible ? "yes" : "no",
          static_cast<unsigned long long>(errors));
    }
  }

  if (std::FILE* out = std::fopen(options.out.c_str(), "wb")) {
    std::fwrite(csv.data(), 1, csv.size(), out);
    std::fclose(out);
    std::printf("csv written: %s\n", options.out.c_str());
  } else {
    std::fprintf(stderr, "cannot write %s\n", options.out.c_str());
  }
  return 0;
}
