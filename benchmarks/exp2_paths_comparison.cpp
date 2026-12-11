// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — experiment 2: host -> device transfer path comparison.
//
//  Path A  NVMe -> host pool -> pinned ring (CPU memcpy) -> VRAM
//          3 physical transfers, 1 of them a CPU copy.
//  Path B  NVMe -> cudaHostRegister'ed host pool -> VRAM
//          2 physical transfers, 0 CPU copies.
//
// The comparison is only meaningful together with the two costs Path B carries:
// how much host memory the driver accepts as registered, and what registration
// does to the process RSS. Both are measured here. Numbers from a WSL2 guest are
// labelled as such and must not be quoted as bare-metal device truth.
#include <cuda_runtime.h>
#include <stdlib.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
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
  std::size_t blocks = 1024;
  std::size_t threads = 16;
  std::size_t repeats = 5;
  std::size_t slot_count = 8;
  std::string out = "results/exp2_paths.csv";
  bool verify = true;
  bool help = false;
};

void print_usage(std::FILE* out) {
  std::fprintf(out,
               "usage: pfkv_bench_paths --dir <store> [options]\n"
               "  --dir <store>    store directory produced by pfkv_ingest\n"
               "  --blocks <n>     blocks to restore per timed run (default %zu)\n"
               "  --threads <n>    backend I/O threads (default %zu)\n"
               "  --repeat <n>     timed runs per path (default %zu)\n"
               "  --slot-count <n> host + VRAM slots (default %zu)\n"
               "  --no-verify      disable XXH64 payload verification (measure its cost)\n"
               "  --out <path>     CSV output (default results/exp2_paths.csv)\n"
               "  --help           this text\n"
               "exit codes: 0 ok, 2 usage, 3 O_DIRECT unsupported, 4 CUDA or I/O error\n",
               Options{}.blocks, Options{}.threads, Options{}.repeats, Options{}.slot_count);
}

void fail(int code, const std::string& message) {
  std::fprintf(stderr, "pfkv_bench_paths: %s\n", message.c_str());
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
    } else if (flag == "--threads") {
      if (!parse_size(value(), options.threads)) fail(kExitUsage, "invalid --threads");
    } else if (flag == "--repeat") {
      if (!parse_size(value(), options.repeats)) fail(kExitUsage, "invalid --repeat");
    } else if (flag == "--slot-count") {
      if (!parse_size(value(), options.slot_count)) fail(kExitUsage, "invalid --slot-count");
    } else if (flag == "--no-verify") {
      options.verify = false;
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

std::uint64_t proc_rss_kb() {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      const char* cursor = line.c_str() + 6;
      while (*cursor == ' ' || *cursor == '\t') ++cursor;
      return std::strtoull(cursor, nullptr, 10);
    }
  }
  return 0;
}

std::string kernel_tag() {
  std::ifstream version("/proc/version");
  std::string text;
  std::getline(version, text);
  if (text.find("microsoft") != std::string::npos || text.find("Microsoft") != std::string::npos) {
    return "WSL2-NON-DEVICE";
  }
  return "native";
}

struct PathResult {
  bool ok = false;
  double restore_mibps = 0.0;
  double restore_blocks_s = 0.0;
  std::uint64_t err = 0;
};

// Restores the block set through one scheduler configuration and reports
// throughput. Everything that can be warmed up is warmed before the clock starts.
PathResult run_restore_pass(const Options& options, BlockPool& pool, bool register_host,
                            pfkv::LookaheadConfig config, int lookahead_k) {
  PathResult result;
  config.register_host_memory = register_host;
  config.lookahead_k = lookahead_k;
  config.slot_count = options.slot_count;
  config.staging_slots = options.slot_count;

  pfkv::LookaheadScheduler scheduler(config, pool);
  const Error open_error = scheduler.open();
  if (open_error) {
    if (open_error.code == pfkv::make_error_code(Errc::unsupported)) {
      std::fprintf(stderr, "path B unavailable: %s\n", open_error.detail.c_str());
      return result;
    }
    fail(kExitFailure, "scheduler.open(): " + open_error.detail);
  }

  for (std::size_t i = 0; i < options.blocks; ++i) {
    if (scheduler.restore_block(static_cast<pfkv::BlockId>(i + 1))) break;
  }
  if (Error drain_error = scheduler.drain()) fail(kExitFailure, "warmup drain: " + drain_error.detail);

  const std::uint64_t start = now_ns();
  for (std::size_t i = 0; i < options.blocks; ++i) {
 // Prefetch the next k blocks so the NVMe stage actually pipelines; without
 // this each restore_block() would block on its own acquire.
    for (int ahead = 1; ahead <= lookahead_k; ++ahead) {
      const std::size_t next = i + static_cast<std::size_t>(ahead);
      if (next < options.blocks) (void)scheduler.prefetch_block(static_cast<pfkv::BlockId>(next + 1));
    }
    const Error err = scheduler.restore_block(static_cast<pfkv::BlockId>(i + 1));
    if (err) {
      ++result.err;
      break;
    }
  }
  if (Error drain_error = scheduler.drain()) fail(kExitFailure, "drain: " + drain_error.detail);
  const std::uint64_t elapsed = now_ns() - start;

  scheduler.close();

  const double seconds = static_cast<double>(elapsed) / 1e9;
  const double bytes = static_cast<double>(options.blocks) * static_cast<double>(pfkv::kBlockSizeBytes);
  result.ok = result.err == 0;
  result.restore_mibps = (bytes / (1024.0 * 1024.0)) / seconds;
  result.restore_blocks_s = static_cast<double>(options.blocks) / seconds;
  return result;
}

double measure_memcpy_mibps(std::size_t block_bytes, int* iterations_out) {
  std::vector<std::byte> source(block_bytes);
  std::vector<std::byte> destination(block_bytes);
  for (std::size_t i = 0; i < block_bytes; ++i) source[i] = static_cast<std::byte>(i * 31u + 7u);

  std::memcpy(destination.data(), source.data(), block_bytes);
  int iterations = 0;
  const std::uint64_t start = now_ns();
  while (iterations < 10000 && (now_ns() - start) < 500000000ull) {
    std::memcpy(destination.data(), source.data(), block_bytes);
    ++iterations;
  }
  const std::uint64_t elapsed = now_ns() - start;
  if (iterations_out != nullptr) *iterations_out = iterations;
  const double seconds = static_cast<double>(elapsed) / 1e9;
  const double mib = static_cast<double>(iterations) * static_cast<double>(block_bytes) / (1024.0 * 1024.0);
  return seconds > 0.0 ? mib / seconds : 0.0;
}

struct RegisterProbe {
  bool any = false;
  std::size_t registered_bytes = 0;
  int first_error = 0;
  std::string first_error_text;
  std::uint64_t rss_delta_kb = 0;
};

// Registers the pool host memory in chunks until the driver refuses: the
// failure point is the driver's pin budget for this process.
RegisterProbe probe_register_budget(std::byte* base, std::size_t total, std::size_t chunk) {
  RegisterProbe probe;
  if (base == nullptr || total == 0 || chunk == 0) return probe;
  const std::uint64_t rss_before = proc_rss_kb();

  std::vector<std::pair<std::byte*, std::size_t>> registered;
  for (std::size_t offset = 0; offset + chunk <= total; offset += chunk) {
    const cudaError_t status = cudaHostRegister(base + offset, chunk, cudaHostRegisterDefault);
    if (status != cudaSuccess) {
      probe.first_error = static_cast<int>(status);
      probe.first_error_text = cudaGetErrorString(status);
      break;
    }
    registered.emplace_back(base + offset, chunk);
    probe.registered_bytes += chunk;
  }
  const std::uint64_t rss_after = proc_rss_kb();
  probe.rss_delta_kb = rss_after > rss_before ? rss_after - rss_before : 0;
  probe.any = !registered.empty();

  for (auto& entry : registered) cudaHostUnregister(entry.first);
  return probe;
}

std::string csv_header() {
  return "# PagedFlashKV experiment 2: Path A (staging ring) vs Path B (cudaHostRegister)\n"
         "# One row per path. throughput is wall time of N restore_block calls plus drain.\n"
         "# cpu_memcpy_mibps is the single-thread copy Path A pays and Path B avoids.\n"
         "# registered_mib is how much of the host pool the driver accepted in one go.\n"
         "# rss_delta_kb is /proc/self/status VmRSS before and after that registration.\n"
         "path,k,blocks,threads,restore_mibps,restore_blocks_s,cpu_memcpy_mibps,err\n";
}

struct PathSummary {
  std::string name;
  int k = 0;
  bool ok = false;
  double median_mibps = 0.0;
  std::uint64_t errors = 0;
  std::string note;
};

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
  backend_config.io_threads = options.threads;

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
  pool_config.verify_checksums = options.verify;
  BlockPool pool(pool_config, backend);

  std::printf("store=%s blocks=%zu threads=%zu repeats=%zu slots=%zu verify=%s kernel=%s\n",
              options.dir.c_str(), options.blocks, options.threads, options.repeats, options.slot_count,
              options.verify ? "on" : "off", kernel_tag().c_str());

  int memcpy_iterations = 0;
  const double memcpy_mibps = measure_memcpy_mibps(pfkv::kBlockSizeBytes, &memcpy_iterations);

  pfkv::LookaheadConfig cuda_config;
  cuda_config.gemm_m = 64;
  cuda_config.gemm_n = 64;
  cuda_config.gemm_k = 64;
  cuda_config.cublas_workspace_bytes = 1u << 20;

 // Two regimes per path: serial (k=0, one read in flight, full latency visible)
 // and pipelined (k=2, two prefetches ahead, saturated stage). The path
 // difference can only show up in the pipelined regime.
  std::vector<PathSummary> summaries;
  for (const std::string path_name : {std::string("A"), std::string("B")}) {
    for (const int lookahead : {0, 2}) {
      PathSummary summary;
      summary.name = path_name;
      summary.k = lookahead;
      std::vector<double> samples;
      for (std::size_t run = 0; run < options.repeats; ++run) {
        const PathResult result = run_restore_pass(options, pool, path_name == "B", cuda_config, lookahead);
        if (!result.ok && samples.empty()) {
          summary.note = (path_name == "B") ? "Path B unavailable" : "restore failed";
          summary.errors = result.err;
          break;
        }
        samples.push_back(result.restore_mibps);
        summary.errors += result.err;
      }
      if (!samples.empty()) {
        std::sort(samples.begin(), samples.end());
        summary.ok = true;
        summary.median_mibps = samples[samples.size() / 2];
        summary.note = (path_name == "A") ? "3 transfers, 1 CPU copy" : "2 transfers, 0 CPU copies";
      }
      summaries.push_back(summary);
    }
  }

 // The pool is far too small to find the driver's pin budget (2 MiB for the
 // default 8 slots), so probe a dedicated 512 MiB buffer in 64 MiB chunks.
  constexpr std::size_t kProbeBytes = 512ull << 20;
  constexpr std::size_t kProbeChunk = 64ull << 20;
  void* probe_buffer = nullptr;
  RegisterProbe probe;
  if (posix_memalign(&probe_buffer, pfkv::kPageSizeBytes, kProbeBytes) == 0) {
    probe = probe_register_budget(static_cast<std::byte*>(probe_buffer), kProbeBytes, kProbeChunk);
    std::free(probe_buffer);
  }

  std::printf("\n%-4s %-3s %-14s %-34s %s\n", "path", "k", "restore MiB/s", "physical description", "status");
  for (const PathSummary& summary : summaries) {
    std::printf("%-4s %-3d %-14.2f %-34s %s\n", summary.name.c_str(), summary.k, summary.median_mibps,
                summary.note.c_str(), summary.ok ? "ok" : "unavailable");
  }
  std::printf("\n%zu-byte block CPU memcpy (single thread): %.2f MiB/s over %d iterations\n",
              pfkv::kBlockSizeBytes, memcpy_mibps, memcpy_iterations);
  std::printf("cudaHostRegister budget: %.1f MiB accepted, first failure %d (%s), VmRSS delta %llu KiB\n",
              static_cast<double>(probe.registered_bytes) / (1024.0 * 1024.0), probe.first_error,
              probe.first_error_text.empty() ? "none" : probe.first_error_text.c_str(),
              static_cast<unsigned long long>(probe.rss_delta_kb));

  for (const PathSummary& summary : summaries) {
    const double blocks_per_second =
        (summary.median_mibps * 1024.0 * 1024.0) / static_cast<double>(pfkv::kBlockSizeBytes);
    std::printf(
        "SUMMARY exp=2 path=%s k=%d blocks=%zu threads=%zu repeats=%zu restore_mibps=%.2f restore_blocks_s=%.1f "
        "cpu_memcpy_mibps=%.2f register_ok=%s registered_mib=%.1f rss_delta_kb=%llu err=%llu\n",
        summary.name.c_str(), summary.k, options.blocks, options.threads, options.repeats, summary.median_mibps,
        blocks_per_second, memcpy_mibps, probe.any ? "yes" : "no",
        static_cast<double>(probe.registered_bytes) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(probe.rss_delta_kb),
        static_cast<unsigned long long>(summary.errors));
  }

  std::string csv = csv_header();
  for (const PathSummary& summary : summaries) {
    char row[256];
    std::snprintf(row, sizeof(row), "%s,%d,%zu,%zu,%.2f,%.1f,%.2f,%llu\n", summary.name.c_str(), summary.k,
                  options.blocks, options.threads, summary.median_mibps,
                  (summary.median_mibps * 1024.0 * 1024.0) / static_cast<double>(pfkv::kBlockSizeBytes),
                  memcpy_mibps, static_cast<unsigned long long>(summary.errors));
    csv += row;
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
