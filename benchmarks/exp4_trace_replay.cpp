// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — experiment 4: open-loop replay of the Mooncake tool-agent trace
//. This is the only experiment whose arrival process is real: the
// inter-arrival times and the requested block ids come from 23 608 recorded agent
// requests instead of a synthetic loop.
//
// Replay is open loop: every request is scheduled against an absolute clock and
// its latency is measured from the scheduled instant, so a slow restore does not
// reduce the offered load (the coordinated-omission bias a closed loop would
// introduce). Time compression via --speed is reported, because compressing the
// timeline raises instantaneous queue pressure.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "pfkv/block_pool.hpp"
#include "pfkv/replay.hpp"
#include "pfkv/storage_backend.hpp"
#include "pfkv/store_layout.hpp"

#include "pfkv/types.hpp"

namespace {

using pfkv::BlockId;
using pfkv::BlockPool;
using pfkv::BlockPoolConfig;
using pfkv::BackendConfig;
using pfkv::BackendKind;
using pfkv::Error;
using pfkv::Errc;
using pfkv::ODirectThreadPoolBackend;

constexpr int kExitUsage = 2;
constexpr int kExitNoDirect = 3;
constexpr int kExitFailure = 4;

struct Options {
  std::string trace;
  std::string store;
  std::string out = "results/exp4_trace.csv";
  std::size_t requests = 2000;
  std::size_t blocks_per_chunk = 1;
  std::size_t slots = 256;
  std::size_t threads = 16;
  double speed = 100.0;
 // "pool"  : BlockPool + 16 I/O threads + prefetch (the engine under test)
 // "naive" : one serial O_DIRECT pread per block, no cache, no threads. This is
 //          the ablation baseline: same trace, same store, same device, plainly
 //          written loop. It is the only comparison this repository can make
 //          without pretending to be another system.
  std::string mode = "pool";
  bool prepare = false;
  bool help = false;
};

void print_usage(std::FILE* out) {
  std::fprintf(out,
               "usage: pfkv_bench_trace --trace <toolagent_trace.jsonl> [options]\n"
               "  --trace <path>     Mooncake trace file (required)\n"
               "  --requests <n>     requests to replay (default %zu)\n"
               "  --blocks-per-chunk hash_id -> 256 KiB blocks (default %zu)\n"
               "  --slots <n>        host pool slots = simulated cache size (default %zu)\n"
               "  --threads <n>      backend I/O threads (default %zu)\n"
               "  --speed <x>        replay time compression (default %.0f)\n"
               "  --store <dir>      store directory (required unless --prepare)\n"
               "  --mode <m>         pool | naive (default pool; naive = serial pread baseline)\n"
               "  --out <path>       CSV output (default results/exp4_trace.csv)\n"
               "  --prepare          only report the dense block count K this trace needs,\n"
               "                     then run: pfkv_ingest --dir <store> --blocks K\n"
               "  --help             this text\n"
               "exit codes: 0 ok, 2 usage, 3 O_DIRECT unsupported, 4 I/O error\n",
               Options{}.requests, Options{}.blocks_per_chunk, Options{}.slots, Options{}.threads,
               Options{}.speed);
}

void fail(int code, const std::string& message) {
  std::fprintf(stderr, "pfkv_bench_trace: %s\n", message.c_str());
  std::exit(code);
}

bool parse_size(const char* text, std::size_t& out) {
  if (text == nullptr || *text == '\0') return false;
  char* end = nullptr;
  errno = 0;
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
    if (flag == "--trace") {
      options.trace = value();
    } else if (flag == "--store") {
      options.store = value();
    } else if (flag == "--requests") {
      if (!parse_size(value(), options.requests)) fail(kExitUsage, "invalid --requests");
    } else if (flag == "--blocks-per-chunk") {
      if (!parse_size(value(), options.blocks_per_chunk)) fail(kExitUsage, "invalid --blocks-per-chunk");
    } else if (flag == "--slots") {
      if (!parse_size(value(), options.slots)) fail(kExitUsage, "invalid --slots");
    } else if (flag == "--threads") {
      if (!parse_size(value(), options.threads)) fail(kExitUsage, "invalid --threads");
    } else if (flag == "--out") {
      options.out = value();
    } else if (flag == "--speed") {
      options.speed = std::strtod(value(), nullptr);
      if (!(options.speed > 0.0)) fail(kExitUsage, "invalid --speed");
    } else if (flag == "--mode") {
      options.mode = value();
      if (options.mode != "pool" && options.mode != "naive") fail(kExitUsage, "--mode must be pool or naive");
    } else if (flag == "--prepare") {
      options.prepare = true;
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

// Dense renaming: the trace's block ids are 64-bit hashes that no store carries,
// so each unique id is mapped to a small dense id in first-appearance order. The
// sharing structure (which requests hit which prefix blocks) is preserved exactly.
using DenseMap = std::unordered_map<BlockId, BlockId>;

DenseMap build_dense_map(const std::vector<pfkv::TraceRequest>& trace) {
  DenseMap map;
  map.reserve(trace.size() * 16);
  BlockId next = 1;
  for (const pfkv::TraceRequest& request : trace) {
    for (BlockId id : request.block_ids) {
      auto it = map.find(id);
      if (it == map.end()) map.emplace(id, next++);
    }
  }
  return map;
}

} // namespace

// Serial O_DIRECT baseline: one pread per block on the calling thread, no cache,
// no queue, no prefetch. If the engine does not beat this on the same trace and
// the same file, the concurrency machinery is not earning its complexity.
int run_naive(const Options& options, const std::vector<pfkv::TraceRequest>& trace,
              const DenseMap& dense) {
  const pfkv::StorePaths paths = pfkv::store_paths(options.store);
  pfkv::Result<pfkv::Manifest> manifest = pfkv::Manifest::load(paths.manifest);
  if (!manifest.ok()) fail(kExitFailure, "manifest: " + manifest.error().detail);

  const int fd = ::open(paths.data.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  if (fd < 0) fail(kExitFailure, "open(O_DIRECT) failed: " + std::string(std::strerror(errno)));

  void* buffer = nullptr;
  if (posix_memalign(&buffer, pfkv::kPageSizeBytes, pfkv::kBlockSizeBytes) != 0) {
    ::close(fd);
    fail(kExitFailure, "posix_memalign failed");
  }

  std::vector<std::uint64_t> latency_ns;
  latency_ns.reserve(trace.size() * 8);
  std::uint64_t restores = 0;
  std::uint64_t errors = 0;
  std::uint64_t max_lag_ns = 0;

  const std::uint64_t replay_start = now_ns();
  pfkv::OpenLoopDriver driver;
  const pfkv::ReplayStats stats = driver.run(
      trace,
      [&](const pfkv::TraceRequest& request, std::uint64_t scheduled_ns) {
        const std::uint64_t scheduled_abs = replay_start + scheduled_ns;
        for (BlockId id : request.block_ids) {
          const BlockId dense_id = dense.at(id);
          const pfkv::ManifestEntry* entry = manifest.value().find(dense_id);
          const std::uint64_t before = now_ns();
          if (before > scheduled_abs) {
            const std::uint64_t lag = before - scheduled_abs;
            if (lag > max_lag_ns) max_lag_ns = lag;
          }
          if (entry == nullptr) {
            ++errors;
            continue;
          }
          const ssize_t got = ::pread(fd, buffer, pfkv::kBlockSizeBytes,
                                      static_cast<off_t>(entry->offset_bytes));
          const std::uint64_t done = now_ns();
          if (got != static_cast<ssize_t>(pfkv::kBlockSizeBytes)) {
            ++errors;
            continue;
          }
          latency_ns.push_back(done > scheduled_abs ? done - scheduled_abs : 0);
          ++restores;
        }
      },
      options.speed);

  ::close(fd);
  std::free(buffer);

  const double elapsed_s = static_cast<double>(now_ns() - replay_start) / 1e9;
  std::vector<std::uint64_t> sorted = latency_ns;
  std::sort(sorted.begin(), sorted.end());
  const auto percentile = [&sorted](double p) -> std::uint64_t {
    if (sorted.empty()) return 0;
    const double rank = std::ceil(p / 100.0 * static_cast<double>(sorted.size()));
    std::size_t index = rank <= 1.0 ? 0 : static_cast<std::size_t>(rank) - 1;
    if (index >= sorted.size()) index = sorted.size() - 1;
    return sorted[index];
  };

  std::printf("mode=naive (serial O_DIRECT pread, no cache, no threads)\n");
  std::printf("requests_issued=%llu elapsed_s=%.3f restores=%llu errors=%llu max_lag_ms=%.2f\n",
              static_cast<unsigned long long>(stats.requests_issued), elapsed_s,
              static_cast<unsigned long long>(restores), static_cast<unsigned long long>(errors),
              static_cast<double>(max_lag_ns) / 1e6);
  std::printf("latency from scheduled instant: p50=%.2f ms p99=%.2f ms p999=%.2f ms\n",
              static_cast<double>(percentile(50.0)) / 1e6, static_cast<double>(percentile(99.0)) / 1e6,
              static_cast<double>(percentile(99.9)) / 1e6);
  std::printf(
      "SUMMARY exp=4 mode=naive requests=%llu blocks=%zu speed=%.3f restores=%llu hit_ratio=0.000 "
      "elapsed_s=%.3f p50_ms=%.2f p99_ms=%.2f p999_ms=%.2f lag_violations=%llu errors=%llu\n",
      static_cast<unsigned long long>(stats.requests_issued), dense.size(), options.speed,
      static_cast<unsigned long long>(restores), elapsed_s, static_cast<double>(percentile(50.0)) / 1e6,
      static_cast<double>(percentile(99.0)) / 1e6, static_cast<double>(percentile(99.9)) / 1e6,
      static_cast<unsigned long long>(stats.schedule_lag_violations),
      static_cast<unsigned long long>(errors));
  return 0;
}

int main(int argc, char** argv) {
  const Options options = parse_args(argc, argv);
  if (options.help) {
    print_usage(stdout);
    return 0;
  }
  if (options.trace.empty()) fail(kExitUsage, "--trace is required");

  pfkv::Result<std::vector<pfkv::TraceRequest>> loaded =
      pfkv::load_mooncake_trace(options.trace, options.requests, options.blocks_per_chunk);
  if (!loaded.ok()) fail(kExitFailure, "trace: " + loaded.error().detail);
  const std::vector<pfkv::TraceRequest>& trace = loaded.value();
  if (trace.empty()) fail(kExitFailure, "trace contained no requests");

  const DenseMap dense = build_dense_map(trace);
  std::printf("trace=%s requests=%zu blocks_per_chunk=%zu unique_blocks=%zu span_s=%.3f\n",
              options.trace.c_str(), trace.size(), options.blocks_per_chunk, dense.size(),
              static_cast<double>(trace.back().timestamp_us - trace.front().timestamp_us) / 1e6);
  if (options.prepare) {
    std::printf("prepare: run  pfkv_ingest --dir <store> --blocks %zu\n", dense.size());
    return 0;
  }
  if (options.store.empty()) fail(kExitUsage, "--store is required (or use --prepare)");
  if (options.mode == "naive") return run_naive(options, trace, dense);

  const pfkv::StorePaths paths = pfkv::store_paths(options.store);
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
  if (backend.block_count() < dense.size()) {
    fail(kExitFailure, "store has " + std::to_string(backend.block_count()) + " blocks but the trace maps " +
                           std::to_string(dense.size()) + " unique ids: rerun with --prepare and ingest more");
  }

  BlockPoolConfig pool_config;
  pool_config.slot_count = options.slots;
  BlockPool pool(pool_config, backend);
  std::printf("store=%s blocks=%zu slots=%zu threads=%zu speed=%.3fx kernel=%s\n", options.store.c_str(),
              backend.block_count(), options.slots, options.threads, options.speed, kernel_tag().c_str());

 // Latency is measured from the scheduled instant, not from issue: that is the
 // whole point of an open-loop replay.
  std::vector<std::uint64_t> latency_ns;
  latency_ns.reserve(trace.size() * 8);
  std::uint64_t restores = 0;
  std::uint64_t hits_before = 0;
  std::uint64_t misses = 0;
  std::uint64_t errors = 0;
  std::uint64_t max_lag_ns = 0;

  const std::uint64_t replay_start = now_ns();
  pfkv::OpenLoopDriver driver;
  const pfkv::ReplayStats stats = driver.run(
      trace,
      [&](const pfkv::TraceRequest& request, std::uint64_t scheduled_ns) {
        const std::uint64_t scheduled_abs = replay_start + scheduled_ns;
 // Issue the whole request's reads before consuming any of them: a request
 // touches 14-28 blocks, and acquiring them one at a time would serialise
 // the I/O and measure the driver instead of the cache.
        for (BlockId id : request.block_ids) (void)pool.prefetch(dense.at(id));
        for (BlockId id : request.block_ids) {
          const BlockId dense_id = dense.at(id);
          const std::uint64_t before = now_ns();
          if (before > scheduled_abs) {
            const std::uint64_t lag = before - scheduled_abs;
            if (lag > max_lag_ns) max_lag_ns = lag;
          }
          pfkv::Result<pfkv::PinnedBlock> pinned = pool.acquire(dense_id);
          const std::uint64_t done = now_ns();
          if (!pinned.ok()) {
            ++errors;
            continue;
          }
          latency_ns.push_back(done > scheduled_abs ? done - scheduled_abs : 0);
          ++restores;
          pinned.value().reset();
        }
        const pfkv::BlockPoolStats pool_stats = pool.stats();
        hits_before = pool_stats.hits;
        misses = pool_stats.misses;
      },
      options.speed);

  const double elapsed_s = static_cast<double>(now_ns() - replay_start) / 1e9;
  const std::vector<std::uint64_t> sorted = [&] {
    std::vector<std::uint64_t> copy = latency_ns;
    std::sort(copy.begin(), copy.end());
    return copy;
  }();
  const auto percentile = [&sorted](double p) -> std::uint64_t {
    if (sorted.empty()) return 0;
    const double rank = std::ceil(p / 100.0 * static_cast<double>(sorted.size()));
    std::size_t index = rank <= 1.0 ? 0 : static_cast<std::size_t>(rank) - 1;
    if (index >= sorted.size()) index = sorted.size() - 1;
    return sorted[index];
  };

  const pfkv::BlockPoolStats pool_stats = pool.stats();
  const std::uint64_t total_lookups = pool_stats.hits + pool_stats.misses;
  const double hit_ratio = total_lookups > 0
                               ? static_cast<double>(pool_stats.hits) / static_cast<double>(total_lookups)
                               : 0.0;
  const double offered_rps = elapsed_s > 0.0 ? static_cast<double>(stats.requests_issued) / elapsed_s : 0.0;

  std::printf("\nrequests_issued=%llu span_scheduled_s=%.3f elapsed_s=%.3f offered_req_s=%.1f lag_violations=%llu\n",
              static_cast<unsigned long long>(stats.requests_issued),
              static_cast<double>(stats.total_scheduled.count()) / 1e9, elapsed_s, offered_rps,
              static_cast<unsigned long long>(stats.schedule_lag_violations));
  std::printf("block lookups=%llu hits=%llu misses=%llu hit_ratio=%.3f errors=%llu max_lag_ms=%.2f\n",
              static_cast<unsigned long long>(total_lookups),
              static_cast<unsigned long long>(pool_stats.hits),
              static_cast<unsigned long long>(pool_stats.misses), hit_ratio,
              static_cast<unsigned long long>(errors), static_cast<double>(max_lag_ns) / 1e6);
  std::printf("latency from scheduled instant: p50=%.2f ms p90=%.2f ms p99=%.2f ms p999=%.2f ms max=%.2f ms\n",
              static_cast<double>(percentile(50.0)) / 1e6, static_cast<double>(percentile(90.0)) / 1e6,
              static_cast<double>(percentile(99.0)) / 1e6, static_cast<double>(percentile(99.9)) / 1e6,
              sorted.empty() ? 0.0 : static_cast<double>(sorted.back()) / 1e6);

  std::printf(
      "SUMMARY exp=4 requests=%llu blocks=%zu slots=%zu speed=%.3f restores=%llu hit_ratio=%.3f "
      "offered_req_s=%.1f p50_ms=%.2f p99_ms=%.2f p999_ms=%.2f lag_violations=%llu errors=%llu\n",
      static_cast<unsigned long long>(stats.requests_issued), dense.size(), options.slots, options.speed,
      static_cast<unsigned long long>(restores), hit_ratio, offered_rps,
      static_cast<double>(percentile(50.0)) / 1e6, static_cast<double>(percentile(99.0)) / 1e6,
      static_cast<double>(percentile(99.9)) / 1e6,
      static_cast<unsigned long long>(stats.schedule_lag_violations),
      static_cast<unsigned long long>(errors));
  (void)hits_before;
  (void)misses;

  std::string csv =
      "# PagedFlashKV experiment 4: open-loop replay of the Mooncake tool-agent trace\n"
      "# Latency is measured from each request's scheduled instant (coordinated-omission\n"
      "# free); speed compresses the trace timeline, which raises queue pressure.\n"
      "# unique_blocks is the dense rename count; the store must hold at least that many.\n"
      "requests,unique_blocks,slots,speed,restores,hit_ratio,offered_req_s,p50_ms,p99_ms,p999_ms,"
      "lag_violations,errors\n";
  char row[512];
  std::snprintf(row, sizeof(row), "%llu,%zu,%zu,%.1f,%llu,%.3f,%.1f,%.2f,%.2f,%.2f,%llu,%llu\n",
                static_cast<unsigned long long>(stats.requests_issued), dense.size(), options.slots,
                options.speed, static_cast<unsigned long long>(restores), hit_ratio, offered_rps,
                static_cast<double>(percentile(50.0)) / 1e6, static_cast<double>(percentile(99.0)) / 1e6,
                static_cast<double>(percentile(99.9)) / 1e6,
                static_cast<unsigned long long>(stats.schedule_lag_violations),
                static_cast<unsigned long long>(errors));
  csv += row;
  if (std::FILE* out = std::fopen(options.out.c_str(), "wb")) {
    std::fwrite(csv.data(), 1, csv.size(), out);
    std::fclose(out);
    std::printf("csv written: %s\n", options.out.c_str());
  }
  return 0;
}
