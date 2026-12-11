// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — experiment 9: io_uring vs the blocking pread thread pool.
//
// Same store, same O_DIRECT file, same 256 KiB blocks, same queue depth. The only
// difference is who waits: a pool of std::jthreads blocked in pread(), or one
// completion thread draining an io_uring. This answers whether the thread handoff
// costs anything at this block size.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "pfkv/lookahead_scheduler.hpp"
#include "pfkv/storage_backend.hpp"
#include "pfkv/store_layout.hpp"
#include "pfkv/types.hpp"

namespace {

using pfkv::BackendConfig;
using pfkv::BackendKind;
using pfkv::BlockId;
using pfkv::Error;
using pfkv::Errc;
using pfkv::IStorageBackend;

constexpr int kExitUsage = 2;
constexpr int kExitFailure = 4;

std::uint64_t now_ns() noexcept {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
 .count());
}

struct Options {
  std::string dir;
  std::string out = "results/exp9_uring.csv";
  std::size_t blocks = 2048;
  std::size_t qd = 16;
  std::size_t rounds = 3;
  std::size_t threads = 16;
};

void fail(int code, const std::string& message) {
  std::fprintf(stderr, "pfkv_bench_uring: %s\n", message.c_str());
  std::exit(code);
}

// Counts down the outstanding completions of one batch.
struct BatchWaiter {
  std::mutex mu;
  std::condition_variable cv;
  std::size_t remaining = 0;
  std::vector<std::uint64_t> latencies_ns;
  std::size_t errors = 0;

  static void on_done(void* ctx, const Error& err, std::size_t) noexcept {
    auto* self = static_cast<BatchWaiter*>(ctx);
    std::lock_guard<std::mutex> lock(self->mu);
    if (static_cast<bool>(err.code)) ++self->errors;
    if (self->remaining > 0) --self->remaining;
    self->cv.notify_all();
  }

  void wait() {
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [this] { return remaining == 0; });
  }
};

struct BackendRun {
  std::size_t samples = 0;
  std::size_t errors = 0;
  double mibps = 0.0;
  double iops = 0.0;
  pfkv::timing::LatencySummary latency;
};

BackendRun run_backend(BackendKind kind, const Options& options, const pfkv::StorePaths& paths) {
  BackendConfig config;
  config.kind = kind;
  config.data_path = paths.data;
  config.manifest_path = paths.manifest;
  config.io_threads = options.threads;
  config.io_batch = options.qd; // one submit syscall per batch, then flush()

  auto created = pfkv::make_backend(config);
  if (!created.ok()) fail(kExitFailure, "make_backend: " + created.error().detail);
  std::unique_ptr<IStorageBackend> backend = std::move(created).value();
  if (const Error err = backend->open(); err) fail(kExitFailure, backend->describe() + ": " + err.detail);

  const std::size_t qd = options.qd;
  std::vector<pfkv::AlignedBuffer> buffers;
  buffers.reserve(qd);
  for (std::size_t i = 0; i < qd; ++i) {
    auto buffer = pfkv::AlignedBuffer::allocate(pfkv::kBlockSizeBytes);
    if (!buffer.ok()) fail(kExitFailure, "aligned buffer: " + buffer.error().detail);
    buffers.push_back(std::move(buffer).value());
  }

  std::vector<std::uint64_t> latencies;
  latencies.reserve(options.blocks * options.rounds);
  std::size_t errors = 0;

  const std::uint64_t start = now_ns();
  for (std::size_t round = 0; round < options.rounds; ++round) {
    for (std::size_t base = 0; base < options.blocks; base += qd) {
      const std::size_t batch = std::min(qd, options.blocks - base);
      BatchWaiter waiter;
      waiter.remaining = batch;
      waiter.latencies_ns.reserve(batch);
      std::vector<std::uint64_t> stamps(batch);
      for (std::size_t i = 0; i < batch; ++i) {
        stamps[i] = now_ns();
        const BlockId id = static_cast<BlockId>(base + i + 1);
        const Error err = backend->submit_read(id, buffers[i].bytes(), buffers[i].size(), &waiter,
                                               &BatchWaiter::on_done);
        if (static_cast<bool>(err.code)) {
          ++errors;
          std::lock_guard<std::mutex> lock(waiter.mu);
          --waiter.remaining;
        }
      }
      if (auto* uring = dynamic_cast<pfkv::IoUringBackend*>(backend.get())) uring->flush();
      waiter.wait();
      errors += waiter.errors;
      const std::uint64_t done = now_ns();
      for (std::size_t i = 0; i < batch; ++i) latencies.push_back(done - stamps[i]);
    }
  }
  const std::uint64_t elapsed = now_ns() - start;

  BackendRun result;
  result.samples = latencies.size();
  result.errors = errors;
  const double seconds = static_cast<double>(elapsed) / 1e9;
  const double bytes = static_cast<double>(result.samples) * static_cast<double>(pfkv::kBlockSizeBytes);
  result.mibps = seconds > 0.0 ? (bytes / (1024.0 * 1024.0)) / seconds : 0.0;
  result.iops = seconds > 0.0 ? static_cast<double>(result.samples) / seconds : 0.0;
  result.latency = pfkv::timing::summarize_latencies(std::move(latencies));
  backend->close();
  return result;
}

} // namespace

int main(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    const auto value = [&]() -> const char* {
      if (i + 1 >= argc) fail(kExitUsage, "missing value for " + flag);
      return argv[++i];
    };
    if (flag == "--dir") {
      options.dir = value();
    } else if (flag == "--out") {
      options.out = value();
    } else if (flag == "--blocks") {
      options.blocks = std::strtoull(value(), nullptr, 10);
    } else if (flag == "--qd") {
      options.qd = std::strtoull(value(), nullptr, 10);
    } else if (flag == "--rounds") {
      options.rounds = std::strtoull(value(), nullptr, 10);
    } else if (flag == "--threads") {
      options.threads = std::strtoull(value(), nullptr, 10);
    } else if (flag == "--help" || flag == "-h") {
      std::printf("usage: pfkv_bench_uring --dir <store> [--qd 16] [--blocks 2048] [--rounds 3]\n");
      return 0;
    } else {
      fail(kExitUsage, "unknown option " + flag);
    }
  }
  if (options.dir.empty()) fail(kExitUsage, "--dir is required");
  const pfkv::StorePaths paths = pfkv::store_paths(options.dir);

  std::printf("%-10s %-5s %-6s %10s %10s %10s %10s %10s %8s\n", "backend", "qd", "thr", "MiB/s", "IOPS",
              "p50_us", "p99_us", "p999_us", "errors");
  std::string csv =
      "# PagedFlashKV experiment 9: io_uring vs blocking pread pool, same O_DIRECT file\n"
      "backend,qd,threads,blocks,samples,mibps,iops,p50_us,p99_us,p999_us,errors\n";
  char line[512];

  for (const auto& pair : {std::pair<BackendKind, const char*>{BackendKind::ODirect, "pread-pool"},
                           std::pair<BackendKind, const char*>{BackendKind::IoUring, "io_uring"}}) {
    const BackendRun run = run_backend(pair.first, options, paths);
    std::printf("%-10s %-5zu %-6zu %10.1f %10.0f %10.1f %10.1f %10.1f %8zu\n", pair.second, options.qd,
                options.threads, run.mibps, run.iops, static_cast<double>(run.latency.p50_ns) / 1e3,
                static_cast<double>(run.latency.p99_ns) / 1e3,
                static_cast<double>(run.latency.p999_ns) / 1e3, run.errors);
    std::snprintf(line, sizeof(line), "%s,%zu,%zu,%zu,%zu,%.1f,%.0f,%.1f,%.1f,%.1f,%zu\n", pair.second,
                  options.qd, options.threads, options.blocks, run.samples, run.mibps, run.iops,
                  static_cast<double>(run.latency.p50_ns) / 1e3,
                  static_cast<double>(run.latency.p99_ns) / 1e3,
                  static_cast<double>(run.latency.p999_ns) / 1e3, run.errors);
    csv += line;
    std::printf("SUMMARY exp=9 backend=%s qd=%zu threads=%zu blocks=%zu samples=%zu mibps=%.1f iops=%.0f "
                "p50_us=%.1f p99_us=%.1f p999_us=%.1f err=%zu\n",
                pair.second, options.qd, options.threads, options.blocks, run.samples, run.mibps, run.iops,
                static_cast<double>(run.latency.p50_ns) / 1e3,
                static_cast<double>(run.latency.p99_ns) / 1e3,
                static_cast<double>(run.latency.p999_ns) / 1e3, run.errors);
  }

  if (std::FILE* out = std::fopen(options.out.c_str(), "wb")) {
    std::fwrite(csv.data(), 1, csv.size(), out);
    std::fclose(out);
    std::printf("csv written: %s\n", options.out.c_str());
  }
  return 0;
}