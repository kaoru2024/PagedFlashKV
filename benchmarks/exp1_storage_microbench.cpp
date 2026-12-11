// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — experiment 1: storage-path microbenchmark.
//
// This tool deliberately measures the whole read path the runtime will use, not
// a synthetic memcpy: every sample is one 256 KiB block read through the same
// IStorageBackend the BlockPool drives. The measurement is open-loop in the only
// sense the contract fixes: the block order is a precomputed shuffle shared by
// every mode, so the offered sequence cannot adapt to observed latency. Requests
// are admitted in batches of qd and the batch is drained completely before the
// next one (that barrier is part of the number and is stated in the CSV header).
//
// Honesty rules that the output depends on:
//  * latency = completion_ts - accepted submit timestamp for that block, never
//    a per-pass average; a completion that races the post-call stamp is
//    anchored at the pre-call stamp and counted in timestamp_races;
//  * failed reads are counted, never retried or dropped;
//  * O_DIRECT is labelled as page-cache bypass and buffered runs are labelled
//    cache-warm unless --cold really dropped the page cache (which needs root);
//  * page-cache effect is reported through /proc/meminfo Cached and
//    MemAvailable and /proc/vmstat pgmajfault, never through VmRSS.
#include <fcntl.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <semaphore>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "pfkv/lookahead_scheduler.hpp"
#include "pfkv/storage_backend.hpp"
#include "pfkv/store_layout.hpp"
#include "pfkv/types.hpp"
#include "pfkv/xxhash64.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kExitOk = 0;
constexpr int kExitUsage = 2;
constexpr int kExitDirectUnsupported = 3;
constexpr int kExitIoError = 4;

constexpr std::size_t kDefaultQueueDepth = 16;
// Backend I/O threads.  argues 16 std::jthread workers keep a 6 GB/s
// device fed at 256 KiB; the sweep in run_exp1_sweep.sh is what tests that claim.
constexpr std::size_t kDefaultIoThreads = 16;
constexpr std::size_t kMaxIoThreads = 256;
constexpr std::size_t kDefaultRounds = 3;
constexpr std::size_t kDefaultWarmPasses = 1;
constexpr std::size_t kMaxQueueDepth = 4096;
constexpr std::size_t kMaxRounds = 10000;
constexpr std::size_t kMaxWarmPasses = 10000;
constexpr std::uint64_t kShuffleSeed = 0x54414b5456312020ull;
constexpr std::uint64_t kP999MinimumSamples = 100000;

enum class Mode { Direct, Buffered, Both };
enum class CacheState { Bypass, Warm, Cold };

struct Options {
  std::filesystem::path dir;
  std::filesystem::path out{"results/exp1.csv"};
  std::size_t blocks = 0;
  std::size_t qd = kDefaultQueueDepth;
  std::size_t threads = kDefaultIoThreads;
  std::size_t rounds = kDefaultRounds;
  std::size_t warm = kDefaultWarmPasses;
  Mode mode = Mode::Both;
  bool have_dir = false;
  bool have_blocks = false;
  bool warm_explicit = false;
  bool cold = false;
};

[[noreturn]] void fail(int code, const std::string& message) {
  std::fprintf(stderr, "pfkv_bench_storage: %s\n", message.c_str());
  std::fflush(nullptr);
  std::_Exit(code);
}

std::string errno_text(int error_number) {
  return std::generic_category().message(error_number);
}

void print_usage(std::FILE* out) {
  std::fprintf(out,
               "pfkv_bench_storage — experiment 1: storage-path microbenchmark\n"
               "\n"
               "usage: pfkv_bench_storage --dir <store> --blocks <n> [options]\n"
               "\n"
               "  --dir <store>   store directory produced by pfkv_ingest\n"
               "  --blocks <n>    blocks read per pass: the first n manifest ids, shuffled once\n"
               "  --qd <n>        queue depth: reads admitted per batch (default %zu)\n"
               "  --threads <n>   backend I/O threads (default %zu)\n"
               "  --rounds <n>    measured passes over the block set (default %zu)\n"
               "  --warm <n>      warm-up passes before the measured ones (default %zu)\n"
               "  --mode <m>      direct | buffered | both (default both)\n"
               "  --cold          drop the page cache before every measured round; needs root\n"
               "                  and implies --warm 0 (buffered runs are otherwise cache-warm)\n"
               "  --out <path>    CSV output (default results/exp1.csv)\n"
               "  --help          this text\n"
               "\n"
               "exit codes: 0 ok, 2 usage, 3 O_DIRECT unsupported, 4 I/O or measurement error\n",
               kDefaultQueueDepth, kDefaultIoThreads, kDefaultRounds, kDefaultWarmPasses);
}

std::uint64_t parse_u64(std::string_view text, std::string_view flag) {
  std::uint64_t value = 0;
  if (!text.empty()) {
    const char* const first = text.data();
    const char* const last = first + text.size();
    const std::from_chars_result parsed = std::from_chars(first, last, value);
    if (parsed.ec == std::errc{} && parsed.ptr == last) {
      return value;
    }
  }
  fail(kExitUsage, "invalid value for " + std::string(flag) + ": '" + std::string(text) + "'");
}

std::size_t parse_size(std::string_view text, std::string_view flag) {
  const std::uint64_t value = parse_u64(text, flag);
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    fail(kExitUsage, "value for " + std::string(flag) + " does not fit in size_t");
  }
  return static_cast<std::size_t>(value);
}

Mode parse_mode(std::string_view text) {
  if (text == "direct") {
    return Mode::Direct;
  }
  if (text == "buffered") {
    return Mode::Buffered;
  }
  if (text == "both") {
    return Mode::Both;
  }
  fail(kExitUsage, "--mode must be one of direct, buffered, both");
}

const char* mode_text(Mode mode) {
  switch (mode) {
    case Mode::Direct:
      return "direct";
    case Mode::Buffered:
      return "buffered";
    case Mode::Both:
      return "both";
  }
  return "unknown";
}

const char* backend_mode_text(pfkv::BackendKind kind) {
  return kind == pfkv::BackendKind::ODirect ? "direct" : "buffered";
}

const char* cache_state_text(CacheState state) {
  switch (state) {
    case CacheState::Bypass:
      return "bypass";
    case CacheState::Warm:
      return "warm";
    case CacheState::Cold:
      return "cold";
  }
  return "unknown";
}

Options parse_options(int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    const auto value = [&](std::string_view flag) -> std::string_view {
      if (index + 1 >= argc) {
        fail(kExitUsage, "missing value for " + std::string(flag));
      }
      ++index;
      return std::string_view(argv[index]);
    };
    if (argument == "--dir") {
      options.dir = std::string(value(argument));
      options.have_dir = true;
    } else if (argument == "--blocks") {
      options.blocks = parse_size(value(argument), argument);
      options.have_blocks = true;
    } else if (argument == "--threads") {
      options.threads = parse_size(value(argument), argument);
      if (options.threads == 0 || options.threads > kMaxIoThreads) {
        fail(kExitUsage, "--threads must be between 1 and " + std::to_string(kMaxIoThreads));
      }
    } else if (argument == "--qd") {
      options.qd = parse_size(value(argument), argument);
    } else if (argument == "--rounds") {
      options.rounds = parse_size(value(argument), argument);
    } else if (argument == "--warm") {
      options.warm = parse_size(value(argument), argument);
      options.warm_explicit = true;
    } else if (argument == "--mode") {
      options.mode = parse_mode(value(argument));
    } else if (argument == "--out") {
      options.out = std::string(value(argument));
    } else if (argument == "--cold") {
      options.cold = true;
    } else if (argument == "--help" || argument == "-h") {
      help = true;
    } else {
      fail(kExitUsage, "unknown option: " + std::string(argument));
    }
  }

  if (help) {
    print_usage(stdout);
    std::exit(kExitOk);
  }
  if (!options.have_dir || options.dir.empty()) {
    fail(kExitUsage, "--dir is required");
  }
  if (!options.have_blocks || options.blocks == 0) {
    fail(kExitUsage, "--blocks must be at least 1");
  }
  if (options.qd == 0 || options.qd > kMaxQueueDepth) {
    fail(kExitUsage, "--qd must be between 1 and " + std::to_string(kMaxQueueDepth));
  }
  if (options.rounds == 0 || options.rounds > kMaxRounds) {
    fail(kExitUsage, "--rounds must be between 1 and " + std::to_string(kMaxRounds));
  }
  if (options.warm > kMaxWarmPasses) {
    fail(kExitUsage, "--warm must not exceed " + std::to_string(kMaxWarmPasses));
  }
  if (options.cold) {
    if (::geteuid() != 0) {
      fail(kExitUsage, "--cold drops /proc/sys/vm/drop_caches, which needs root; refusing to "
                       "label a warm run as cold (run without --cold for cache-warm numbers)");
    }
    if (options.warm_explicit && options.warm != 0) {
      fail(kExitUsage, "--cold requires --warm 0: a warm-up pass would refill the page cache "
                       "before the measured rounds");
    }
    options.warm = 0;
  }
  return options;
}

std::string utc_timestamp() {
  const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm broken_down{};
  if (::gmtime_r(&now, &broken_down) == nullptr) {
    return "unknown";
  }
  char buffer[32];
  const std::size_t written =
      std::strftime(buffer, sizeof buffer, "%Y-%m-%dT%H:%M:%SZ", &broken_down);
  return written == 0 ? std::string("unknown") : std::string(buffer, written);
}

std::string kernel_string() {
  struct utsname info {};
  if (::uname(&info) != 0) {
    return "unknown";
  }
  return std::string(info.sysname) + " " + info.release + " " + info.version + " " +
         info.machine;
}

// : a WSL2 figure describes a virtualised block device and must be
// labelled as such, never published as a device number.
bool running_under_wsl() {
  const std::string kernel = kernel_string();
  return kernel.find("WSL") != std::string::npos ||
         kernel.find("icrosoft") != std::string::npos;
}

#if defined(__VERSION__)
constexpr const char* kCompilerVersion = __VERSION__;
#else
constexpr const char* kCompilerVersion = "unknown";
#endif
#if defined(__OPTIMIZE__)
constexpr const char* kOptimization = "optimized";
#else
constexpr const char* kOptimization = "unoptimized";
#endif
#ifdef NDEBUG
constexpr const char* kAssertions = "off";
#else
constexpr const char* kAssertions = "on";
#endif

std::string hex_hash(std::uint64_t value) {
  char buffer[19];
  const int written = std::snprintf(buffer, sizeof buffer, "0x%016" PRIx64, value);
  return written == 18 ? std::string(buffer, 18) : std::string("0x0");
}

std::uint64_t now_ns() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
 .count());
}

double ns_to_us(std::uint64_t nanoseconds) {
  return static_cast<double>(nanoseconds) / 1000.0;
}

// ---------------------------------------------------------------------------
// /proc counters. These are system-wide snapshots; the benchmark reports them
// as evidence about page-cache state, not as a per-process memory metric.
// ---------------------------------------------------------------------------
struct SystemCounters {
  std::uint64_t cached_kb = 0;
  std::uint64_t available_kb = 0;
  std::uint64_t pgmajfault = 0;
};

struct SystemDelta {
  std::int64_t cached_kb = 0;
  std::int64_t available_kb = 0;
  std::int64_t pgmajfault = 0;
};

std::string read_proc_file(const char* path, const char* what) {
  const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    fail(kExitIoError, std::string("open(") + path + ") failed: " + errno_text(errno));
  }
  std::string text;
  char buffer[4096];
  for (;;) {
    const ssize_t count = ::read(fd, buffer, sizeof buffer);
    if (count < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int read_errno = errno;
      ::close(fd);
      fail(kExitIoError, std::string("read(") + path + ", " + what +
                             ") failed: " + errno_text(read_errno));
    }
    if (count == 0) {
      break;
    }
    text.append(buffer, static_cast<std::size_t>(count));
  }
  ::close(fd);
  return text;
}

bool find_proc_field(std::string_view text, std::string_view field, std::uint64_t& output) {
  std::size_t position = 0;
  while (position < text.size()) {
    std::size_t end_of_line = text.find('\n', position);
    if (end_of_line == std::string_view::npos) {
      end_of_line = text.size();
    }
    const std::string_view line = text.substr(position, end_of_line - position);
    position = end_of_line + 1u;

    const std::size_t key_end = line.find_first_of(" \t:");
    const std::string_view key = line.substr(0, key_end);
    if (key != field) {
      continue;
    }
    const std::size_t value_begin = line.find_first_not_of(" \t:", key_end);
    if (value_begin == std::string_view::npos) {
      return false;
    }
    const std::size_t value_end = line.find_first_of(" \t", value_begin);
    const std::string_view number =
        line.substr(value_begin, value_end == std::string_view::npos
                                     ? std::string_view::npos
                                     : value_end - value_begin);
    std::uint64_t parsed_value = 0;
    const std::from_chars_result parsed =
        std::from_chars(number.data(), number.data() + number.size(), parsed_value);
    if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size()) {
      return false;
    }
    output = parsed_value;
    return true;
  }
  return false;
}

SystemCounters read_system_counters() {
  const std::string meminfo = read_proc_file("/proc/meminfo", "meminfo");
  const std::string vmstat = read_proc_file("/proc/vmstat", "vmstat");
  SystemCounters counters;
  if (!find_proc_field(meminfo, "Cached", counters.cached_kb)) {
    fail(kExitIoError, "no Cached field in /proc/meminfo");
  }
  if (!find_proc_field(meminfo, "MemAvailable", counters.available_kb)) {
    fail(kExitIoError, "no MemAvailable field in /proc/meminfo");
  }
  if (!find_proc_field(vmstat, "pgmajfault", counters.pgmajfault)) {
    fail(kExitIoError, "no pgmajfault field in /proc/vmstat");
  }
  return counters;
}

std::int64_t counter_delta(std::uint64_t after, std::uint64_t before) noexcept {
  return static_cast<std::int64_t>(after) - static_cast<std::int64_t>(before);
}

SystemDelta delta_between(const SystemCounters& after, const SystemCounters& before) {
  SystemDelta delta;
  delta.cached_kb = counter_delta(after.cached_kb, before.cached_kb);
  delta.available_kb = counter_delta(after.available_kb, before.available_kb);
  delta.pgmajfault = counter_delta(after.pgmajfault, before.pgmajfault);
  return delta;
}

// ---------------------------------------------------------------------------
// Store view / read order.
// ---------------------------------------------------------------------------
struct StoreView {
  pfkv::StorePaths paths;
  pfkv::Manifest manifest;
  std::size_t block_size = 0;
};

StoreView load_store(const Options& options) {
  std::error_code error;
  if (!std::filesystem::is_directory(options.dir, error) || error) {
    fail(kExitUsage, "store directory not found: " + options.dir.string() +
                         " (run pfkv_ingest first)");
  }
  const pfkv::StorePaths paths = pfkv::store_paths(options.dir);
  if (!std::filesystem::is_regular_file(paths.data, error) || error) {
    fail(kExitUsage, "store data file not found: " + paths.data.string());
  }
  if (!std::filesystem::is_regular_file(paths.manifest, error) || error) {
    fail(kExitUsage, "store manifest not found: " + paths.manifest.string());
  }

  pfkv::Result<pfkv::Manifest> loaded = pfkv::Manifest::load(paths.manifest);
  if (!loaded.ok()) {
    fail(kExitIoError, "manifest load failed: " + loaded.error().to_string());
  }
  StoreView view;
  view.paths = paths;
  view.manifest = std::move(loaded.value());
  if (view.manifest.entries.empty()) {
    fail(kExitUsage, "store manifest has no entries: " + paths.manifest.string());
  }
  if (options.blocks > view.manifest.size()) {
    fail(kExitUsage, "--blocks " + std::to_string(options.blocks) + " exceeds the " +
                         std::to_string(view.manifest.size()) + " blocks in the manifest");
  }
  if (view.manifest.block_size_bytes == 0 ||
      view.manifest.block_size_bytes % pfkv::kPageSizeBytes != 0) {
    fail(kExitIoError, "manifest block size is not a non-zero page multiple");
  }
  if (view.manifest.block_size_bytes >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    fail(kExitIoError, "manifest block size does not fit in size_t");
  }
  view.block_size = static_cast<std::size_t>(view.manifest.block_size_bytes);
  if (options.qd > std::numeric_limits<std::size_t>::max() / view.block_size) {
    fail(kExitUsage, "qd * block_size overflows size_t");
  }

  const std::uintmax_t file_size = std::filesystem::file_size(paths.data, error);
  if (error) {
    fail(kExitIoError, "cannot stat " + paths.data.string() + ": " + error.message());
  }
  std::uint64_t addressable = 0;
  for (const pfkv::ManifestEntry& entry : view.manifest.entries) {
    if (entry.offset_bytes >
        std::numeric_limits<std::uint64_t>::max() - view.manifest.block_size_bytes) {
      fail(kExitIoError, "manifest offset for block " + std::to_string(entry.id) +
                             " overflows the address space");
    }
    addressable = std::max(addressable, entry.offset_bytes + view.manifest.block_size_bytes);
  }
  if (static_cast<std::uint64_t>(file_size) < addressable) {
    fail(kExitIoError, "data file is truncated: " + std::to_string(file_size) + " bytes, the "
                       "manifest addresses " + std::to_string(addressable) + " bytes");
  }
  return view;
}

std::vector<pfkv::BlockId> build_read_order(const pfkv::Manifest& manifest,
                                              std::size_t count) {
  std::vector<pfkv::BlockId> order;
  order.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    order.push_back(manifest.entries[index].id);
  }
  std::mt19937_64 generator(kShuffleSeed);
  std::shuffle(order.begin(), order.end(), generator);
  return order;
}

// ---------------------------------------------------------------------------
// CSV output. One wide row per (mode, round); round=all aggregates a mode.
// ---------------------------------------------------------------------------
class CsvWriter {
 public:
  CsvWriter() = default;
  ~CsvWriter() { close_quietly(); }

  CsvWriter(const CsvWriter&) = delete;
  CsvWriter& operator=(const CsvWriter&) = delete;

  void open_or_die(const std::filesystem::path& path) {
    const std::filesystem::path parent = path.parent_path();
    if (!parent.empty()) {
      std::error_code error;
      std::filesystem::create_directories(parent, error);
      if (error) {
        fail(kExitIoError, "cannot create CSV directory " + parent.string() + ": " +
                               error.message());
      }
    }
    file_ = std::fopen(path.string().c_str(), "w");
    if (file_ == nullptr) {
      fail(kExitIoError, "cannot open CSV " + path.string() + ": " + errno_text(errno));
    }
  }

  void write_line(std::string_view line) {
    if (std::fwrite(line.data(), 1, line.size(), file_) != line.size()) {
      fail(kExitIoError, "CSV write failed");
    }
    if (std::fputc('\n', file_) == EOF) {
      fail(kExitIoError, "CSV write failed");
    }
  }

  void close_or_die() {
    if (file_ == nullptr) {
      return;
    }
    std::FILE* closing = file_;
    file_ = nullptr;
    if (std::fclose(closing) != 0) {
      fail(kExitIoError, "CSV close failed");
    }
  }

 private:
  void close_quietly() noexcept {
    if (file_ != nullptr) {
      std::fclose(file_);
      file_ = nullptr;
    }
  }

  std::FILE* file_ = nullptr;
};

struct RoundRecord {
  pfkv::timing::LatencySummary latency{};
  std::uint64_t errors = 0;
  std::uint64_t timestamp_races = 0;
  std::uint64_t bytes_read = 0;
  double seconds = 0.0;
  SystemDelta counters{};
  std::uint64_t backend_errors = 0;
  std::uint64_t backend_short_reads = 0;
  std::uint64_t latency_hash = 0; // XXH64 of the uint64 ns samples, collection order
};

struct RunLabels {
  const char* mode = "direct";
  const char* cache = "bypass";
  std::size_t warm_passes = 0;
  std::uint64_t warm_errors = 0;
};

double mib_per_second(const RoundRecord& record) {
  if (record.seconds <= 0.0) {
    return 0.0;
  }
  return (static_cast<double>(record.bytes_read) / (1024.0 * 1024.0)) / record.seconds;
}

double iops(const RoundRecord& record) {
  if (record.seconds <= 0.0) {
    return 0.0;
  }
  return static_cast<double>(record.latency.count) / record.seconds;
}

void write_csv_row(CsvWriter& csv, const RunLabels& labels, const RoundRecord& record,
                   const char* round_label, std::size_t blocks, std::size_t qd) {
  const std::string timestamp = utc_timestamp();
  char row[1024];
  const std::string hash = hex_hash(record.latency_hash);
  const int length = std::snprintf(
      row, sizeof row,
      "%s,%s,%s,%s,%zu,%zu,%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
      ",%.6f,%.3f,%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%" PRId64 ",%" PRId64 ",%" PRId64
      ",%" PRIu64 ",%" PRIu64 ",%s",
      timestamp.c_str(), labels.mode, labels.cache, round_label, blocks, qd,
      labels.warm_passes, labels.warm_errors, record.latency.count, record.errors,
      record.timestamp_races, record.bytes_read, record.seconds, mib_per_second(record), iops(record),
      ns_to_us(record.latency.min_ns), ns_to_us(record.latency.p50_ns),
      ns_to_us(record.latency.p90_ns), ns_to_us(record.latency.p99_ns),
      ns_to_us(record.latency.p999_ns), ns_to_us(record.latency.max_ns),
      record.latency.mean_ns / 1000.0, record.counters.cached_kb,
      record.counters.available_kb, record.counters.pgmajfault, record.backend_errors,
      record.backend_short_reads, hash.c_str());
  if (length < 0 || static_cast<std::size_t>(length) >= sizeof row) {
    fail(kExitIoError, "CSV row does not fit the output buffer");
  }
  csv.write_line(std::string_view(row, static_cast<std::size_t>(length)));
}

void write_csv_preamble(CsvWriter& csv, const Options& options, const StoreView& store) {
  csv.write_line("# PagedFlashKV experiment 1: storage-path microbenchmark");
  csv.write_line("# One wide row per (mode, round); the row with round=all aggregates all measured rounds of that mode.");
  csv.write_line("# latency_us is per block: (completion_ts - accepted_submit_ts). submit_ts is taken just before");
  csv.write_line("# submit_read(), accepted_submit_ts just after it returns; if a completion beats the post-call read,");
  csv.write_line("# the sample is anchored at submit_ts (an upper bound) and counted in timestamp_races. Reads are");
  csv.write_line("# submitted in batches of qd and each batch is drained completely before the next one, so queueing");
  csv.write_line("# behind at most qd-1 earlier reads is part of the sample. Failed reads are counted, never retried.");
  csv.write_line("# Percentiles come from pfkv::timing::summarize_latencies(); P99.9 needs >= 100000 samples to be");
  csv.write_line("# meaningful, and the samples column makes it obvious when a run cannot support it.");
  csv.write_line("# cache_state: bypass = O_DIRECT, warm = buffered without controlled page-cache state, cold = buffered");
  csv.write_line("# after dropping /proc/sys/vm/drop_caches before every round. Modes run in the order direct then");
  csv.write_line("# buffered, so buffered is never warmed by an earlier buffered pass unless --mode buffered is used.");
  csv.write_line("# cached_delta_kb / memavailable_delta_kb / pgmajfault_delta are /proc/meminfo and /proc/vmstat");
  csv.write_line("# system-wide counters sampled around each round (round=all covers the whole mode, warm-up included).");
  csv.write_line("# They are NOT VmRSS and other processes perturb them; they are evidence, not a controlled variable.");
  csv.write_line("# bytes_read/throughput count successfully delivered bytes only; errors and timestamp races are separate columns.");
  csv.write_line("# min_us is a LatencySummary field; latency_xxh64 is XXH64(seed=shuffle_seed) over the uint64 nanosecond");
  csv.write_line("# sample vector in collection order, so a raw-sample identity travels with the aggregate row.");
  csv.write_line(running_under_wsl()
                     ? "# environment=WSL2-NON-DEVICE"
                     : "# environment=native-linux (confirm bare metal before publishing per )");
  char context[1024];
  const int length = std::snprintf(
      context, sizeof context,
      "# store=%s block_size=%zu blocks=%zu qd=%zu rounds=%zu warm=%zu shuffle_seed=0x%016" PRIx64
      " mode=%s kernel=%s generated_utc=%s",
      store.paths.dir.string().c_str(), store.block_size, options.blocks, options.qd,
      options.rounds, options.warm, kShuffleSeed, mode_text(options.mode),
      kernel_string().c_str(), utc_timestamp().c_str());
  if (length < 0 || static_cast<std::size_t>(length) >= sizeof context) {
    fail(kExitIoError, "CSV preamble line does not fit the output buffer");
  }
  csv.write_line(std::string_view(context, static_cast<std::size_t>(length)));
  csv.write_line(
      "timestamp_utc,mode,cache_state,round,blocks,qd,warm_passes,warm_errors,samples,errors,"
      "timestamp_races,bytes_read,elapsed_s,throughput_mib_s,iops,min_us,p50_us,p90_us,p99_us,p999_us,"
      "max_us,mean_us,cached_delta_kb,memavailable_delta_kb,pgmajfault_delta,"
      "backend_read_errors,backend_short_reads,latency_xxh64");
}

// ---------------------------------------------------------------------------
// Asynchronous reads with per-block submission timestamps.
//
// The completion callback runs on a backend I/O thread: it must not block, so it
// only stamps the completion and releases a counting semaphore. The submitting
// thread records the acceptance timestamp after submit_read() returns and pairs
// it with the completion timestamp once the batch has drained; no mutex is held
// across the wait.
// ---------------------------------------------------------------------------
struct RequestSlot {
  std::uint64_t submit_ns = 0; // immediately before submit_read()
  std::uint64_t accepted_ns = 0; // immediately after submit_read() returns success
  std::uint64_t completion_ns = 0;
  std::uint32_t error_value = 0;
  std::size_t bytes_read = 0;
  bool accepted = false;
  std::counting_semaphore<>* completion_semaphore = nullptr;
};

void on_read_complete(void* context, const pfkv::Error& error, std::size_t bytes) noexcept {
  RequestSlot* slot = static_cast<RequestSlot*>(context);
  slot->completion_ns = now_ns();
  slot->error_value = error ? static_cast<std::uint32_t>(error.code.value()) : 0u;
  slot->bytes_read = bytes;
  slot->completion_semaphore->release();
}

struct PassResult {
  std::uint64_t errors = 0;
  std::uint64_t timestamp_races = 0;
  std::uint64_t bytes_read = 0;
  std::uint32_t first_error = 0;
  std::vector<std::uint64_t> latencies;
};

void count_error(PassResult& result, std::uint32_t value) {
  ++result.errors;
  if (result.first_error == 0) {
    result.first_error = value;
  }
}

PassResult run_pass(pfkv::IStorageBackend& backend, const std::vector<pfkv::BlockId>& order,
                    std::size_t qd, std::size_t block_size, pfkv::AlignedBuffer& buffers,
                    std::vector<RequestSlot>& slots, bool record_latencies) {
  PassResult result;
  if (record_latencies) {
    result.latencies.reserve(order.size());
  }
  std::counting_semaphore<> finished{0};
  for (RequestSlot& slot : slots) {
    slot.completion_semaphore = &finished;
  }

  for (std::size_t base = 0; base < order.size(); base += qd) {
    const std::size_t count = std::min(qd, order.size() - base);
    std::size_t pending = 0;
    for (std::size_t index = 0; index < count; ++index) {
      RequestSlot& slot = slots[index];
      slot.accepted = false;
      slot.submit_ns = now_ns();
      std::byte* destination = buffers.bytes() + index * block_size;
      const pfkv::Error submitted =
          backend.submit_read(order[base + index], destination, block_size, &slot,
                              &on_read_complete);
      if (submitted) {
        count_error(result, static_cast<std::uint32_t>(submitted.code.value()));
        continue;
      }
      slot.accepted_ns = now_ns();
      slot.accepted = true;
      ++pending;
    }
    for (std::size_t index = 0; index < pending; ++index) {
      finished.acquire();
    }
    for (std::size_t index = 0; index < count; ++index) {
      RequestSlot& slot = slots[index];
      if (!slot.accepted) {
        continue;
      }
      if (slot.error_value != 0) {
        count_error(result, slot.error_value);
        continue;
      }
      if (slot.bytes_read != block_size) {
        count_error(result, static_cast<std::uint32_t>(pfkv::Errc::short_read));
        continue;
      }
      result.bytes_read += static_cast<std::uint64_t>(slot.bytes_read);
      if (record_latencies) {
        if (slot.completion_ns >= slot.accepted_ns) {
          result.latencies.push_back(slot.completion_ns - slot.accepted_ns);
        } else {
 // The completion beat the post-call timestamp read (possible after a
 // scheduler preemption on a page-cache-warm run). Anchor at the
 // pre-call stamp: that is an upper bound on the true latency and keeps
 // the sample instead of collapsing it to zero or discarding it.
          ++result.timestamp_races;
          result.latencies.push_back(slot.completion_ns > slot.submit_ns
                                         ? slot.completion_ns - slot.submit_ns
                                         : 0);
        }
      }
    }
  }
  return result;
}

std::string error_text(std::uint32_t value) {
  if (value == 0) {
    return "ok";
  }
  if (value <= static_cast<std::uint32_t>(pfkv::Errc::replay_format_error)) {
    return pfkv::make_error_code(static_cast<pfkv::Errc>(value)).message();
  }
  return "unrecognized error code " + std::to_string(value);
}

// ---------------------------------------------------------------------------
// Cold-cache control. Only meaningful for the buffered backend; O_DIRECT reads
// never populate the page cache in the first place.
// ---------------------------------------------------------------------------
void drop_page_cache_or_die(std::size_t round_index) {
  ::sync();
  const int fd = ::open("/proc/sys/vm/drop_caches", O_WRONLY | O_CLOEXEC);
  if (fd < 0) {
    fail(kExitIoError, "open(/proc/sys/vm/drop_caches) failed: " + errno_text(errno) +
                           " (--cold needs root and a writable /proc/sys)");
  }
  const char command = '3';
  int write_errno = 0;
  ssize_t written = 0;
  for (;;) {
    written = ::write(fd, &command, 1);
    if (written < 0 && errno == EINTR) {
      continue;
    }
    if (written < 0) {
      write_errno = errno;
    }
    break;
  }
  ::close(fd);
  if (written != 1) {
    fail(kExitIoError, "--cold: drop_caches write failed" +
                           (write_errno != 0 ? ": " + errno_text(write_errno) : std::string()) +
                           " (container without CAP_SYS_ADMIN?)");
  }
  std::fprintf(stderr, "cold: dropped the page cache before round %zu\n", round_index);
}

void print_direct_io_diagnostic(const std::filesystem::path& dir) {
  const pfkv::DirectIoProbe probe =
      pfkv::probe_direct_io(std::vector<std::filesystem::path>{dir});
  std::fprintf(stderr, "pfkv_bench_storage: O_DIRECT diagnostic for %s\n",
               dir.string().c_str());
  std::fprintf(stderr, "  candidates probed: %s\n", dir.string().c_str());
  std::fprintf(stderr, "  supported: %s, mem_align: %zu, offset_align: %zu, errnum: %d\n",
               probe.supported ? "yes" : "no", probe.mem_align, probe.offset_align,
               probe.errnum);
  if (probe.errnum != 0) {
    std::fprintf(stderr, "  errno %d: %s\n", probe.errnum, errno_text(probe.errnum).c_str());
  }
  if (!probe.detail.empty()) {
    std::fprintf(stderr, "  detail: %s\n", probe.detail.c_str());
  }
  if (!probe.matrix.empty()) {
    std::fprintf(stderr, "  per-candidate matrix:\n%s", probe.matrix.c_str());
    if (probe.matrix.back() != '\n') {
      std::fputc('\n', stderr);
    }
  }
}

// ---------------------------------------------------------------------------
// Reporting.
// ---------------------------------------------------------------------------
void print_table_header() {
  std::printf("%-8s %-7s %5s %8s %4s %9s %8s %10s %9s %9s %9s %9s %9s %9s\n", "mode",
              "cache", "round", "blocks", "qd", "samples", "errors", "MiB/s", "IOPS",
              "P50us", "P90us", "P99us", "P99.9us", "maxus");
}

void print_table_row(const RunLabels& labels, const char* round_label, std::size_t blocks,
                     std::size_t qd, const RoundRecord& record) {
  std::printf("%-8s %-7s %5s %8zu %4zu %9" PRIu64 " %8" PRIu64 " %10.2f %9.1f %9.2f %9.2f "
              "%9.2f %9.2f %9.2f\n",
              labels.mode, labels.cache, round_label, blocks, qd, record.latency.count,
              record.errors, mib_per_second(record), iops(record),
              ns_to_us(record.latency.p50_ns), ns_to_us(record.latency.p90_ns),
              ns_to_us(record.latency.p99_ns), ns_to_us(record.latency.p999_ns),
              ns_to_us(record.latency.max_ns));
}

void print_summary_line(const RunLabels& labels, std::size_t qd, std::size_t blocks,
                        std::size_t rounds, const RoundRecord& aggregate) {
  std::printf("SUMMARY mode=%s qd=%zu blocks=%zu rounds=%zu samples=%" PRIu64
              " mibps=%.1f iops=%.0f p50_us=%.1f p99_us=%.1f p999_us=%.1f err=%" PRIu64 "\n",
              labels.mode, qd, blocks, rounds, aggregate.latency.count,
              mib_per_second(aggregate), iops(aggregate),
              ns_to_us(aggregate.latency.p50_ns), ns_to_us(aggregate.latency.p99_ns),
              ns_to_us(aggregate.latency.p999_ns), aggregate.errors);
}

void print_system_line(const RunLabels& labels, const SystemCounters& before,
                       const SystemCounters& after, const SystemDelta& delta) {
  std::printf("%-8s cache: before Cached=%" PRIu64 " kB MemAvailable=%" PRIu64
              " kB; after Cached=%" PRIu64 " kB MemAvailable=%" PRIu64
              " kB; delta Cached=%+" PRId64 " kB MemAvailable=%+" PRId64
              " kB pgmajfault=%+" PRId64 "\n",
              labels.mode, before.cached_kb, before.available_kb, after.cached_kb,
              after.available_kb, delta.cached_kb, delta.available_kb, delta.pgmajfault);
}

void print_record_line(const RunLabels& labels, const RoundRecord& aggregate) {
  const std::string hash = hex_hash(aggregate.latency_hash);
  std::printf("RECORD mode=%s cache=%s samples=%" PRIu64 " timestamp_races=%" PRIu64
              " min_us=%.1f latency_xxh64=%s warm_passes=%zu warm_errors=%" PRIu64
              " cached_delta_kb=%+" PRId64 " memavailable_delta_kb=%+" PRId64
              " pgmajfault_delta=%+" PRId64 " backend_read_errors=%" PRIu64
              " backend_short_reads=%" PRIu64 " p999_sufficient=%s\n",
              labels.mode, labels.cache, aggregate.latency.count,
              aggregate.timestamp_races, ns_to_us(aggregate.latency.min_ns), hash.c_str(),
              labels.warm_passes, labels.warm_errors, aggregate.counters.cached_kb,
              aggregate.counters.available_kb, aggregate.counters.pgmajfault,
              aggregate.backend_errors, aggregate.backend_short_reads,
              aggregate.latency.count >= kP999MinimumSamples ? "yes" : "no");
}

void print_run_header(const Options& options, const StoreView& store) {
  std::printf("PagedFlashKV experiment 1: storage-path microbenchmark (open-loop, fixed shuffled order)\n");
  std::printf("generated : %s\n", utc_timestamp().c_str());
  std::printf("kernel    : %s\n", kernel_string().c_str());
  std::printf("environment: %s\n",
              running_under_wsl()
                  ? "WSL2-NON-DEVICE"
                  : "native-linux (confirm bare metal before publishing per )");
  std::printf("build     : %s, %s, assertions=%s\n", kCompilerVersion, kOptimization,
              kAssertions);
  std::printf("store     : %s (manifest %zu blocks x %zu B)\n", store.paths.dir.string().c_str(),
              store.manifest.size(), store.block_size);
  std::printf("workload  : %zu blocks/pass, qd=%zu, rounds=%zu, warm=%zu, mode=%s, cold=%s\n",
              options.blocks, options.qd, options.rounds, options.warm,
              mode_text(options.mode), options.cold ? "yes" : "no");
  std::printf("order     : one precomputed shuffle (seed 0x%016" PRIx64
              ") shared by every mode\n",
              kShuffleSeed);
  std::printf("latency   : per block, completion_ns - accepted submit_ns (races recovered from the"
              " pre-call stamp); errors counted, never retried\n");
  std::printf("cache     : direct = page-cache bypass; buffered = cache-%s\n",
              options.cold ? "cold" : "warm");
  std::printf("csv       : %s\n\n", options.out.string().c_str());
}

// ---------------------------------------------------------------------------
// One mode: open the chosen backend, run warm-up and measured passes, and emit
// table + CSV + SUMMARY evidence.
// ---------------------------------------------------------------------------
void run_mode(const Options& options, const StoreView& store,
              const std::vector<pfkv::BlockId>& order, CacheState cache, CsvWriter& csv) {
  const pfkv::BackendKind kind = cache == CacheState::Bypass
                                       ? pfkv::BackendKind::ODirect
                                       : pfkv::BackendKind::Buffered;
  RunLabels labels;
  labels.mode = backend_mode_text(kind);
  labels.cache = cache_state_text(cache);
  labels.warm_passes = options.warm;

  pfkv::BackendConfig config;
  config.kind = kind;
  config.data_path = store.paths.data;
  config.manifest_path = store.paths.manifest;
  config.io_threads = options.threads;

  pfkv::Result<std::unique_ptr<pfkv::IStorageBackend>> created = pfkv::make_backend(config);
  if (!created.ok()) {
    fail(kExitIoError, "make_backend: " + created.error().to_string());
  }
  std::unique_ptr<pfkv::IStorageBackend> backend = std::move(created.value());
  const pfkv::Error open_error = backend->open();
  if (open_error) {
    std::fprintf(stderr, "pfkv_bench_storage: mode %s backend open failed: %s\n", labels.mode,
                 open_error.to_string().c_str());
    if (open_error.code.value() == static_cast<int>(pfkv::Errc::unsupported_direct_io)) {
      print_direct_io_diagnostic(options.dir);
      fail(kExitDirectUnsupported, "O_DIRECT is not usable in " + options.dir.string());
    }
    fail(kExitIoError, "backend open failed");
  }
  std::fprintf(stderr, "mode %s (%s): %s\n", labels.mode, labels.cache,
               backend->describe().c_str());
  if (options.cold && kind == pfkv::BackendKind::ODirect) {
    std::fprintf(stderr, "mode direct: --cold is a no-op for O_DIRECT reads\n");
  }

  const std::size_t block_size = store.block_size;
  pfkv::Result<pfkv::AlignedBuffer> allocated =
      pfkv::AlignedBuffer::allocate(options.qd * block_size);
  if (!allocated.ok()) {
    fail(kExitIoError, "aligned read buffers: " + allocated.error().to_string());
  }
  pfkv::AlignedBuffer buffers = std::move(allocated.value());
  std::vector<RequestSlot> slots(options.qd);

  const SystemCounters mode_before = read_system_counters();
  std::uint64_t warm_errors = 0;
  std::uint32_t warm_first_error = 0;
  for (std::size_t warm = 0; warm < options.warm; ++warm) {
    const PassResult pass =
        run_pass(*backend, order, options.qd, block_size, buffers, slots, false);
    warm_errors += pass.errors;
    if (warm_first_error == 0 && pass.first_error != 0) {
      warm_first_error = pass.first_error;
    }
  }
  labels.warm_errors = warm_errors;
  if (warm_errors != 0) {
    std::fprintf(stderr,
                 "mode %s: %" PRIu64 " warm-up read errors counted, first: %s\n", labels.mode,
                 warm_errors, error_text(warm_first_error).c_str());
  }

  std::vector<std::uint64_t> all_latencies;
  if (order.size() <=
      std::numeric_limits<std::size_t>::max() / std::max<std::size_t>(1, options.rounds)) {
    all_latencies.reserve(order.size() * options.rounds);
  }
  std::uint64_t total_errors = 0;
  std::uint64_t total_timestamp_races = 0;
  std::uint64_t total_bytes = 0;
  std::uint64_t total_backend_errors = 0;
  std::uint64_t total_backend_short_reads = 0;
  std::uint32_t first_error = 0;
  double total_seconds = 0.0;

  for (std::size_t round = 0; round < options.rounds; ++round) {
    if (options.cold && kind == pfkv::BackendKind::Buffered) {
 // O_DIRECT already bypasses the page cache, so dropping it for the direct
 // mode would only pollute the system counters with an unrelated eviction.
      drop_page_cache_or_die(round + 1);
    }
    const SystemCounters before = read_system_counters();
    const pfkv::IoStats backend_before = backend->stats();
    const Clock::time_point started = Clock::now();
    PassResult pass =
        run_pass(*backend, order, options.qd, block_size, buffers, slots, true);
    const double seconds =
        std::chrono::duration<double>(Clock::now() - started).count();
    const pfkv::IoStats backend_after = backend->stats();
    const SystemCounters after = read_system_counters();

    RoundRecord record;
    record.errors = pass.errors;
    record.timestamp_races = pass.timestamp_races;
    record.bytes_read = pass.bytes_read;
    record.seconds = seconds;
    record.counters = delta_between(after, before);
    record.backend_errors = backend_after.read_errors >= backend_before.read_errors
                                ? backend_after.read_errors - backend_before.read_errors
                                : 0;
    record.backend_short_reads = backend_after.short_reads >= backend_before.short_reads
                                     ? backend_after.short_reads - backend_before.short_reads
                                     : 0;
    record.latency_hash =
        pass.latencies.empty()
            ? 0
            : pfkv::xxh64(pass.latencies.data(),
                            pass.latencies.size() * sizeof(std::uint64_t), kShuffleSeed);
    all_latencies.insert(all_latencies.end(), pass.latencies.begin(), pass.latencies.end());
    record.latency = pass.latencies.empty()
                         ? pfkv::timing::LatencySummary{}
                         : pfkv::timing::summarize_latencies(std::move(pass.latencies));

    if (first_error == 0 && pass.first_error != 0) {
      first_error = pass.first_error;
    }
    total_errors += record.errors;
    total_timestamp_races += record.timestamp_races;
    total_bytes += record.bytes_read;
    total_seconds += record.seconds;
    total_backend_errors += record.backend_errors;
    total_backend_short_reads += record.backend_short_reads;

    const std::string round_label = std::to_string(round + 1);
    print_table_row(labels, round_label.c_str(), options.blocks, options.qd, record);
    write_csv_row(csv, labels, record, round_label.c_str(), options.blocks, options.qd);
  }

  const SystemCounters mode_after = read_system_counters();
  RoundRecord aggregate;
  aggregate.errors = total_errors;
  aggregate.timestamp_races = total_timestamp_races;
  aggregate.bytes_read = total_bytes;
  aggregate.seconds = total_seconds;
  aggregate.counters = delta_between(mode_after, mode_before);
  aggregate.backend_errors = total_backend_errors;
  aggregate.backend_short_reads = total_backend_short_reads;
  aggregate.latency_hash =
      all_latencies.empty()
          ? 0
          : pfkv::xxh64(all_latencies.data(),
                          all_latencies.size() * sizeof(std::uint64_t), kShuffleSeed);
  aggregate.latency = all_latencies.empty()
                          ? pfkv::timing::LatencySummary{}
                          : pfkv::timing::summarize_latencies(std::move(all_latencies));

  backend->close();
  print_table_row(labels, "all", options.blocks, options.qd, aggregate);
  print_summary_line(labels, options.qd, options.blocks, options.rounds, aggregate);
  print_record_line(labels, aggregate);
  print_system_line(labels, mode_before, mode_after, aggregate.counters);
  write_csv_row(csv, labels, aggregate, "all", options.blocks, options.qd);

  if (aggregate.latency.count < kP999MinimumSamples) {
    std::fprintf(stderr,
                 "pfkv_bench_storage: warning: mode=%s has only %" PRIu64
                 " latency samples; P99.9 needs >= %" PRIu64
                 " to be meaningful (this run's P99.9 degenerates towards max)\n",
                 labels.mode, aggregate.latency.count, kP999MinimumSamples);
  }
  if (total_errors != 0) {
    std::fprintf(stderr,
                 "pfkv_bench_storage: mode=%s counted %" PRIu64
                 " read errors and did not retry them (first: %s)\n",
                 labels.mode, total_errors, error_text(first_error).c_str());
  }
}

} // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    const StoreView store = load_store(options);
    const std::vector<pfkv::BlockId> order = build_read_order(store.manifest, options.blocks);

    CsvWriter csv;
    csv.open_or_die(options.out);
    write_csv_preamble(csv, options, store);
    print_run_header(options, store);
    print_table_header();

    if (options.mode != Mode::Buffered) {
      run_mode(options, store, order, CacheState::Bypass, csv);
    }
    if (options.mode != Mode::Direct) {
      run_mode(options, store, order, options.cold ? CacheState::Cold : CacheState::Warm, csv);
    }

    csv.close_or_die();
    return kExitOk;
  } catch (const std::exception& unexpected) {
    std::fprintf(stderr, "pfkv_bench_storage: unexpected failure: %s\n",
                 unexpected.what());
    return kExitIoError;
  }
}
