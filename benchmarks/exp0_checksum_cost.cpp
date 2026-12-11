// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — checksum cost microbenchmark.
//
// Payload verification is on by default in BlockPool: every 256 KiB block is hashed
// with XXH64 before it becomes resident. That cost is inside every restore number
// the project publishes, so it has to be a measured quantity rather than an
// assumption. This tool answers one question: how many GiB/s does the in-tree
// XXH64 sustain on this CPU, and what does that imply for a 4 GiB 32K-context
// restore?
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "pfkv/types.hpp"
#include "pfkv/xxhash64.hpp"

namespace {

constexpr int kExitUsage = 2;

struct Options {
  std::size_t bytes = 1ull << 30; // total payload hashed per sample
  std::size_t block_bytes = pfkv::kBlockSizeBytes;
  std::size_t repeats = 5;
  std::string out = "results/exp0_checksum.csv";
  bool help = false;
};

void print_usage(std::FILE* out) {
  std::fprintf(out,
               "usage: pfkv_bench_checksum [options]\n"
               "  --bytes <n>       payload hashed per sample (default %zu)\n"
               "  --block <n>       hash in chunks of this size (default %zu)\n"
               "  --repeat <n>      samples (default %zu)\n"
               "  --out <path>      CSV output (default results/exp0_checksum.csv)\n"
               "  --help            this text\n",
               Options{}.bytes, Options{}.block_bytes, Options{}.repeats);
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
      if (i + 1 >= argc) {
        std::fprintf(stderr, "pfkv_bench_checksum: missing value for %s\n", flag.c_str());
        std::exit(kExitUsage);
      }
      return argv[++i];
    };
    if (flag == "--bytes") {
      if (!parse_size(value(), options.bytes)) std::exit(kExitUsage);
    } else if (flag == "--block") {
      if (!parse_size(value(), options.block_bytes)) std::exit(kExitUsage);
    } else if (flag == "--repeat") {
      if (!parse_size(value(), options.repeats)) std::exit(kExitUsage);
    } else if (flag == "--out") {
      options.out = value();
    } else if (flag == "--help" || flag == "-h") {
      options.help = true;
    } else {
      std::fprintf(stderr, "pfkv_bench_checksum: unknown option %s\n", flag.c_str());
      std::exit(kExitUsage);
    }
  }
  return options;
}

std::uint64_t now_ns() noexcept {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
 .count());
}

} // namespace

int main(int argc, char** argv) {
  const Options options = parse_args(argc, argv);
  if (options.help) {
    print_usage(stdout);
    return 0;
  }
  if (options.bytes == 0 || options.block_bytes == 0 || options.repeats == 0) {
    std::fprintf(stderr, "pfkv_bench_checksum: all sizes must be non-zero\n");
    return kExitUsage;
  }

 // Payload is pseudo-random and page aligned, so the hash sees realistic data
 // rather than a compressible run of zeros.
  std::vector<std::byte> buffer(options.bytes);
  std::uint64_t state = 0x243f6a8885a308d3ull;
  for (std::size_t i = 0; i < buffer.size(); ++i) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    buffer[i] = static_cast<std::byte>((state * 2685821657736338717ull) >> 56);
  }

  const std::size_t blocks = (options.bytes + options.block_bytes - 1) / options.block_bytes;
  std::uint64_t sink = 0;
  std::vector<std::uint64_t> samples_ns;
  samples_ns.reserve(options.repeats);

 // Warm-up pass: page in the buffer and let the CPU clock settle.
  for (std::size_t block = 0; block < blocks; ++block) {
    const std::size_t offset = block * options.block_bytes;
    const std::size_t length = std::min(options.block_bytes, buffer.size() - offset);
    sink ^= pfkv::xxh64(buffer.data() + offset, length, 0);
  }

  for (std::size_t repeat = 0; repeat < options.repeats; ++repeat) {
    const std::uint64_t start = now_ns();
    for (std::size_t block = 0; block < blocks; ++block) {
      const std::size_t offset = block * options.block_bytes;
      const std::size_t length = std::min(options.block_bytes, buffer.size() - offset);
      sink ^= pfkv::xxh64(buffer.data() + offset, length, 0);
    }
    samples_ns.push_back(now_ns() - start);
  }
  std::sort(samples_ns.begin(), samples_ns.end());
  const std::uint64_t median_ns = samples_ns[samples_ns.size() / 2];

  const double gib = static_cast<double>(options.bytes) / (1024.0 * 1024.0 * 1024.0);
  const double seconds = static_cast<double>(median_ns) / 1e9;
  const double gib_per_second = seconds > 0.0 ? gib / seconds : 0.0;
 // A 32K Llama-3-8B class prefix is 4 GiB of KV.
  const double t_hash_4gib = gib_per_second > 0.0 ? 4.0 / gib_per_second : 0.0;

  std::printf("payload=%.2f GiB block=%zu B repeats=%zu\n",
              static_cast<double>(options.bytes) / (1024.0 * 1024.0 * 1024.0), options.block_bytes,
              options.repeats);
  std::printf("XXH64 single thread: %.2f GiB/s (median over %zu samples)\n", gib_per_second,
              samples_ns.size());
  std::printf("implied T_hash for a 4 GiB prefix: %.3f s\n", t_hash_4gib);
  std::printf(
      "SUMMARY exp=0 bytes=%zu block=%zu repeats=%zu gib_per_s=%.3f t_hash_4gib_s=%.3f sink=%llu\n",
      options.bytes, options.block_bytes, options.repeats, gib_per_second, t_hash_4gib,
      static_cast<unsigned long long>(sink & 0xffffull));

  std::string csv =
      "# PagedFlashKV checksum cost microbenchmark\n"
      "# gib_per_s is the single-thread in-tree XXH64 throughput on this CPU.\n"
      "# t_hash_4gib_s extrapolates to a 4 GiB (32K context, Llama-3-8B anchor) restore.\n"
      "bytes,block,repeats,gib_per_s,t_hash_4gib_s\n";
  char row[256];
  std::snprintf(row, sizeof(row), "%zu,%zu,%zu,%.3f,%.3f\n", options.bytes, options.block_bytes,
                options.repeats, gib_per_second, t_hash_4gib);
  csv += row;
  if (std::FILE* out = std::fopen(options.out.c_str(), "wb")) {
    std::fwrite(csv.data(), 1, csv.size(), out);
    std::fclose(out);
    std::printf("csv written: %s\n", options.out.c_str());
  }
  return 0;
}
