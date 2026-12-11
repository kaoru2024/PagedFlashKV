// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — experiment 5: does caching vision-encoder features actually pay?
//
// The Phase 3 claim is narrow: a vision encoder produces the same features for the
// same image, so a content-keyed feature cache should beat re-encoding whenever the
// workload revisits images. This driver measures that on a stand-in CNN with the
// TensorRT two-context executor, using a skewed reuse pattern.
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <string>
#include <vector>

#include "pfkv/types.hpp"

#if PFKV_ENABLE_TENSORRT
#include "pfkv/vision_cache.hpp"
#endif

namespace {

constexpr int kExitUsage = 2;

struct Options {
  std::string onnx = "models/standin_vision.onnx";
  std::string engine = "/tmp/pfkv_standin_vision.engine";
  std::string out = "results/exp5_vision.csv";
  std::size_t images = 64;
  std::size_t requests = 512;
  std::size_t capacity = 64;
  std::size_t hot = 8;
  double hot_fraction = 0.8;
  bool help = false;
};

void print_usage(std::FILE* out) {
  std::fprintf(out,
               "usage: pfkv_bench_vision [options]\n"
               "  --onnx <path>      ONNX model (default %s)\n"
               "  --images <n>       distinct images (default %zu)\n"
               "  --requests <n>     encode requests (default %zu)\n"
               "  --capacity <n>     feature cache entries (default %zu)\n"
               "  --hot <n>          hot-set size (default %zu)\n"
               "  --hot-fraction <f> traffic share of the hot set (default %.2f)\n"
               "  --out <path>       CSV output (default results/exp5_vision.csv)\n"
               "  --help             this text\n",
               Options{}.onnx.c_str(), Options{}.images, Options{}.requests, Options{}.capacity,
               Options{}.hot, Options{}.hot_fraction);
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
        std::fprintf(stderr, "pfkv_bench_vision: missing value for %s\n", flag.c_str());
        std::exit(kExitUsage);
      }
      return argv[++i];
    };
    if (flag == "--onnx") {
      options.onnx = value();
    } else if (flag == "--engine") {
      options.engine = value();
    } else if (flag == "--images") {
      if (!parse_size(value(), options.images)) std::exit(kExitUsage);
    } else if (flag == "--requests") {
      if (!parse_size(value(), options.requests)) std::exit(kExitUsage);
    } else if (flag == "--capacity") {
      if (!parse_size(value(), options.capacity)) std::exit(kExitUsage);
    } else if (flag == "--hot") {
      if (!parse_size(value(), options.hot)) std::exit(kExitUsage);
    } else if (flag == "--hot-fraction") {
      options.hot_fraction = std::strtod(value(), nullptr);
    } else if (flag == "--out") {
      options.out = value();
    } else if (flag == "--help" || flag == "-h") {
      options.help = true;
    } else {
      std::fprintf(stderr, "pfkv_bench_vision: unknown option %s\n", flag.c_str());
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

#if !PFKV_ENABLE_TENSORRT
  std::fprintf(stderr, "pfkv_bench_vision: built without PFKV_ENABLE_TENSORRT=ON\n");
  return 4;
#else
  const std::uint64_t input_elements = 3 * 64 * 64;
  const std::size_t feature_elements = 64;

  std::vector<std::vector<float>> pool(options.images);
  std::vector<std::uint64_t> keys(options.images);
  std::uint64_t state = 0x243f6a8885a308d3ull;
  const auto next_random = [&state]() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 2685821657736338717ull;
  };
  for (std::size_t i = 0; i < options.images; ++i) {
    pool[i].resize(input_elements);
    for (float& value : pool[i]) {
      value = static_cast<float>(next_random() % 1000) / 1000.0f - 0.5f;
    }
    keys[i] = 0x100000ull + i;
  }

  std::vector<std::size_t> order;
  order.reserve(options.requests);
  for (std::size_t i = 0; i < options.requests; ++i) {
    const double u = static_cast<double>(next_random() % 1000000) / 1000000.0;
    if (u < options.hot_fraction && options.hot > 0) {
      order.push_back(static_cast<std::size_t>(next_random() % options.hot));
    } else {
      order.push_back(static_cast<std::size_t>(next_random() % options.images));
    }
  }

  pfkv::VisionCacheConfig config;
  config.onnx_path = options.onnx;
  config.engine_cache_path = options.engine;
  config.capacity = options.capacity;
  config.input_elements = input_elements;
  config.feature_elements = feature_elements;

  pfkv::TrtVisionCache cache(config);
  if (const pfkv::Error open_error = cache.open(); open_error) {
    std::fprintf(stderr, "pfkv_bench_vision: open failed: %s\n", open_error.detail.c_str());
    return 4;
  }

  std::vector<const float*> pointers;
  std::vector<std::uint64_t> request_keys;
  pointers.reserve(order.size());
  request_keys.reserve(order.size());
  for (std::size_t index : order) {
    pointers.push_back(pool[index].data());
    request_keys.push_back(keys[index]);
  }

  std::vector<float> features;
  std::vector<std::uint8_t> hits;
  {
    std::vector<const float*> warm;
    warm.push_back(pool[0].data());
    std::vector<std::uint64_t> warm_keys;
    warm_keys.push_back(keys[0]);
    std::vector<float> sink;
    std::vector<std::uint8_t> sink_hits;
    (void)cache.encode_many(warm, warm_keys, sink, sink_hits);
  }

  const std::uint64_t cached_start = now_ns();
  const pfkv::Error cached_error = cache.encode_many(pointers, request_keys, features, hits);
  const std::uint64_t cached_ns = now_ns() - cached_start;
  if (cached_error) {
    std::fprintf(stderr, "pfkv_bench_vision: cached run failed: %s\n", cached_error.detail.c_str());
    return 4;
  }
  const pfkv::VisionCacheStats stats = cache.stats();
  std::size_t served_from_cache = 0;
  for (std::uint8_t hit : hits) served_from_cache += hit;

 // Baseline: identical GPU work, cache defeated by unique keys so every request
 // is a genuine re-encode.
  pfkv::VisionCacheConfig bypass = config;
  bypass.capacity = 1;
  pfkv::TrtVisionCache encoder(bypass);
  if (const pfkv::Error open_error = encoder.open(); open_error) {
    std::fprintf(stderr, "pfkv_bench_vision: baseline open failed: %s\n", open_error.detail.c_str());
    return 4;
  }
  std::vector<std::uint64_t> unique_keys(request_keys.size());
  for (std::size_t i = 0; i < unique_keys.size(); ++i) unique_keys[i] = 0x90000000ull + i;
  std::vector<float> sink_features;
  std::vector<std::uint8_t> sink_hits;
  {
    std::vector<const float*> warm;
    warm.push_back(pool[0].data());
    std::vector<std::uint64_t> warm_keys;
    warm_keys.push_back(0x1ull);
    std::vector<float> sink;
    std::vector<std::uint8_t> sh;
    (void)encoder.encode_many(warm, warm_keys, sink, sh);
  }

  const std::uint64_t baseline_start = now_ns();
  const pfkv::Error baseline_error = encoder.encode_many(pointers, unique_keys, sink_features, sink_hits);
  const std::uint64_t baseline_ns = now_ns() - baseline_start;
  if (baseline_error) {
    std::fprintf(stderr, "pfkv_bench_vision: baseline failed: %s\n", baseline_error.detail.c_str());
    return 4;
  }

  const double cached_ms = static_cast<double>(cached_ns) / 1e6;
  const double baseline_ms = static_cast<double>(baseline_ns) / 1e6;
  const double speedup = cached_ms > 0.0 ? baseline_ms / cached_ms : 0.0;
  const double hit_ratio = options.requests > 0
                               ? static_cast<double>(served_from_cache) / static_cast<double>(options.requests)
                               : 0.0;

  std::printf("model=%s images=%zu requests=%zu capacity=%zu hot=%zu hot_fraction=%.2f\n", options.onnx.c_str(),
              options.images, options.requests, options.capacity, options.hot, options.hot_fraction);
  std::printf("cached   : %8.2f ms  (hits=%zu/%zu, encoded=%llu, evictions=%llu)\n", cached_ms,
              served_from_cache, options.requests, static_cast<unsigned long long>(stats.encoded),
              static_cast<unsigned long long>(stats.evictions));
  std::printf("baseline : %8.2f ms  (every request encoded)\n", baseline_ms);
  std::printf("speedup  : %.3fx with hit ratio %.3f\n", speedup, hit_ratio);
  std::printf(
      "SUMMARY exp=5 images=%zu requests=%zu capacity=%zu hit_ratio=%.3f cached_ms=%.2f baseline_ms=%.2f "
      "speedup=%.3f encoded=%llu evictions=%llu\n",
      options.images, options.requests, options.capacity, hit_ratio, cached_ms, baseline_ms, speedup,
      static_cast<unsigned long long>(stats.encoded),
      static_cast<unsigned long long>(stats.evictions));

  std::string csv =
      "# PagedFlashKV experiment 5: vision-encoder feature cache (TensorRT, 2 contexts)\n"
      "# cached_ms is the request stream with a content-keyed feature cache; baseline_ms\n"
      "# re-encodes every request. speedup = baseline_ms / cached_ms.\n"
      "images,requests,capacity,hot,hot_fraction,hit_ratio,cached_ms,baseline_ms,speedup,encoded,evictions\n";
  char row[320];
  std::snprintf(row, sizeof(row), "%zu,%zu,%zu,%zu,%.2f,%.3f,%.2f,%.2f,%.3f,%llu,%llu\n", options.images,
                options.requests, options.capacity, options.hot, options.hot_fraction, hit_ratio, cached_ms,
                baseline_ms, speedup, static_cast<unsigned long long>(stats.encoded),
                static_cast<unsigned long long>(stats.evictions));
  csv += row;
  if (std::FILE* out = std::fopen(options.out.c_str(), "wb")) {
    std::fwrite(csv.data(), 1, csv.size(), out);
    std::fclose(out);
    std::printf("csv written: %s\n", options.out.c_str());
  }
  return 0;
#endif
}
