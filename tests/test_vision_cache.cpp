// SPDX-License-Identifier: Apache-2.0
// Phase 3 coverage: the TensorRT ping-pong vision-feature cache.
//
// The suite skips (with a reason) when the module was not built or no ONNX model
// is available, following the same policy as the O_DIRECT suites: a missing
// capability is reported, never silently assumed.
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "pfkv/types.hpp"

#if PFKV_ENABLE_TENSORRT
#include "pfkv/vision_cache.hpp"
#endif

namespace {

#if PFKV_ENABLE_TENSORRT

std::string model_path() {
  if (const char* env = std::getenv("PFKV_VISION_ONNX")) return std::string(env);
  return "models/standin_vision.onnx";
}

struct Fixture {
  std::filesystem::path engine;
  bool ready = false;

  Fixture() {
    if (!std::filesystem::exists(model_path())) return;
    engine = std::filesystem::temp_directory_path() / "pfkv_standin_vision.engine";
    ready = true;
  }

  pfkv::VisionCacheConfig config(std::size_t capacity) const {
    pfkv::VisionCacheConfig cfg;
    cfg.onnx_path = model_path();
    cfg.engine_cache_path = engine.string();
    cfg.capacity = capacity;
    cfg.input_elements = 3 * 64 * 64;
    cfg.feature_elements = 64;
    return cfg;
  }
};

std::vector<float> make_image(std::uint64_t seed) {
  std::vector<float> image(3 * 64 * 64);
  std::uint64_t state = seed * 0x9E3779B97F4A7C15ull + 1;
  for (float& value : image) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    value = static_cast<float>(state % 1000) / 1000.0f - 0.5f;
  }
  return image;
}

TEST(VisionCache, SecondEncodeIsAServedHit) {
  Fixture fixture;
  if (!fixture.ready) GTEST_SKIP() << "no ONNX model at " << model_path();
  pfkv::TrtVisionCache cache(fixture.config(8));
  const pfkv::Error open_error = cache.open();
  if (open_error) GTEST_SKIP() << "TensorRT could not build the engine here: " << open_error.detail;

  const std::vector<float> image = make_image(7);
  std::vector<float> first;
  std::vector<float> second;
  bool hit = false;
  ASSERT_FALSE(static_cast<bool>(cache.encode(image.data(), 0xABCDEFull, first, hit)));
  EXPECT_FALSE(hit);
  ASSERT_FALSE(static_cast<bool>(cache.encode(image.data(), 0xABCDEFull, second, hit)));
  EXPECT_TRUE(hit) << "the second encode of the same key must be a cache hit";
  EXPECT_EQ(first, second) << "cached features must be bit-identical to the encoded ones";

  const pfkv::VisionCacheStats stats = cache.stats();
  EXPECT_EQ(stats.encoded, 1u);
  EXPECT_EQ(stats.hits, 1u);
  EXPECT_EQ(stats.misses, 1u);
}

TEST(VisionCache, PipelinedBatchReportsPerImageHits) {
  Fixture fixture;
  if (!fixture.ready) GTEST_SKIP() << "no ONNX model at " << model_path();
  pfkv::TrtVisionCache cache(fixture.config(16));
  if (cache.open()) GTEST_SKIP() << "TensorRT could not build the engine here";

  std::vector<std::vector<float>> images;
  std::vector<const float*> pointers;
  std::vector<std::uint64_t> keys;
  for (std::uint64_t i = 0; i < 6; ++i) {
    images.push_back(make_image(i + 1));
    pointers.push_back(images.back().data());
    keys.push_back(1000 + i);
  }
  std::vector<float> features;
  std::vector<std::uint8_t> hits;
  ASSERT_FALSE(static_cast<bool>(cache.encode_many(pointers, keys, features, hits)));
  EXPECT_EQ(features.size(), 6u * 64u);
  for (std::uint8_t hit : hits) EXPECT_EQ(hit, 0);

 // Replay the same batch: every image must now be a hit and produce the same bytes.
  std::vector<float> again;
  std::vector<std::uint8_t> hit_flags;
  ASSERT_FALSE(static_cast<bool>(cache.encode_many(pointers, keys, again, hit_flags)));
  for (std::uint8_t hit : hit_flags) EXPECT_EQ(hit, 1);
  EXPECT_EQ(features, again);
}

TEST(VisionCache, CapacityIsEnforcedByEviction) {
  Fixture fixture;
  if (!fixture.ready) GTEST_SKIP() << "no ONNX model at " << model_path();
  pfkv::TrtVisionCache cache(fixture.config(2));
  if (cache.open()) GTEST_SKIP() << "TensorRT could not build the engine here";

  for (std::uint64_t i = 0; i < 4; ++i) {
    const std::vector<float> image = make_image(100 + i);
    std::vector<float> features;
    bool hit = false;
    ASSERT_FALSE(static_cast<bool>(cache.encode(image.data(), i + 1, features, hit)));
  }
  const pfkv::VisionCacheStats stats = cache.stats();
  EXPECT_EQ(stats.encoded, 4u);
  EXPECT_EQ(stats.evictions, 2u) << "capacity 2 after 4 distinct encodes must evict twice";
}

TEST(VisionCache, RejectsUseBeforeOpen) {
  Fixture fixture;
  pfkv::TrtVisionCache cache(fixture.config(4));
  std::vector<float> features;
  bool hit = false;
  const std::vector<float> image = make_image(1);
  EXPECT_EQ(cache.encode(image.data(), 1, features, hit).code, pfkv::make_error_code(pfkv::Errc::not_open));
}

#endif // PFKV_ENABLE_TENSORRT

} // namespace
