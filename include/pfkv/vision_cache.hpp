// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — Phase 3 module: vision-encoder feature cache with a TensorRT
// ping-pong executor.
//
// Why it exists: a vision front-end (SigLIP-class encoder) re-encodes the same
// image every time a request touches it. The features are as reusable as a KV
// prefix is, so the same idea applies — cache the expensive artefact, key it by
// content, and make the cache hit cheaper than the recompute by a measurable
// margin. Two independent TensorRT execution contexts make consecutive encodes
// overlap instead of serialising on one context's synchronisation.
//
// This module is compiled only with PFKV_ENABLE_TENSORRT=ON and is deliberately
// independent of the KV pool: it shares the discipline (Error, no exceptions
// across the API, no lock held across GPU work), not the data structures.
#pragma once

#if PFKV_ENABLE_TENSORRT

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "pfkv/types.hpp"

namespace pfkv {

struct VisionCacheConfig {
  std::string onnx_path; // model to build/load
  std::string engine_cache_path; // serialized engine; rebuilt when the ONNX is newer
  std::size_t capacity = 512; // feature vectors held in host memory
  int device = 0;
  std::uint64_t input_elements = 3 * 64 * 64; // NCHW floats
  std::size_t feature_elements = 64;
};

struct VisionCacheStats {
  std::uint64_t encoded = 0; // encoder invocations (cache misses that ran TRT)
  std::uint64_t hits = 0; // served from the feature cache
  std::uint64_t misses = 0;
  std::uint64_t evictions = 0;
  std::uint64_t context_switches = 0;
  std::uint64_t bytes_in = 0;
};

class TrtVisionCache {
 public:
  explicit TrtVisionCache(VisionCacheConfig config);
  ~TrtVisionCache();

  TrtVisionCache(const TrtVisionCache&) = delete;
  TrtVisionCache& operator=(const TrtVisionCache&) = delete;

 // Builds or deserializes the engine and creates both execution contexts.
  Error open();
  void close() noexcept;

 // One image through the cache. key must be a content hash of the image; hit is
 // set when the features came from the cache rather than from the encoder.
  Error encode(const float* image, std::uint64_t key, std::vector<float>& features, bool& hit);

 // Pipelined batch: up to two encodes in flight, alternating between the two
 // contexts, harvesting in submission order. This is the shape the benchmark
 // measures; encode() is the one-image degenerate case.
  Error encode_many(const std::vector<const float*>& images, const std::vector<std::uint64_t>& keys,
                    std::vector<float>& features, std::vector<std::uint8_t>& hits);

  [[nodiscard]] VisionCacheStats stats() const noexcept;
  [[nodiscard]] std::string describe() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace pfkv

#endif // PFKV_ENABLE_TENSORRT
