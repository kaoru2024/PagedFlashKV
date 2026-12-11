// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — TensorRT ping-pong vision-feature cache (Phase 3).
#include "pfkv/vision_cache.hpp"

#if PFKV_ENABLE_TENSORRT

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <list>
#include <unordered_map>

namespace pfkv {

namespace {

class TrtLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
 // Only warnings and errors: a builder info line per layer would drown the
 // benchmark output, but a silent failure would be unforgivable.
    if (severity <= Severity::kWARNING) {
      std::fprintf(stderr, "[tensorrt] %s\n", message == nullptr ? "" : message);
    }
  }
};

std::string cuda_text(const char* what, cudaError_t status) {
  return std::string(what) + ": " + cudaGetErrorString(status);
}

struct Slot {
  nvinfer1::IExecutionContext* context = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t done = nullptr;
  void* input = nullptr; // device
  void* output = nullptr; // device
  std::uint64_t pending_key = 0;
  std::size_t pending_index = 0;
  bool busy = false;
};

} // namespace

struct TrtVisionCache::Impl {
  VisionCacheConfig config;
  TrtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  Slot slots[2];
  std::size_t next_slot = 0;
  bool opened = false;

  std::string input_name;
  std::string output_name;

 // LRU feature cache. A list gives O(1) move-to-front; the map points at the
 // list node so a hit never allocates.
  struct Entry {
    std::uint64_t key = 0;
    std::vector<float> features;
  };
  std::list<Entry> lru;
  std::unordered_map<std::uint64_t, std::list<Entry>::iterator> index;
  VisionCacheStats stats;

  Error load_or_build_engine() {
    namespace fs = std::filesystem;
    const fs::path onnx_path(config.onnx_path);
    const fs::path engine_path(config.engine_cache_path);
    if (!fs::exists(onnx_path)) {
      return Error{Errc::not_found, "ONNX model not found: " + config.onnx_path};
    }

    std::vector<char> serialized;
    const bool cache_usable = fs::exists(engine_path) &&
                              fs::last_write_time(engine_path) >= fs::last_write_time(onnx_path);
    if (cache_usable) {
      std::ifstream in(engine_path, std::ios::binary);
      serialized.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }

    if (serialized.empty()) {
      nvinfer1::IRuntime* probe = nvinfer1::createInferRuntime(logger);
      if (probe == nullptr) return Error{Errc::io_error, "createInferRuntime failed"};
      std::unique_ptr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger)};
      if (!builder) {
        delete probe;
        return Error{Errc::io_error, "createInferBuilder failed"};
      }
 // TensorRT 10+ networks are always explicit-batch; the flag no longer exists.
      std::unique_ptr<nvinfer1::INetworkDefinition> network{builder->createNetworkV2(0)};
      if (!network) {
        delete probe;
        return Error{Errc::io_error, "createNetworkV2 failed"};
      }
      std::unique_ptr<nvonnxparser::IParser> parser{nvonnxparser::createParser(*network, logger)};
      if (!parser) {
        delete probe;
        return Error{Errc::io_error, "createParser failed"};
      }
      if (!parser->parseFromFile(config.onnx_path.c_str(),
                                 static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        delete probe;
        return Error{Errc::invalid_argument, "ONNX parse failed: " + config.onnx_path};
      }
      std::unique_ptr<nvinfer1::IBuilderConfig> builder_config{builder->createBuilderConfig()};
      if (!builder_config) {
        delete probe;
        return Error{Errc::io_error, "createBuilderConfig failed"};
      }
      builder_config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 256ull << 20);
      std::unique_ptr<nvinfer1::IHostMemory> blob{builder->buildSerializedNetwork(*network, *builder_config)};
      delete probe;
      if (!blob) return Error{Errc::io_error, "buildSerializedNetwork failed"};
      serialized.assign(static_cast<const char*>(blob->data()),
                        static_cast<const char*>(blob->data()) + blob->size());
      if (!config.engine_cache_path.empty()) {
        std::ofstream out(engine_path, std::ios::binary | std::ios::trunc);
        out.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
      }
    }

    runtime.reset(nvinfer1::createInferRuntime(logger));
    if (!runtime) return Error{Errc::io_error, "createInferRuntime failed"};
    engine.reset(runtime->deserializeCudaEngine(serialized.data(), serialized.size()));
    if (!engine) return Error{Errc::io_error, "deserializeCudaEngine failed (version mismatch?)"};

 // Discover the single input and single output by I/O mode rather than by
 // hard-coded tensor names.
    const std::int32_t tensors = engine->getNbIOTensors();
    for (std::int32_t i = 0; i < tensors; ++i) {
      const char* name = engine->getIOTensorName(i);
      const auto mode = engine->getTensorIOMode(name);
      if (mode == nvinfer1::TensorIOMode::kINPUT && input_name.empty()) input_name = name;
      if (mode == nvinfer1::TensorIOMode::kOUTPUT && output_name.empty()) output_name = name;
    }
    if (input_name.empty() || output_name.empty()) {
      return Error{Errc::invalid_configuration, "engine must expose one input and one output"};
    }
    return {};
  }

  void release_slots() noexcept {
    for (Slot& slot : slots) {
      if (slot.input != nullptr) cudaFree(slot.input);
      slot.input = nullptr;
      if (slot.output != nullptr) cudaFree(slot.output);
      slot.output = nullptr;
      if (slot.done != nullptr) cudaEventDestroy(slot.done);
      slot.done = nullptr;
      if (slot.context != nullptr) delete slot.context;
      slot.context = nullptr;
      if (slot.stream != nullptr) cudaStreamDestroy(slot.stream);
      slot.stream = nullptr;
      slot.busy = false;
    }
  }

  Error open_impl() {
    if (opened) return {};
    cudaError_t status = cudaSetDevice(config.device);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_text("cudaSetDevice", status)};

    for (Slot& slot : slots) {
      status = cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking);
      if (status != cudaSuccess) return Error{Errc::io_error, cuda_text("cudaStreamCreate", status)};
      status = cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming);
      if (status != cudaSuccess) return Error{Errc::io_error, cuda_text("cudaEventCreate", status)};
    }
    if (Error err = load_or_build_engine(); err) return err;

    const std::size_t in_bytes = config.input_elements * sizeof(float);
    const std::size_t out_bytes = config.feature_elements * sizeof(float);
    for (Slot& slot : slots) {
      status = cudaMalloc(&slot.input, in_bytes);
      if (status != cudaSuccess) return Error{Errc::resource_exhausted, cuda_text("cudaMalloc(input)", status)};
      status = cudaMalloc(&slot.output, out_bytes);
      if (status != cudaSuccess) return Error{Errc::resource_exhausted, cuda_text("cudaMalloc(output)", status)};
 // Two contexts over one engine: each keeps its own tensor addresses, which
 // is what allows the second encode to start before the first is harvested.
      slot.context = engine->createExecutionContext();
      if (slot.context == nullptr) return Error{Errc::io_error, "createExecutionContext failed"};
      if (!slot.context->setTensorAddress(input_name.c_str(), slot.input)) {
        return Error{Errc::invalid_configuration, "setTensorAddress(input) rejected for " + input_name};
      }
      if (!slot.context->setTensorAddress(output_name.c_str(), slot.output)) {
        return Error{Errc::invalid_configuration, "setTensorAddress(output) rejected for " + output_name};
      }
    }
    opened = true;
    return {};
  }

 // Submits one image on slot and records the completion event.
  Error submit(Slot& slot, const float* image, std::uint64_t key, std::size_t index) {
    const std::size_t in_bytes = config.input_elements * sizeof(float);
    cudaError_t status =
        cudaMemcpyAsync(slot.input, image, in_bytes, cudaMemcpyHostToDevice, slot.stream);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_text("cudaMemcpyAsync(H2D)", status)};
    if (!slot.context->enqueueV3(slot.stream)) return Error{Errc::io_error, "enqueueV3 rejected the batch"};
    status = cudaEventRecord(slot.done, slot.stream);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_text("cudaEventRecord", status)};
    slot.pending_key = key;
    slot.pending_index = index;
    slot.busy = true;
    return {};
  }

 // Waits for slot, copies its features into the cache, and (when sink is given)
 // into the caller's per-request slot.
  Error harvest(Slot& slot, std::vector<std::vector<float>>* sink) {
    cudaError_t status = cudaEventSynchronize(slot.done);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_text("cudaEventSynchronize", status)};
    std::vector<float> features(config.feature_elements);
    status = cudaMemcpy(features.data(), slot.output, config.feature_elements * sizeof(float),
                        cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_text("cudaMemcpy(D2H)", status)};
    slot.busy = false;
    ++stats.encoded;
    stats.bytes_in += config.input_elements * sizeof(float);
    if (sink != nullptr && slot.pending_index < sink->size()) {
      (*sink)[slot.pending_index] = features;
    }
    insert(slot.pending_key, std::move(features));
    return {};
  }

  void insert(std::uint64_t key, std::vector<float> features) {
    auto it = index.find(key);
    if (it != index.end()) {
      it->second->features = std::move(features);
      lru.splice(lru.begin(), lru, it->second);
      return;
    }
    lru.push_front(Entry{key, std::move(features)});
    index.emplace(key, lru.begin());
    if (index.size() > config.capacity) {
      const Entry& victim = lru.back();
      index.erase(victim.key);
      lru.pop_back();
      ++stats.evictions;
    }
  }

  bool lookup(std::uint64_t key, std::vector<float>& features) {
    auto it = index.find(key);
    if (it == index.end()) return false;
    features = it->second->features;
    lru.splice(lru.begin(), lru, it->second);
    ++stats.hits;
    return true;
  }

  void close_impl() noexcept {
    if (!opened) return;
    for (Slot& slot : slots) {
      if (slot.stream != nullptr) cudaStreamSynchronize(slot.stream);
    }
    release_slots();
    engine.reset();
    runtime.reset();
    index.clear();
    lru.clear();
    opened = false;
  }
};

TrtVisionCache::TrtVisionCache(VisionCacheConfig config) : impl_(std::make_unique<Impl>()) {
  impl_->config = std::move(config);
}

TrtVisionCache::~TrtVisionCache() { impl_->close_impl(); }

Error TrtVisionCache::open() { return impl_->open_impl(); }

void TrtVisionCache::close() noexcept { impl_->close_impl(); }

Error TrtVisionCache::encode(const float* image, std::uint64_t key, std::vector<float>& features,
                             bool& hit) {
  if (!impl_->opened) return Error{Errc::not_open, "vision cache is not open"};
  if (image == nullptr) return Error{Errc::invalid_argument, "image is null"};
  if (impl_->lookup(key, features)) {
    hit = true;
    return {};
  }
  hit = false;
  ++impl_->stats.misses;
  Slot& slot = impl_->slots[impl_->next_slot];
  impl_->next_slot = (impl_->next_slot + 1) % 2;
  ++impl_->stats.context_switches;
  if (slot.busy) {
    if (Error err = impl_->harvest(slot, nullptr); err) return err;
  }
  if (Error err = impl_->submit(slot, image, key, 0); err) return err;
  if (Error err = impl_->harvest(slot, nullptr); err) return err;
  features = impl_->index.at(key)->features;
  return {};
}

Error TrtVisionCache::encode_many(const std::vector<const float*>& images,
                                  const std::vector<std::uint64_t>& keys, std::vector<float>& features,
                                  std::vector<std::uint8_t>& hits) {
  if (!impl_->opened) return Error{Errc::not_open, "vision cache is not open"};
  if (images.size() != keys.size()) return Error{Errc::invalid_argument, "images and keys differ in size"};

  const std::size_t count = images.size();
  features.assign(count * impl_->config.feature_elements, 0.0f);
  hits.assign(count, 0);
  std::vector<std::vector<float>> pending(count);

 // Misses go through the two contexts in submission order; hits are filled from
 // the host cache immediately and never touch the GPU.
  std::size_t next = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (impl_->lookup(keys[i], pending[i])) {
      hits[i] = 1;
      continue;
    }
    ++impl_->stats.misses;
    Slot& slot = impl_->slots[next];
    next = (next + 1) % 2;
    ++impl_->stats.context_switches;
    if (slot.busy) {
      if (Error err = impl_->harvest(slot, &pending); err) return err;
    }
    if (Error err = impl_->submit(slot, images[i], keys[i], i); err) return err;
 // Harvest the other slot while this one runs, so the GPU never idles waiting
 // for a host copy.
    Slot& other = impl_->slots[next];
    if (other.busy && other.pending_key != keys[i]) {
      if (Error err = impl_->harvest(other, &pending); err) return err;
    }
  }
  for (Slot& slot : impl_->slots) {
    if (slot.busy) {
      if (Error err = impl_->harvest(slot, &pending); err) return err;
    }
  }

  for (std::size_t i = 0; i < count; ++i) {
    const std::vector<float>& source = pending[i];
    if (source.size() != impl_->config.feature_elements) {
      return Error{Errc::io_error, "encoded feature for request " + std::to_string(i) + " was not harvested"};
    }
    std::copy(source.begin(), source.end(),
              features.begin() + static_cast<std::ptrdiff_t>(i * impl_->config.feature_elements));
  }
  return {};
}

VisionCacheStats TrtVisionCache::stats() const noexcept { return impl_->stats; }

std::string TrtVisionCache::describe() const {
  char buffer[320];
  std::snprintf(buffer, sizeof(buffer),
                "TrtVisionCache(engine=%s, context_slots=2, capacity=%zu, encoded=%llu, hits=%llu, "
                "misses=%llu, evictions=%llu, switches=%llu)",
                impl_->config.engine_cache_path.c_str(), impl_->config.capacity,
                static_cast<unsigned long long>(impl_->stats.encoded),
                static_cast<unsigned long long>(impl_->stats.hits),
                static_cast<unsigned long long>(impl_->stats.misses),
                static_cast<unsigned long long>(impl_->stats.evictions),
                static_cast<unsigned long long>(impl_->stats.context_switches));
  return std::string(buffer);
}

} // namespace pfkv

#endif // PFKV_ENABLE_TENSORRT
