// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — experiment 8: vision-encoder frames stored as blocks in the SAME pool.
//
// Phase 3 as specified was a feature cache; this driver closes the narrative gap by
// treating the encoder's output as what it physically is — a 256 KiB blob — and
// putting it through the Tier-2 store and Tier-1 block pool that the KV path uses:
//
//  encode:  frame -> TensorRT encoder (2 contexts, ping-pong) -> 256 KiB feature
//           map -> O_DIRECT pwrite into the PagedFlashKV store + manifest digest
//  restore: PagedFlashKV store -> BlockPool -> O_DIRECT read -> digest verified
//
// The point is not the encoder (a stand-in CNN) but that a vision front-end and a KV
// cache can share one block store, one digest scheme and one restore engine.
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "pfkv/block_pool.hpp"
#include "pfkv/storage_backend.hpp"
#include "pfkv/store_layout.hpp"
#include "pfkv/types.hpp"
#include "pfkv/xxhash64.hpp"

#if PFKV_ENABLE_TENSORRT
#include "pfkv/vision_cache.hpp"
#endif

namespace {

using pfkv::BlockId;
using pfkv::Error;
using pfkv::Errc;

constexpr int kExitUsage = 2;
constexpr int kExitFailure = 4;

constexpr std::size_t kFeatureElements = 16 * 64 * 64; // fp32 -> exactly one 256 KiB block

struct Options {
  std::string onnx;
  std::string store;
  std::string engine = "/tmp/pfkv_vision_map.engine";
  std::size_t frames = 64;
  std::size_t input_elements = 3 * 64 * 64;
  std::size_t slots = 32;
  bool help = false;
};

void print_usage(std::FILE* out) {
  std::fprintf(out,
               "usage: pfkv_bench_vision_blocks --onnx <model> --store <dir> [options]\n"
               "  --onnx <path>    ONNX encoder whose output is %zu floats (256 KiB)\n"
               "  --store <dir>    PagedFlashKV store directory (created)\n"
               "  --engine <path>  serialized TensorRT engine cache\n"
               "  --frames <n>     frames to encode then restore (default %zu)\n"
               "  --slots <n>      block pool slots for the restore phase (default %zu)\n",
               static_cast<std::size_t>(kFeatureElements), Options{}.frames, Options{}.slots);
}

void fail(int code, const std::string& message) {
  std::fprintf(stderr, "pfkv_bench_vision_blocks: %s\n", message.c_str());
  std::exit(code);
}

std::uint64_t now_ns() noexcept {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
 .count());
}

std::vector<float> make_frame(std::size_t index, std::size_t elements) {
  std::vector<float> frame(elements);
  std::uint64_t state = 0x243f6a8885a308d3ull + static_cast<std::uint64_t>(index) * 0x9E3779B97F4A7C15ull;
  for (float& value : frame) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    value = static_cast<float>(state % 1000) / 1000.0f - 0.5f;
  }
  return frame;
}

} // namespace

int main(int argc, char** argv) {
#if !PFKV_ENABLE_TENSORRT
  std::fprintf(stderr, "pfkv_bench_vision_blocks: built without PFKV_ENABLE_TENSORRT=ON\n");
  return kExitFailure;
#else
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    const auto value = [&]() -> const char* {
      if (i + 1 >= argc) fail(kExitUsage, "missing value for " + flag);
      return argv[++i];
    };
    if (flag == "--onnx") {
      options.onnx = value();
    } else if (flag == "--store") {
      options.store = value();
    } else if (flag == "--engine") {
      options.engine = value();
    } else if (flag == "--input-elements") {
      options.input_elements = std::strtoull(value(), nullptr, 10);
    } else if (flag == "--frames") {
      options.frames = std::strtoull(value(), nullptr, 10);
    } else if (flag == "--slots") {
      options.slots = std::strtoull(value(), nullptr, 10);
    } else if (flag == "--help" || flag == "-h") {
      options.help = true;
    } else {
      fail(kExitUsage, "unknown option " + flag);
    }
  }
  if (options.help) {
    print_usage(stdout);
    return 0;
  }
  if (options.onnx.empty() || options.store.empty()) fail(kExitUsage, "--onnx and --store are required");

  const std::filesystem::path store_dir(options.store);
  std::filesystem::create_directories(store_dir);
  const pfkv::StorePaths paths = pfkv::store_paths(store_dir);

 // ---- phase 1: encode frames into 256 KiB blocks on disk --------------------
  pfkv::VisionCacheConfig config;
  config.onnx_path = options.onnx;
  config.engine_cache_path = options.engine;
  config.capacity = 4; // the store is the cache here, not host memory
  config.input_elements = options.input_elements;
  config.feature_elements = kFeatureElements;

  pfkv::TrtVisionCache encoder(config);
  if (const Error err = encoder.open(); err) fail(kExitFailure, "encoder.open(): " + err.detail);

  const int fd = ::open(paths.data.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_DIRECT | O_CLOEXEC, 0644);
  if (fd < 0) fail(kExitFailure, std::string("open(store): ") + std::strerror(errno));
  const std::size_t block_bytes = pfkv::kBlockSizeBytes;
  if (::ftruncate(fd, static_cast<off_t>(options.frames * block_bytes)) != 0) {
    fail(kExitFailure, "ftruncate failed");
  }

  auto buffer = pfkv::AlignedBuffer::allocate(block_bytes);
  if (!buffer.ok()) fail(kExitFailure, "aligned buffer: " + buffer.error().detail);

  pfkv::Manifest manifest;
  manifest.block_size_bytes = block_bytes;

  std::vector<const float*> pointers;
  std::vector<std::uint64_t> keys;
  std::vector<std::vector<float>> frames;
  frames.reserve(options.frames);
  for (std::size_t i = 0; i < options.frames; ++i) frames.push_back(make_frame(i, options.input_elements));
  for (std::size_t i = 0; i < frames.size(); ++i) {
    pointers.push_back(frames[i].data());
    keys.push_back(0x1000ull + i);
  }

  std::vector<float> features;
  std::vector<std::uint8_t> hits;
  const std::uint64_t encode_start = now_ns();
  if (const Error err = encoder.encode_many(pointers, keys, features, hits); err) {
    fail(kExitFailure, "encode_many: " + err.detail);
  }
  const std::uint64_t encode_ns = now_ns() - encode_start;

  for (std::size_t i = 0; i < options.frames; ++i) {
    const float* src = features.data() + i * kFeatureElements;
    std::memcpy(buffer.value().bytes(), src, block_bytes);
    const std::uint64_t digest = pfkv::xxh64(buffer.value().bytes(), block_bytes);
    const off_t offset = static_cast<off_t>(i * block_bytes);
    const ssize_t written = ::pwrite(fd, buffer.value().bytes(), block_bytes, offset);
    if (written != static_cast<ssize_t>(block_bytes)) fail(kExitFailure, "pwrite failed");
    manifest.entries.push_back(pfkv::ManifestEntry{static_cast<BlockId>(i + 1),
                                                     static_cast<std::uint64_t>(offset), digest, 1, 0});
  }
  ::fdatasync(fd);
  ::close(fd);
  if (const pfkv::Result<void> sealed = manifest.seal(); !sealed.ok()) {
    fail(kExitFailure, "manifest.seal(): " + sealed.error().detail);
  }
  if (const pfkv::Result<void> saved = manifest.save(paths.manifest); !saved.ok()) {
    fail(kExitFailure, "manifest.save(): " + saved.error().detail);
  }

 // ---- phase 2: restore the same blocks through the KV block pool ------------
  pfkv::BackendConfig backend_config;
  backend_config.kind = pfkv::BackendKind::ODirect;
  backend_config.data_path = paths.data;
  backend_config.manifest_path = paths.manifest;
  pfkv::ODirectThreadPoolBackend backend(backend_config);
  if (const Error err = backend.open(); err) fail(kExitFailure, "backend.open(): " + err.detail);

  pfkv::BlockPoolConfig pool_config;
  pool_config.slot_count = options.slots;
  pfkv::BlockPool pool(pool_config, backend);

  std::size_t verified = 0;
  const std::uint64_t restore_start = now_ns();
  for (std::size_t i = 0; i < options.frames; ++i) {
    pfkv::Result<pfkv::PinnedBlock> pinned = pool.acquire(static_cast<BlockId>(i + 1));
    if (!pinned.ok()) fail(kExitFailure, "restore: " + pinned.error().detail);
    const std::uint64_t digest = pfkv::xxh64(pinned.value().bytes(), block_bytes);
    if (digest == manifest.find(static_cast<BlockId>(i + 1))->digest) ++verified;
    pinned.value().reset();
  }
  const std::uint64_t restore_ns = now_ns() - restore_start;

  std::size_t verified_warm = 0;
  const std::uint64_t warm_start = now_ns();
  for (std::size_t i = 0; i < options.frames; ++i) {
    pfkv::Result<pfkv::PinnedBlock> pinned = pool.acquire(static_cast<BlockId>(i + 1));
    if (!pinned.ok()) fail(kExitFailure, "warm restore: " + pinned.error().detail);
    if (pfkv::xxh64(pinned.value().bytes(), block_bytes) ==
        manifest.find(static_cast<BlockId>(i + 1))->digest) {
      ++verified_warm;
    }
    pinned.value().reset();
  }
  const std::uint64_t warm_ns = now_ns() - warm_start;

  const double encode_ms = static_cast<double>(encode_ns) / 1e6;
  const double restore_ms = static_cast<double>(restore_ns) / 1e6;
  const double warm_ms = static_cast<double>(warm_ns) / 1e6;
  const double per_frame_restore = restore_ms / static_cast<double>(options.frames);
  std::printf("frames=%zu block=%zu B (encoder output)\n", options.frames, block_bytes);
  std::printf("encode : %8.2f ms total  %6.2f ms/frame\n", encode_ms, encode_ms / static_cast<double>(options.frames));
  std::printf("restore: %8.2f ms total  %6.2f ms/frame  (verified %zu/%zu)\n", restore_ms, per_frame_restore,
              verified, options.frames);
  std::printf("speedup: %.1fx  (encoder vs block restore)\n", encode_ms > 0.0 ? encode_ms / restore_ms : 0.0);
  std::printf("restore(warm): %8.2f ms total  %6.2f ms/frame  (verified %zu/%zu)\n", warm_ms,
              warm_ms / static_cast<double>(options.frames), verified_warm, options.frames);
  std::printf("SUMMARY exp=8 frames=%zu block=%zu input=%zu encode_ms=%.2f restore_cold_ms=%.2f "
              "restore_warm_ms=%.2f per_frame_warm_ms=%.2f speedup_vs_encode=%.2f verified=%zu\n",
              options.frames, block_bytes, options.input_elements, encode_ms, restore_ms, warm_ms,
              warm_ms / static_cast<double>(options.frames),
              warm_ms > 0.0 ? encode_ms / warm_ms : 0.0, verified_warm);
  return verified == options.frames ? 0 : kExitFailure;
#endif
}