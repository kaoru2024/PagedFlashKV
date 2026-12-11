// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — io_uring backend correctness.
//
// The backend is optional: when the build has no liburing, open() must fail with
// Errc::unsupported and say why, never silently fall back to another path.
#include <fcntl.h>
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <vector>

#include <gtest/gtest.h>

#include "pfkv/block_pool.hpp"
#include "pfkv/storage_backend.hpp"
#include "pfkv/store_layout.hpp"
#include "pfkv/types.hpp"
#include "pfkv/xxhash64.hpp"

namespace {

using pfkv::BlockId;
using pfkv::BlockPool;
using pfkv::BlockPoolConfig;
using pfkv::Errc;

class TmpStore {
 public:
  TmpStore() {
    static int counter = 0;
    root_ = std::filesystem::temp_directory_path() /
            ("pfkv_uring_" + std::to_string(::getpid()) + "_" + std::to_string(counter++));
    std::filesystem::create_directories(root_);
    paths_ = pfkv::store_paths(root_);
  }
  ~TmpStore() {
    std::error_code ec;
    std::filesystem::remove_all(root_, ec);
  }
  const pfkv::StorePaths& paths() const noexcept { return paths_; }

  void write_blocks(std::size_t count) {
    const std::size_t block = pfkv::kBlockSizeBytes;
    const int fd = ::open(paths_.data.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_DIRECT | O_CLOEXEC, 0644);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::ftruncate(fd, static_cast<off_t>(count * block)), 0);
    auto buffer = pfkv::AlignedBuffer::allocate(block);
    ASSERT_TRUE(buffer.ok());
    std::memset(buffer.value().bytes(), 0x5a, block);
    for (std::size_t i = 0; i < count; ++i) {
      std::memset(buffer.value().bytes(), static_cast<int>(0x10 + i), block);
      const std::uint64_t digest = pfkv::xxh64(buffer.value().bytes(), block);
      ASSERT_EQ(::pwrite(fd, buffer.value().bytes(), block, static_cast<off_t>(i * block)),
                static_cast<ssize_t>(block));
      manifest_.entries.push_back(pfkv::ManifestEntry{static_cast<BlockId>(i + 1),
                                                      static_cast<std::uint64_t>(i * block), digest, 1, 0});
    }
    ::fdatasync(fd);
    ::close(fd);
    manifest_.block_size_bytes = block;
    ASSERT_TRUE(manifest_.seal().ok());
    ASSERT_TRUE(manifest_.save(paths_.manifest).ok());
  }

  const pfkv::Manifest& manifest() const noexcept { return manifest_; }

 private:
  std::filesystem::path root_;
  pfkv::StorePaths paths_;
  pfkv::Manifest manifest_;
};

pfkv::BackendConfig uring_config(const pfkv::StorePaths& paths) {
  pfkv::BackendConfig config;
  config.kind = pfkv::BackendKind::IoUring;
  config.data_path = paths.data;
  config.manifest_path = paths.manifest;
  config.io_threads = 4;
  return config;
}

TEST(IoUringBackend, RestoresBlocksThroughThePoolOrReportsUnsupported) {
  TmpStore store;
  store.write_blocks(4);

  pfkv::IoUringBackend backend(uring_config(store.paths()));
  const pfkv::Error opened = backend.open();
  if (opened) {
    EXPECT_EQ(opened.code, Errc::unsupported) << "unexpected failure: " << opened.detail;
    GTEST_SKIP() << "built without liburing: " << opened.detail;
  }

  BlockPoolConfig pool_config;
  pool_config.slot_count = 4;
  BlockPool pool(pool_config, backend);

  for (BlockId id = 1; id <= 4; ++id) {
    auto pinned = pool.acquire(id);
    ASSERT_TRUE(pinned.ok()) << pinned.error().detail;
    const std::uint64_t digest = pfkv::xxh64(pinned.value().bytes(), pfkv::kBlockSizeBytes);
    EXPECT_EQ(digest, *backend.expected_digest(id)) << "digest mismatch for block " << id;
    pinned.value().reset();
  }
  backend.close();
}

TEST(IoUringBackend, MissingBlockIsAnExplicitError) {
  TmpStore store;
  store.write_blocks(2);

  pfkv::IoUringBackend backend(uring_config(store.paths()));
  const pfkv::Error opened = backend.open();
  if (opened) GTEST_SKIP() << "built without liburing: " << opened.detail;

  BlockPoolConfig pool_config;
  pool_config.slot_count = 2;
  BlockPool pool(pool_config, backend);
  auto pinned = pool.acquire(static_cast<BlockId>(99));
  ASSERT_FALSE(pinned.ok());
  EXPECT_EQ(pinned.error().code, Errc::not_found);
  backend.close();
}

} // namespace
