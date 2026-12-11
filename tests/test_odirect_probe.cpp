// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — invariant I5: O_DIRECT is fail-loud and the fixture skips explainably.
//
// Every test here first consults DirectIoEnvironment. On a host where O_DIRECT is
// impossible the suite skips with the probe matrix in the log, because "skipped"
// with no reason is indistinguishable from "not run".
#include <fcntl.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "support/test_support.hpp"
#include "pfkv/storage_backend.hpp"
#include "pfkv/types.hpp"
#include "pfkv/xxhash64.hpp"

namespace {

constexpr std::size_t kBlocks = 4; // 4 * 256 KiB == one O_DIRECT-friendly store

pfkv::BackendConfig make_config(const pfkv::test::StoreFixture& store,
                                  pfkv::BackendKind kind) {
  pfkv::BackendConfig config;
  config.kind = kind;
  config.data_path = store.data_path;
  config.manifest_path = store.manifest_path;
  config.io_threads = 2;
  config.use_manifest_offsets = true;
  return config;
}

class ODirectProbeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const pfkv::test::DirectIoEnvironment& environment =
        pfkv::test::DirectIoEnvironment::instance();
    if (!environment.supported()) {
      GTEST_SKIP() << environment.skip_reason();
    }

    scratch_ = pfkv::test::make_scratch_dir("odirect");
    pfkv::Result<pfkv::test::StoreFixture> created =
        pfkv::test::create_store(scratch_, kBlocks);
    ASSERT_TRUE(created.ok()) << created.error().to_string();
    store_ = created.value();
    config_ = make_config(store_, pfkv::BackendKind::ODirect);

    backend_ = std::make_unique<pfkv::ODirectThreadPoolBackend>(config_);
    const pfkv::Error open_error = backend_->open();
    ASSERT_FALSE(static_cast<bool>(open_error))
        << "the probe said O_DIRECT works here, so open() must not fail: "
        << open_error.to_string();
  }

  void TearDown() override {
    if (backend_) {
      backend_->close();
      backend_.reset();
    }
    std::error_code remove_error;
    if (!scratch_.empty()) {
      std::filesystem::remove_all(scratch_, remove_error);
    }
  }

  pfkv::test::StoreFixture store_{};
  pfkv::BackendConfig config_{};
  std::unique_ptr<pfkv::ODirectThreadPoolBackend> backend_;
  std::filesystem::path scratch_;
};

} // namespace

TEST_F(ODirectProbeTest, MetadataMatchesTheStore) {
  EXPECT_EQ(backend_->block_size(), pfkv::kBlockSizeBytes);
  EXPECT_EQ(backend_->block_count(), kBlocks);
  EXPECT_TRUE(backend_->is_open());
  EXPECT_EQ(backend_->kind(), pfkv::BackendKind::ODirect);
  EXPECT_GE(backend_->io_threads(), 1u);
  EXPECT_FALSE(backend_->describe().empty());

  for (pfkv::BlockId id = 0; id < static_cast<pfkv::BlockId>(kBlocks); ++id) {
    EXPECT_TRUE(backend_->has_block(id)) << "block " << id;
    EXPECT_TRUE(backend_->expected_digest(id).has_value()) << "block " << id;
  }
  const pfkv::BlockId unknown = static_cast<pfkv::BlockId>(kBlocks) + 4096;
  EXPECT_FALSE(backend_->has_block(unknown));
  EXPECT_FALSE(backend_->expected_digest(unknown).has_value());
}

TEST_F(ODirectProbeTest, ReadEveryBlockMatchesTheManifestDigest) {
  pfkv::AlignedBuffer buffer = pfkv::AlignedBuffer::allocate_or_die(store_.block_size);
  std::vector<std::uint64_t> digests;
  digests.reserve(kBlocks);

  for (pfkv::BlockId id = 0; id < static_cast<pfkv::BlockId>(kBlocks); ++id) {
    buffer.zero();
    const pfkv::Error error = backend_->read_sync(id, buffer.bytes(), buffer.size());
    ASSERT_FALSE(static_cast<bool>(error)) << "block " << id << ": " << error.to_string();

    const std::optional<std::uint64_t> expected = backend_->expected_digest(id);
    ASSERT_TRUE(expected.has_value()) << "block " << id;
    const std::uint64_t actual = pfkv::xxh64(buffer.bytes(), store_.block_size);
    EXPECT_EQ(actual, *expected) << "block " << id << " payload is not what the manifest names";
    digests.push_back(actual);

 // The payload stamps its own id in the first little-endian word, which is what
 // makes a hexdump of the store readable: check it to prove the read landed on
 // this block's offset instead of a shifted one that still hashed correctly.
    std::uint64_t stamped = 0;
    for (unsigned byte = 0; byte < 8; ++byte) {
      stamped |= static_cast<std::uint64_t>(std::to_integer<unsigned>(buffer.bytes()[byte]))
                 << (8u * byte);
    }
    EXPECT_EQ(stamped, id) << "block " << id << " did not land on its own offset";

 // A mostly-zero payload is compressible inside the SSD controller, and a
 // benchmark that measures inline compression says nothing about the device.
    std::size_t nonzero = 0;
    for (std::size_t i = 0; i < store_.block_size; ++i) {
      if (buffer.bytes()[i] != std::byte{0}) {
        ++nonzero;
      }
    }
    EXPECT_GT(nonzero, store_.block_size / 2)
        << "block " << id << " is compressible filler, not a usable benchmark input";
  }

 // Distinct blocks must have distinct payloads, so a shifted read would be caught
 // by the digest comparison above rather than passing on a repeated pattern.
  for (std::size_t i = 0; i < digests.size(); ++i) {
    for (std::size_t j = i + 1; j < digests.size(); ++j) {
      EXPECT_NE(digests[i], digests[j]) << "blocks " << i << " and " << j << " alias";
    }
  }

  const pfkv::IoStats stats = backend_->stats();
  EXPECT_EQ(stats.read_errors, 0u);
  EXPECT_GE(stats.reads_completed, static_cast<std::uint64_t>(kBlocks));
  EXPECT_GE(stats.reads_submitted, static_cast<std::uint64_t>(kBlocks));
  EXPECT_GE(stats.bytes_read, static_cast<std::uint64_t>(kBlocks) * store_.block_size);
}

TEST_F(ODirectProbeTest, MisalignedDestinationIsRejected) {
  pfkv::AlignedBuffer buffer =
      pfkv::AlignedBuffer::allocate_or_die(store_.block_size + pfkv::kPageSizeBytes);
  buffer.zero();

  std::byte* const misaligned = buffer.bytes() + 1;
  const pfkv::Error error = backend_->read_sync(0, misaligned, store_.block_size);
  EXPECT_EQ(error.code, pfkv::make_error_code(pfkv::Errc::invalid_argument))
      << "an unaligned destination must fail loudly, not be silently bounced: "
      << error.to_string();

 // A rejection at submit time must not run the completion, so the buffer stays as
 // it was: zero.
  for (std::size_t i = 0; i < store_.block_size; ++i) {
    ASSERT_EQ(misaligned[i], std::byte{0}) << "rejected read wrote at offset " << i;
  }

  const pfkv::Error short_length = backend_->read_sync(0, buffer.bytes(), store_.block_size - 1);
  EXPECT_TRUE(static_cast<bool>(short_length))
      << "len < block_size must be rejected, not read past the end of the buffer";
}

TEST_F(ODirectProbeTest, UnknownBlockIsNotFound) {
  pfkv::AlignedBuffer buffer = pfkv::AlignedBuffer::allocate_or_die(store_.block_size);
  const pfkv::BlockId unknown = 0x5EED1234ull;
  const pfkv::Error error = backend_->read_sync(unknown, buffer.bytes(), buffer.size());
  EXPECT_EQ(error.code, pfkv::make_error_code(pfkv::Errc::not_found)) << error.to_string();
}

TEST_F(ODirectProbeTest, BrokenManifestIsRejected) {
 // A truncated manifest is not a store: half a header must not be parsed as one.
  pfkv::Result<pfkv::test::StoreFixture> truncated =
      pfkv::test::create_store(scratch_, 2);
  ASSERT_TRUE(truncated.ok()) << truncated.error().to_string();
  std::error_code resize_error;
  std::filesystem::resize_file(truncated.value().manifest_path, 16, resize_error);
  ASSERT_FALSE(resize_error) << resize_error.message();
  {
    pfkv::ODirectThreadPoolBackend broken(
        make_config(truncated.value(), pfkv::BackendKind::ODirect));
    const pfkv::Error error = broken.open();
    EXPECT_EQ(error.code, pfkv::make_error_code(pfkv::Errc::corrupted_manifest))
        << error.to_string();
    EXPECT_FALSE(broken.is_open()) << "a failed open must not leave the backend usable";
  }

 // A store written by a different tool must be rejected on its magic, not read.
  pfkv::Result<pfkv::test::StoreFixture> wrong_magic = pfkv::test::create_store(scratch_, 2);
  ASSERT_TRUE(wrong_magic.ok()) << wrong_magic.error().to_string();
  const int fd = ::open(wrong_magic.value().manifest_path.c_str(), O_WRONLY);
  ASSERT_GE(fd, 0);
  const char foreign_magic[8] = {'N', 'O', 'T', 'T', 'A', 'K', 'T', 'V'};
  const ssize_t written = ::pwrite(fd, foreign_magic, sizeof(foreign_magic), 0);
  EXPECT_EQ(written, static_cast<ssize_t>(sizeof(foreign_magic)));
  ASSERT_EQ(::close(fd), 0);
  {
    pfkv::ODirectThreadPoolBackend broken(
        make_config(wrong_magic.value(), pfkv::BackendKind::ODirect));
    const pfkv::Error error = broken.open();
    EXPECT_EQ(error.code, pfkv::make_error_code(pfkv::Errc::corrupted_manifest))
        << error.to_string();
  }
}

TEST_F(ODirectProbeTest, BufferedBackendReturnsIdenticalBytes) {
  pfkv::BackendConfig buffered_config = make_config(store_, pfkv::BackendKind::Buffered);
  pfkv::BufferedThreadPoolBackend buffered(buffered_config);
  const pfkv::Error open_error = buffered.open();
  ASSERT_FALSE(static_cast<bool>(open_error)) << open_error.to_string();
  EXPECT_EQ(buffered.kind(), pfkv::BackendKind::Buffered);
  EXPECT_TRUE(buffered.is_open());

  pfkv::AlignedBuffer direct = pfkv::AlignedBuffer::allocate_or_die(store_.block_size);
  pfkv::AlignedBuffer baseline = pfkv::AlignedBuffer::allocate_or_die(store_.block_size);
  for (pfkv::BlockId id = 0; id < static_cast<pfkv::BlockId>(store_.blocks); ++id) {
    direct.zero();
    baseline.zero();
    const pfkv::Error direct_error = backend_->read_sync(id, direct.bytes(), direct.size());
    ASSERT_FALSE(static_cast<bool>(direct_error)) << direct_error.to_string();
    const pfkv::Error buffered_error = buffered.read_sync(id, baseline.bytes(), baseline.size());
    ASSERT_FALSE(static_cast<bool>(buffered_error)) << buffered_error.to_string();
    ASSERT_EQ(std::memcmp(direct.bytes(), baseline.bytes(), store_.block_size), 0)
        << "block " << id << ": the buffered path returned different bytes";
    const std::optional<std::uint64_t> expected = backend_->expected_digest(id);
    ASSERT_TRUE(expected.has_value()) << "block " << id;
    EXPECT_EQ(pfkv::xxh64(baseline.bytes(), store_.block_size), *expected) << "block " << id;
  }
  buffered.close();
}
