// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — the frozen type contract: arithmetic anchors, AlignedBuffer, error model.
//
// The constants here are re-derived from the model description rather than copied
// from the header, so the "128 KiB per token / 4 GiB for 32K / 2 tokens per block"
// story in README section 1 stays machine-checked even if someone edits a constant.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "pfkv/storage_backend.hpp"
#include "pfkv/types.hpp"

namespace {

// Llama-3-8B-class GQA: 32 layers, 8 KV heads, head_dim 128, FP16, K and V stored.
constexpr std::size_t kAnchorLayers = 32;
constexpr std::size_t kAnchorKvHeads = 8;
constexpr std::size_t kAnchorHeadDim = 128;
constexpr std::size_t kAnchorElementBytes = 2;
constexpr std::size_t kAnchorContextTokens = 32u * 1024u;

static_assert(pfkv::llama3_8b::kKvBytesPerToken ==
                  kAnchorLayers * 2 * kAnchorKvHeads * kAnchorHeadDim * kAnchorElementBytes,
              "128 KiB per token, K and V both stored");
static_assert(pfkv::llama3_8b::kKvBytesPerToken == 128u * 1024u, "anchor: 128 KiB/token");
static_assert(pfkv::llama3_8b::kKvBytes32k == kAnchorContextTokens * 128u * 1024u,
              "anchor: 32K tokens of KV == 4 GiB");
static_assert(pfkv::llama3_8b::kKvBytes32k == 4ull * 1024ull * 1024ull * 1024ull,
              "anchor: 4 GiB");
static_assert(pfkv::llama3_8b::kTokensPerBlock == 2, "anchor: 2 tokens per 256 KiB block");
static_assert(pfkv::kBlockSizeBytes ==
                  pfkv::llama3_8b::kTokensPerBlock * pfkv::llama3_8b::kKvBytesPerToken,
              "a block must hold a whole number of anchor tokens");
static_assert(pfkv::kPageSizeBytes == 4096, "O_DIRECT granularity");
static_assert(pfkv::kBlockSizeBytes == 256u * 1024u, "256 KiB blocks");
static_assert(pfkv::kBlockSizeBytes / pfkv::kPageSizeBytes == 64, "64 pages per block");
static_assert(pfkv::kReservedBlockId == ~static_cast<pfkv::BlockId>(0),
              "the reserved id must never collide with a hash-derived id");

} // namespace

TEST(TypesContract, ArithmeticAnchors) {
  EXPECT_EQ(pfkv::llama3_8b::kKvBytesPerToken, 128u * 1024u);
  EXPECT_EQ(pfkv::llama3_8b::kKvBytes32k, 4ull * 1024ull * 1024ull * 1024ull);
  EXPECT_EQ(pfkv::llama3_8b::kTokensPerBlock, 2u);
  EXPECT_EQ(pfkv::kBlockSizeBytes, 256u * 1024u);
  EXPECT_EQ(pfkv::kPageSizeBytes, 4096u);
 // 2 tokens/block * 16384 blocks == the 32K-token context of the anchor model.
  EXPECT_EQ(pfkv::llama3_8b::kKvBytes32k / pfkv::kBlockSizeBytes, 16384u);
}

TEST(TypesContract, ErrorCodeCategoryRoundTrip) {
  constexpr pfkv::Errc kAllCodes[] = {
      pfkv::Errc::ok,
      pfkv::Errc::invalid_argument,
      pfkv::Errc::invalid_configuration,
      pfkv::Errc::not_found,
      pfkv::Errc::short_read,
      pfkv::Errc::checksum_mismatch,
      pfkv::Errc::io_error,
      pfkv::Errc::unsupported_direct_io,
      pfkv::Errc::not_open,
      pfkv::Errc::closed,
      pfkv::Errc::timeout,
      pfkv::Errc::corrupted_manifest,
      pfkv::Errc::resource_exhausted,
      pfkv::Errc::unsupported,
      pfkv::Errc::replay_format_error,
  };

  EXPECT_EQ(&pfkv::pfkv_category(), &pfkv::pfkv_category()) << "one category instance";
  EXPECT_FALSE(std::string(pfkv::pfkv_category().name()).empty());

  for (const pfkv::Errc code : kAllCodes) {
    const std::error_code by_call = pfkv::make_error_code(code);
    const std::error_code by_cast(code); // must work through is_error_code_enum
    EXPECT_EQ(by_call, by_cast) << "Errc " << static_cast<int>(code);
    EXPECT_EQ(by_call.value(), static_cast<int>(code));
    EXPECT_EQ(by_call.category(), pfkv::pfkv_category());
    EXPECT_FALSE(by_call.message().empty()) << "Errc " << static_cast<int>(code);
    EXPECT_EQ(static_cast<bool>(by_call), code != pfkv::Errc::ok);
  }

  EXPECT_EQ(pfkv::make_error_code(pfkv::Errc::ok).value(), 0);
  EXPECT_NE(pfkv::make_error_code(pfkv::Errc::not_found),
            pfkv::make_error_code(pfkv::Errc::corrupted_manifest));
}

TEST(TypesContract, ErrorWithErrnoText) {
  pfkv::Error empty;
  EXPECT_FALSE(static_cast<bool>(empty));
  EXPECT_TRUE(empty.detail.empty());

  pfkv::Error error(pfkv::Errc::io_error, "pread(blocks.dat)");
  EXPECT_TRUE(static_cast<bool>(error));
  EXPECT_EQ(error.code, pfkv::make_error_code(pfkv::Errc::io_error));

  error.with_errno(ENOENT, "pread(blocks.dat)");
 // Both the errno number and its strerror text must survive: a CI log that says
 // only "io_error" is not diagnosable.
  EXPECT_NE(error.detail.find("errno=2"), std::string::npos) << error.detail;
  EXPECT_NE(error.detail.find(std::strerror(ENOENT)), std::string::npos) << error.detail;
  EXPECT_NE(error.detail.find("pread(blocks.dat)"), std::string::npos) << error.detail;

  const std::string text = error.to_string();
  EXPECT_FALSE(text.empty());
  EXPECT_NE(text.find(std::strerror(ENOENT)), std::string::npos) << text;

  pfkv::Error ok_error(pfkv::Errc::ok);
  EXPECT_FALSE(static_cast<bool>(ok_error)) << "Errc::ok must be falsy";
  pfkv::Error from_code(std::make_error_code(std::errc::timed_out), "acquire_for");
  EXPECT_TRUE(static_cast<bool>(from_code));
  EXPECT_FALSE(from_code.to_string().empty());
}

TEST(TypesContract, AlignedBufferAllocationAndZero) {
  pfkv::Result<pfkv::AlignedBuffer> allocated =
      pfkv::AlignedBuffer::allocate(pfkv::kBlockSizeBytes);
  ASSERT_TRUE(allocated.ok()) << allocated.error().to_string();
  pfkv::AlignedBuffer buffer = std::move(allocated.value());

  EXPECT_FALSE(buffer.empty());
  ASSERT_NE(buffer.bytes(), nullptr);
  EXPECT_GE(buffer.size(), pfkv::kBlockSizeBytes);
  EXPECT_EQ(buffer.data(), buffer.bytes());
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(buffer.bytes()) % pfkv::kPageSizeBytes, 0u)
      << "O_DIRECT requires 4 KiB alignment";

  std::memset(buffer.bytes(), 0xAB, buffer.size());
  buffer.zero();
  std::size_t dirty = 0;
  for (std::size_t i = 0; i < buffer.size(); ++i) {
    if (buffer.bytes()[i] != std::byte{0}) {
      ++dirty;
    }
  }
  EXPECT_EQ(dirty, 0u) << "zero() must clear the whole allocation";

 // A larger alignment must be honoured for callers that stage to a device page.
  pfkv::Result<pfkv::AlignedBuffer> wide = pfkv::AlignedBuffer::allocate(4096, 8192);
  ASSERT_TRUE(wide.ok()) << wide.error().to_string();
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(wide.value().bytes()) % 8192, 0u);

 // The header requires a power of two >= alignof(max_align_t), so this is a
 // documented rejection rather than a silent best effort.
  EXPECT_FALSE(pfkv::AlignedBuffer::allocate(64, 1).ok());
  EXPECT_FALSE(pfkv::AlignedBuffer::allocate(64, 3).ok());

  pfkv::Result<pfkv::AlignedBuffer> zero_bytes = pfkv::AlignedBuffer::allocate(0);
  ASSERT_TRUE(zero_bytes.ok()) << zero_bytes.error().to_string();
  EXPECT_TRUE(zero_bytes.value().empty());
  EXPECT_EQ(zero_bytes.value().size(), 0u);
}

TEST(TypesContract, AlignedBufferMoveSemantics) {
  pfkv::AlignedBuffer buffer = pfkv::AlignedBuffer::allocate_or_die(pfkv::kBlockSizeBytes);
  std::byte* const original = buffer.bytes();
  const std::size_t original_size = buffer.size();

  pfkv::AlignedBuffer moved(std::move(buffer));
  EXPECT_EQ(moved.bytes(), original) << "a move must transfer ownership, not copy";
  EXPECT_EQ(moved.size(), original_size);
  EXPECT_TRUE(buffer.empty());
  EXPECT_EQ(buffer.size(), 0u);
  buffer.reset(); // a moved-from buffer must still tolerate reset()

  pfkv::AlignedBuffer target = pfkv::AlignedBuffer::allocate_or_die(8192);
  EXPECT_NE(target.bytes(), original);
  target = std::move(moved);
  EXPECT_EQ(target.bytes(), original);
  EXPECT_EQ(target.size(), original_size);
  EXPECT_TRUE(moved.empty());

  const std::byte* const before_reset = target.bytes();
  ASSERT_NE(before_reset, nullptr);
  target.reset();
  EXPECT_TRUE(target.empty());
  EXPECT_EQ(target.size(), 0u);
  EXPECT_EQ(target.bytes(), nullptr);
}

TEST(TypesContract, CeilDiv) {
  EXPECT_EQ(pfkv::ceil_div<std::size_t>(0, 4), 0u);
  EXPECT_EQ(pfkv::ceil_div<std::size_t>(1, 4), 1u);
  EXPECT_EQ(pfkv::ceil_div<std::size_t>(4, 4), 1u);
  EXPECT_EQ(pfkv::ceil_div<std::size_t>(5, 4), 2u);
  EXPECT_EQ(pfkv::ceil_div(pfkv::kBlockSizeBytes, pfkv::kPageSizeBytes), 64u);
}

TEST(TypesContract, FormatBytes) {
  const std::string kib = pfkv::format_bytes(std::size_t{256} * 1024);
  EXPECT_NE(kib.find("256"), std::string::npos) << kib;
  EXPECT_NE(kib.find("KiB"), std::string::npos) << kib;

  EXPECT_NE(pfkv::format_bytes(std::size_t{1} * 1024 * 1024).find("MiB"), std::string::npos);
  EXPECT_NE(pfkv::format_bytes(std::size_t{4} * 1024 * 1024 * 1024).find("GiB"),
            std::string::npos);

  EXPECT_FALSE(pfkv::format_bytes(0).empty()) << "zero bytes still needs a rendering";
  EXPECT_EQ(pfkv::format_bytes(std::size_t{1536}), pfkv::format_bytes(std::size_t{1536}));
  EXPECT_NE(pfkv::format_bytes(std::size_t{1024}), pfkv::format_bytes(std::size_t{2048}));
}

TEST(TypesContract, StateAndPolicyNamesAreDistinct) {
  constexpr pfkv::BlockState kStates[] = {
      pfkv::BlockState::Free, pfkv::BlockState::Loading, pfkv::BlockState::ResidentPinned,
      pfkv::BlockState::ResidentEvictable, pfkv::BlockState::Evicting};
  for (std::size_t i = 0; i < std::size(kStates); ++i) {
    const char* const name = pfkv::to_string(kStates[i]);
    ASSERT_NE(name, nullptr) << "state " << i << " has no name";
    EXPECT_FALSE(std::string(name).empty());
    for (std::size_t j = i + 1; j < std::size(kStates); ++j) {
      EXPECT_STRNE(name, pfkv::to_string(kStates[j])) << "states " << i << " and " << j;
    }
  }

  EXPECT_STRNE(pfkv::to_string(pfkv::EvictionPolicy::Clock),
               pfkv::to_string(pfkv::EvictionPolicy::Lru));
  EXPECT_STRNE(pfkv::to_string(pfkv::BackendKind::ODirect),
               pfkv::to_string(pfkv::BackendKind::Buffered));
}
