// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — byte-level constants, error model, aligned memory, arithmetic anchors.
//
// This header is intentionally dependency-free (only the C++20 standard library) and
// is the vocabulary every other translation unit speaks. Changing anything here is a
// contract change is a breaking change for every consumer of this header.
#pragma once

#ifndef PFKV_ENABLE_CUDA
#define PFKV_ENABLE_CUDA 0 // set by CMake: PFKV_ENABLE_CUDA=ON
#endif
#ifndef PFKV_ENABLE_TEST_HOOKS
#define PFKV_ENABLE_TEST_HOOKS 0 // set by CMake: PFKV_ENABLE_TEST_HOOKS=ON (test builds only)
#endif
#ifndef PFKV_ENABLE_TENSORRT
#define PFKV_ENABLE_TENSORRT 0 // set by CMake: PFKV_ENABLE_TENSORRT=ON (Phase 3 module)
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>

namespace pfkv {

// ---------------------------------------------------------------------------
// Physical sizing constants. These are compile-time frozen on
// purpose: a 256 KiB block is 64 * 4 KiB physical pages, which is what makes
// both O_DIRECT and Linux page-cache accounting behave predictably.
// ---------------------------------------------------------------------------
inline constexpr std::size_t kPageSizeBytes  = 4096; // Linux PAGE_SIZE / O_DIRECT granularity
inline constexpr std::size_t kBlockSizeBytes = 256u * 1024u; // 256 KiB == 64 pages

static_assert(kBlockSizeBytes % kPageSizeBytes == 0,
              "block size must be an integer multiple of the 4 KiB page size");
static_assert((kBlockSizeBytes & (kBlockSizeBytes - 1)) == 0,
              "block size must be a power of two so slot indexing stays a shift");

// A logical KV cache block key. In the Mooncake replay path this is the
// XXHash64 of the prompt-chunk key; in the synthetic path it is generated.
using BlockId = std::uint64_t;

// Reserved: never a valid manifest entry. pfkv_ingest refuses to emit it.
inline constexpr BlockId kReservedBlockId = ~static_cast<BlockId>(0);

// ---------------------------------------------------------------------------
// Arithmetic anchors (README section 1). Kept as constexpr so the back-of-the-
// envelope claims in the README are machine-checked rather than asserted in
// prose: if someone edits a constant and the story stops holding, the build
// breaks. Anchor: Llama-3-8B-class GQA, 32 layers / 8 KV heads / head_dim 128 /
// FP16, K and V both stored.
// ---------------------------------------------------------------------------
namespace llama3_8b {
inline constexpr std::size_t kLayers           = 32;
inline constexpr std::size_t kKvHeads          = 8;
inline constexpr std::size_t kHeadDim          = 128;
inline constexpr std::size_t kBytesPerElement  = 2; // FP16 / BF16

// 32 * 2 * 8 * 128 * 2 == 131072 bytes == 128 KiB per token.
inline constexpr std::size_t kKvBytesPerToken  = kLayers * 2 * kKvHeads * kHeadDim * kBytesPerElement;
// 32768 tokens == 4 GiB.
inline constexpr std::size_t kKvBytes32k       = kKvBytesPerToken * (32u * 1024u);
// One 256 KiB block therefore holds exactly two tokens of this anchor model.
inline constexpr std::size_t kTokensPerBlock   = kBlockSizeBytes / kKvBytesPerToken;

static_assert(kKvBytesPerToken == 128u * 1024u, "anchor: 128 KiB of KV per token");
static_assert(kKvBytes32k == 4ull * 1024ull * 1024ull * 1024ull, "anchor: 4 GiB for 32K context");
static_assert(kTokensPerBlock == 2, "anchor: one 256 KiB block == two tokens");
} // namespace llama3_8b

// ---------------------------------------------------------------------------
// Error model. Every fallible PagedFlashKV operation reports through std::error_code
// plus a free-form detail string; no operation signals failure with a bare
// bool, an exception, or errno alone. "Fail loud, fail once" ():
// a caller that ignores the error must still see it in the pool statistics.
// ---------------------------------------------------------------------------
enum class Errc : int {
  ok = 0,
  invalid_argument = 1,
  invalid_configuration = 2,
  not_found = 3, // manifest has no entry for the requested BlockId
  short_read = 4, // pread returned fewer bytes than the block size
  checksum_mismatch = 5, // XXHash64 of the payload does not match the manifest
  io_error = 6, // pread/open/close failed, detail carries errno + strerror
  unsupported_direct_io = 7, // O_DIRECT is impossible here; NEVER silently downgraded
  not_open = 8,
  closed = 9,
  timeout = 10, // acquire_for() deadline expired while waiting
  corrupted_manifest = 11,
  resource_exhausted = 12,
  unsupported = 13,
  replay_format_error = 14,
};

const std::error_category& pfkv_category() noexcept;
std::error_code make_error_code(Errc e) noexcept;

// Rich error: the error_code is the machine-readable contract, detail is for
// humans (stderr, the logs, CI logs).
struct Error {
  std::error_code code{};
  std::string detail{};

  Error() = default;
  Error(std::error_code c, std::string d = {}) : code(c), detail(std::move(d)) {}
  Error(Errc e, std::string d = {}) : code(make_error_code(e)), detail(std::move(d)) {}

  explicit operator bool() const noexcept { return static_cast<bool>(code); }
  [[nodiscard]] std::string to_string() const;

 // Append ": <strerror(errno)> (errno=N)" to the detail. Used by every POSIX
 // call site so logs never lose the syscall-level cause.
  Error& with_errno(int err, std::string_view what);
};

// Minimal expected-like carrier (C++20 has no std::expected; C++23 is out of
// scope). Move-only payloads such as PinnedBlock rely on it.
template <class T>
class Result {
 public:
  Result(T value) : storage_(std::in_place_index<0>, std::move(value)) {}
  Result(Error error) : storage_(std::in_place_index<1>, std::move(error)) {}

  [[nodiscard]] bool ok() const noexcept { return storage_.index() == 0; }
  explicit operator bool() const noexcept { return ok(); }

  T& value() & { return std::get<0>(storage_); }
  const T& value() const& { return std::get<0>(storage_); }
  T&& value() && { return std::get<0>(std::move(storage_)); }

  Error& error() & { return std::get<1>(storage_); }
  const Error& error() const& { return std::get<1>(storage_); }

 private:
  std::variant<T, Error> storage_;
};

template <>
class Result<void> {
 public:
  Result() = default;
  Result(Error error) : error_(std::move(error)) {}

  [[nodiscard]] bool ok() const noexcept { return !static_cast<bool>(error_.code); }
  explicit operator bool() const noexcept { return ok(); }
  const Error& error() const& noexcept { return error_; }
  Error& error() & noexcept { return error_; }

 private:
  Error error_{};
};

// ---------------------------------------------------------------------------
// Block slot state machine. Vocabulary is frozen; the legal
// transition set is enforced in src/block_pool.cpp and asserted by tests.
//
//  FREE --(miss, first requester)--> LOADING --(ok + checksum ok)--> RESIDENT_EVICTABLE
//  LOADING --(io error / short read / checksum)--> FREE            (all waiters woken with Error)
//  RESIDENT_EVICTABLE --(acquire)--> RESIDENT_PINNED   (pin)
//  RESIDENT_PINNED --(unpin, ref==0)--> RESIDENT_EVICTABLE
//  RESIDENT_EVICTABLE --(victim selected)--> EVICTING --> FREE      (tombstone window)
// ---------------------------------------------------------------------------
enum class BlockState : std::uint8_t {
  Free = 0,
  Loading = 1,
  ResidentPinned = 2,
  ResidentEvictable = 3,
  Evicting = 4,
};

const char* to_string(BlockState state) noexcept;

// Victim selection policy. Clock is the default: it survives the "one hot block
// pinned forever" pattern without the LRU list splice cost on every pin.
enum class EvictionPolicy : std::uint8_t {
  Clock = 0,
  Lru = 1,
};

const char* to_string(EvictionPolicy policy) noexcept;

// ---------------------------------------------------------------------------
// Aligned host memory. Tier-1 (Host RAM block pool) and every O_DIRECT staging
// buffer must be 4096-byte aligned; benchmark buffers too, otherwise a buffered
// vs O_DIRECT comparison silently measures memcpy instead of the device.
// ---------------------------------------------------------------------------
class AlignedBuffer {
 public:
  AlignedBuffer() = default;
  ~AlignedBuffer();

  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;
  AlignedBuffer(AlignedBuffer&& other) noexcept;
  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept;

 // Over-allocates to the next multiple of alignment; alignment must be a power
 // of two and >= alignof(std::max_align_t).
  static Result<AlignedBuffer> allocate(std::size_t bytes, std::size_t alignment = kPageSizeBytes);
 // Same, but aborts on failure. Only for fixtures that cannot propagate errors.
  static AlignedBuffer allocate_or_die(std::size_t bytes, std::size_t alignment = kPageSizeBytes);

  [[nodiscard]] std::byte* bytes() noexcept;
  [[nodiscard]] const std::byte* bytes() const noexcept;
  [[nodiscard]] void* data() noexcept { return bytes(); }
  [[nodiscard]] const void* data() const noexcept { return bytes(); }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  void reset() noexcept;

 // Zero the buffer. Used by pfkv_ingest and by tests that need a known state.
  void zero() noexcept { if (p_) std::memset(p_, 0, size_); }

 private:
  void* p_ = nullptr;
  std::size_t size_ = 0;
};

// Human-readable helper for benchmark/report output, e.g. "256.00 KiB".
std::string format_bytes(std::size_t bytes);
// Ceiling division that keeps the expression readable at call sites.
template <class T>
constexpr T ceil_div(T a, T b) noexcept { return (a + b - 1) / b; }

} // namespace pfkv

// Enables implicit conversion Errc -> std::error_code (needed so Error's
// std::error_code member can be initialised directly from an enumerator).
namespace std {
template <>
struct is_error_code_enum<pfkv::Errc> : true_type {};
} // namespace std
