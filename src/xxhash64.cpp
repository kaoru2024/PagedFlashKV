// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — XXH64, implemented from the published algorithm.
//
// Bit-exactness with the reference (and therefore with Python's xxhash module,
// which the test vectors are generated from) is a hard requirement: this digest
// is both the payload checksum and a BlockId derivation input. The tail/avalanche
// sequence lives in one shared helper so the one-shot and streaming entry points
// cannot drift apart.

#include "pfkv/xxhash64.hpp"

#include <cstring>

namespace pfkv {
namespace {

constexpr std::uint64_t rotl64(std::uint64_t x, int r) noexcept {
  return (x << r) | (x >> (64 - r));
}

constexpr std::uint64_t xxh_round(std::uint64_t acc, std::uint64_t input) noexcept {
  acc += input * kXxh64Prime2;
  acc = rotl64(acc, 31);
  acc *= kXxh64Prime1;
  return acc;
}

constexpr std::uint64_t xxh_merge_round(std::uint64_t acc, std::uint64_t value) noexcept {
  acc ^= xxh_round(0, value);
  acc = acc * kXxh64Prime1 + kXxh64Prime4;
  return acc;
}

// Explicit little-endian loads: the digest is defined on a byte stream, so the
// result must not depend on the host's byte order.
std::uint64_t read_le64(const std::uint8_t* p) noexcept {
  std::uint64_t value = 0;
  for (int i = 0; i < 8; ++i) {
    value |= static_cast<std::uint64_t>(p[i]) << (8 * i);
  }
  return value;
}

std::uint32_t read_le32(const std::uint8_t* p) noexcept {
  std::uint32_t value = 0;
  for (int i = 0; i < 4; ++i) {
    value |= static_cast<std::uint32_t>(p[i]) << (8 * i);
  }
  return value;
}

void consume_stripe(const std::uint8_t* p, std::uint64_t& v1, std::uint64_t& v2, std::uint64_t& v3,
                    std::uint64_t& v4) noexcept {
  v1 = xxh_round(v1, read_le64(p));
  v2 = xxh_round(v2, read_le64(p + 8));
  v3 = xxh_round(v3, read_le64(p + 16));
  v4 = xxh_round(v4, read_le64(p + 24));
}

std::uint64_t merge_stripes(std::uint64_t v1, std::uint64_t v2, std::uint64_t v3,
                            std::uint64_t v4) noexcept {
  std::uint64_t h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
  h64 = xxh_merge_round(h64, v1);
  h64 = xxh_merge_round(h64, v2);
  h64 = xxh_merge_round(h64, v3);
  h64 = xxh_merge_round(h64, v4);
  return h64;
}

// Tail consumption plus the final avalanche; shared by both entry points.
std::uint64_t finalize(std::uint64_t h64, const std::uint8_t* tail, std::size_t len) noexcept {
  std::size_t i = 0;
  while (len - i >= 8) {
    const std::uint64_t k1 = xxh_round(0, read_le64(tail + i));
    h64 ^= k1;
    h64 = rotl64(h64, 27) * kXxh64Prime1 + kXxh64Prime4;
    i += 8;
  }
  if (len - i >= 4) {
    h64 ^= static_cast<std::uint64_t>(read_le32(tail + i)) * kXxh64Prime1;
    h64 = rotl64(h64, 23) * kXxh64Prime2 + kXxh64Prime3;
    i += 4;
  }
  while (i < len) {
    h64 ^= static_cast<std::uint64_t>(tail[i]) * kXxh64Prime5;
    h64 = rotl64(h64, 11) * kXxh64Prime1;
    ++i;
  }
  h64 ^= h64 >> 33;
  h64 *= kXxh64Prime2;
  h64 ^= h64 >> 29;
  h64 *= kXxh64Prime3;
  h64 ^= h64 >> 32;
  return h64;
}

std::uint64_t xxh64_impl(const std::uint8_t* data, std::size_t len, std::uint64_t seed) noexcept {
  std::size_t offset = 0;
  std::uint64_t h64 = 0;
  if (len >= 32) {
    std::uint64_t v1 = seed + kXxh64Prime1 + kXxh64Prime2;
    std::uint64_t v2 = seed + kXxh64Prime2;
    std::uint64_t v3 = seed;
    std::uint64_t v4 = seed - kXxh64Prime1;
    while (len - offset >= 32) {
      consume_stripe(data + offset, v1, v2, v3, v4);
      offset += 32;
    }
    h64 = merge_stripes(v1, v2, v3, v4);
  } else {
    h64 = seed + kXxh64Prime5;
  }
  h64 += static_cast<std::uint64_t>(len);
 // A zero-length input never forms data + offset here: offset stays 0 and the
 // finaliser only walks the (empty) tail, so nullptr input with len == 0 is safe.
  return finalize(h64, data + offset, len - offset);
}

const std::uint8_t* byte_view(const void* p) noexcept { return static_cast<const std::uint8_t*>(p); }

} // namespace

std::uint64_t xxh64(const void* data, std::size_t len, std::uint64_t seed) noexcept {
  return xxh64_impl(byte_view(data), len, seed);
}

std::uint64_t xxh64(const std::byte* data, std::size_t len, std::uint64_t seed) noexcept {
  return xxh64_impl(byte_view(data), len, seed);
}

void Xxh64::reset(std::uint64_t seed) noexcept {
  seed_ = seed;
  v1_ = seed + kXxh64Prime1 + kXxh64Prime2;
  v2_ = seed + kXxh64Prime2;
  v3_ = seed;
  v4_ = seed - kXxh64Prime1;
  total_len_ = 0;
  buffered_ = 0;
  std::memset(buffer_, 0, sizeof buffer_);
}

void Xxh64::update(const void* data, std::size_t len) noexcept {
  if (len == 0) {
    return;
  }
  const std::uint8_t* in = byte_view(data);
  total_len_ += static_cast<std::uint64_t>(len);
  std::size_t consumed = 0;
  if (buffered_ > 0) {
    if (buffered_ + len < 32) {
      std::memcpy(buffer_ + buffered_, in, len);
      buffered_ += len;
      return;
    }
    const std::size_t fill = 32 - buffered_;
    std::memcpy(buffer_ + buffered_, in, fill);
    consume_stripe(byte_view(buffer_), v1_, v2_, v3_, v4_);
    consumed = fill;
    buffered_ = 0;
  }
  while (len - consumed >= 32) {
    consume_stripe(in + consumed, v1_, v2_, v3_, v4_);
    consumed += 32;
  }
  if (len > consumed) {
    std::memcpy(buffer_, in + consumed, len - consumed);
    buffered_ = len - consumed;
  }
}

std::uint64_t Xxh64::digest() const noexcept {
  std::uint64_t h64 = 0;
  if (total_len_ >= 32) {
    h64 = merge_stripes(v1_, v2_, v3_, v4_);
  } else {
    h64 = seed_ + kXxh64Prime5;
  }
  h64 += total_len_;
  const std::uint8_t* paused = byte_view(buffer_);
  return finalize(h64, paused, buffered_);
}

} // namespace pfkv
