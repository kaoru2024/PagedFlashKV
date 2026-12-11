// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — aligned host memory for O_DIRECT staging and Tier-1 slots.
//
// Every buffer that a pread(O_DIRECT) touches must be 4096-byte aligned and an
// exact multiple of the page size; a misaligned pointer turns into EINVAL from
// the kernel (or, worse, a silent short transfer), which is why alignment is
// validated here instead of at the syscall.

#include "pfkv/types.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>

namespace pfkv {
namespace {

bool is_power_of_two(std::size_t value) noexcept { return value != 0 && (value & (value - 1)) == 0; }

} // namespace

AlignedBuffer::~AlignedBuffer() { std::free(p_); }

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept : p_(other.p_), size_(other.size_) {
  other.p_ = nullptr;
  other.size_ = 0;
}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
  if (this != &other) {
    std::free(p_);
    p_ = other.p_;
    size_ = other.size_;
    other.p_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

std::byte* AlignedBuffer::bytes() noexcept { return static_cast<std::byte*>(p_); }

const std::byte* AlignedBuffer::bytes() const noexcept { return static_cast<const std::byte*>(p_); }

void AlignedBuffer::reset() noexcept {
  std::free(p_);
  p_ = nullptr;
  size_ = 0;
}

Result<AlignedBuffer> AlignedBuffer::allocate(std::size_t bytes, std::size_t alignment) {
  if (!is_power_of_two(alignment) || alignment < alignof(std::max_align_t)) {
    return Error{ Errc::invalid_argument,
                  "alignment " + std::to_string(alignment) +
                      " must be a power of two and >= alignof(std::max_align_t) (" +
                      std::to_string(alignof(std::max_align_t)) + ")" };
  }
  if (bytes == 0) {
 // An empty buffer owns no memory; keeping p_ null makes move/destroy uniform
 // and keeps zero() a no-op.
    return AlignedBuffer{};
  }
  if (bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
    return Error{ Errc::resource_exhausted,
                  std::to_string(bytes) + " bytes at alignment " + std::to_string(alignment) +
                      " overflows size_t" };
  }
 // Round the request up so the whole aligned range lies inside the allocation;
 // glibc may otherwise hand back a block whose usable size stops short of the
 // aligned extent for large alignments.
  const std::size_t rounded = ceil_div(bytes, alignment) * alignment;
  void* p = nullptr;
  if (const int rc = ::posix_memalign(&p, alignment, rounded); rc != 0) {
    Error err{ Errc::resource_exhausted,
               "posix_memalign of " + std::to_string(bytes) + " bytes (alignment " +
                   std::to_string(alignment) + ", rounded allocation " + std::to_string(rounded) +
                   ") failed" };
    return err.with_errno(rc, "posix_memalign");
  }
  AlignedBuffer buffer;
  buffer.p_ = p;
  buffer.size_ = bytes; // the caller-visible size, not the rounded allocation
  return buffer;
}

AlignedBuffer AlignedBuffer::allocate_or_die(std::size_t bytes, std::size_t alignment) {
  Result<AlignedBuffer> result = allocate(bytes, alignment);
  if (!result.ok()) {
    std::fprintf(stderr, "pfkv: fatal: AlignedBuffer::allocate_or_die(%zu bytes, alignment %zu): %s\n",
                 bytes, alignment, result.error().to_string().c_str());
    std::fflush(stderr);
    std::abort();
  }
  return std::move(result).value();
}

} // namespace pfkv
