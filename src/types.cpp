// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — the vocabulary every other translation unit speaks: error category,
// enum spellings for logs, and the byte formatter used by reports.

#include "pfkv/types.hpp"

#include "pfkv/storage_backend.hpp" // BackendKind lives with the backend abstraction

#include <cstdio>
#include <string>
#include <system_error>

namespace pfkv {
namespace {

// Function-local static on purpose: a namespace-scope instance in this TU gives
// no guarantee that it exists before another TU's static initialiser calls
// make_error_code(), and a half-initialised category is a nasty way to fail.
class TaktKvCategory final : public std::error_category {
 public:
  [[nodiscard]] const char* name() const noexcept override { return "pfkv"; }

  [[nodiscard]] std::string message(int condition) const override {
    switch (static_cast<Errc>(condition)) {
      case Errc::ok:
        return "success";
      case Errc::invalid_argument:
        return "invalid argument";
      case Errc::invalid_configuration:
        return "invalid configuration";
      case Errc::not_found:
        return "not found";
      case Errc::short_read:
        return "short read";
      case Errc::checksum_mismatch:
        return "checksum mismatch";
      case Errc::io_error:
        return "i/o error";
      case Errc::unsupported_direct_io:
        return "O_DIRECT unsupported";
      case Errc::not_open:
        return "not open";
      case Errc::closed:
        return "closed";
      case Errc::timeout:
        return "timed out";
      case Errc::corrupted_manifest:
        return "corrupted manifest";
      case Errc::resource_exhausted:
        return "resource exhausted";
      case Errc::unsupported:
        return "unsupported";
      case Errc::replay_format_error:
        return "replay format error";
    }
    return "unknown pfkv error";
  }
};

const TaktKvCategory& pfkv_category_instance() noexcept {
  static const TaktKvCategory instance;
  return instance;
}

} // namespace

const std::error_category& pfkv_category() noexcept { return pfkv_category_instance(); }

std::error_code make_error_code(Errc e) noexcept {
  return std::error_code(static_cast<int>(e), pfkv_category());
}

std::string Error::to_string() const {
 // A success Error carrying only context (a caller that set detail before a
 // check passed) must not print a fake "<success> - ..." line, so the detail
 // stands alone in that case.
  if (!code) {
    return detail.empty() ? std::string{ "ok" } : detail;
  }
  std::string out = code.message();
  if (!detail.empty()) {
    out += " - ";
    out += detail;
  }
  return out;
}

Error& Error::with_errno(int err, std::string_view what) {
  if (!detail.empty()) {
    detail += "; ";
  }
  if (!what.empty()) {
    detail += what;
    detail += ": ";
  }
 // generic_category().message() uses the thread-safe strerror_r underneath,
 // while ::strerror() returns a shared static buffer; these paths run on the
 // I/O threads and must not scribble over each other's error text.
  detail += std::generic_category().message(err);
  detail += " (errno=";
  detail += std::to_string(err);
  detail += ")";
  return *this;
}

const char* to_string(BlockState state) noexcept {
  switch (state) {
    case BlockState::Free:
      return "Free";
    case BlockState::Loading:
      return "Loading";
    case BlockState::ResidentPinned:
      return "ResidentPinned";
    case BlockState::ResidentEvictable:
      return "ResidentEvictable";
    case BlockState::Evicting:
      return "Evicting";
  }
  return "Unknown";
}

const char* to_string(EvictionPolicy policy) noexcept {
  switch (policy) {
    case EvictionPolicy::Clock:
      return "Clock";
    case EvictionPolicy::Lru:
      return "Lru";
  }
  return "Unknown";
}

const char* to_string(BackendKind kind) noexcept {
  switch (kind) {
    case BackendKind::ODirect:
      return "ODirect";
    case BackendKind::IoUring:
      return "IoUring";
    case BackendKind::Buffered:
      return "Buffered";
  }
  return "Unknown";
}

std::string format_bytes(std::size_t bytes) {
  static constexpr const char* kUnits[4] = { "B", "KiB", "MiB", "GiB" };
  constexpr std::size_t kUnitCount = sizeof kUnits / sizeof kUnits[0];
  std::size_t unit = 0;
  std::size_t divisor = 1;
 // Scale on integer division rather than on a double comparison: otherwise a
 // value of 1023.99 KiB would round up to "1024.00 KiB" and look like MiB.
  while (unit + 1 < kUnitCount && bytes / divisor >= 1024) {
    divisor *= 1024;
    ++unit;
  }
  const double value = static_cast<double>(bytes) / static_cast<double>(divisor);
  char out[32];
  const int written = std::snprintf(out, sizeof out, "%.2f %s", value, kUnits[unit]);
  if (written <= 0) {
    return std::string{};
  }
  const std::size_t length =
      static_cast<std::size_t>(written) < sizeof out ? static_cast<std::size_t>(written) : sizeof out - 1;
  return std::string(out, length);
}

} // namespace pfkv
