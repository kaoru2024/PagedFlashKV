// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — the manifest sidecar: byte-exact little-endian (de)serialisation.
//
// A wrong manifest entry does not fail loudly, it makes every benchmark read the
// wrong 256 KiB block and still report a healthy checksum-free timing, so the
// layout is written field by field. No struct is ever memcpy'd, no padding byte
// is ever assumed, and every rejection names the field and the byte offset that
// failed: a corrupted manifest must be diagnosable from a CI log alone.

#include "pfkv/storage_backend.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/types.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "pfkv/xxhash64.hpp"

namespace pfkv {
namespace {

constexpr std::uint8_t kMagic[8] = { 'T', 'A', 'K', 'T', 'K', 'V', 'M', '1' };

// Field offsets of the fixed header, in bytes from the start of the file.
constexpr std::size_t kOffMagic = 0;
constexpr std::size_t kOffVersion = 8;
constexpr std::size_t kOffBlockSize = 12;
constexpr std::size_t kOffEntryCount = 20;
constexpr std::size_t kOffHeaderDigest = 28;
constexpr std::size_t kHeaderBytes = 36;
constexpr std::size_t kEntryBytes = 32;
constexpr std::size_t kTrailerBytes = 8;

// The header digest covers exactly the bytes that precede it: magic(8) +
// version(4) + block_size(8) + entry_count(8) == 28. (The format comment in
// storage_backend.hpp says 32; the field list it prints sums to 28, and hashing
// the real prefix is what keeps the file free of unowned padding bytes.)
constexpr std::size_t kHeaderDigestCover = kOffHeaderDigest;

void store_u32(std::uint8_t* out, std::uint32_t value) noexcept {
  out[0] = static_cast<std::uint8_t>(value & 0xFFu);
  out[1] = static_cast<std::uint8_t>((value >> 8) & 0xFFu);
  out[2] = static_cast<std::uint8_t>((value >> 16) & 0xFFu);
  out[3] = static_cast<std::uint8_t>((value >> 24) & 0xFFu);
}

void store_u64(std::uint8_t* out, std::uint64_t value) noexcept {
  for (int i = 0; i < 8; ++i) {
    out[i] = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFu);
  }
}

std::uint32_t load_u32(const std::uint8_t* in) noexcept {
  std::uint32_t value = 0;
  for (int i = 0; i < 4; ++i) {
    value |= static_cast<std::uint32_t>(in[i]) << (8 * i);
  }
  return value;
}

std::uint64_t load_u64(const std::uint8_t* in) noexcept {
  std::uint64_t value = 0;
  for (int i = 0; i < 8; ++i) {
    value |= static_cast<std::uint64_t>(in[i]) << (8 * i);
  }
  return value;
}

std::string hex_u64(std::uint64_t value) {
  char buffer[19];
  const int written =
      std::snprintf(buffer, sizeof buffer, "0x%016llx", static_cast<unsigned long long>(value));
  if (written <= 0) {
    return std::string{ "0x?" };
  }
  const std::size_t length = static_cast<std::size_t>(written) < sizeof buffer
                                 ? static_cast<std::size_t>(written)
                                 : sizeof buffer - 1;
  return std::string(buffer, length);
}

std::string printable_magic(const std::uint8_t* in) {
  std::string out;
  out.reserve(8);
  for (std::size_t i = 0; i < 8; ++i) {
    const unsigned char c = static_cast<unsigned char>(in[i]);
    out.push_back(c >= 0x20u && c <= 0x7Eu ? static_cast<char>(c) : '.');
  }
  return out;
}

// Owns a file descriptor so that every early return below still closes it.
class Fd {
 public:
  explicit Fd(int handle) noexcept : fd_(handle) {}
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  ~Fd() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }

 private:
  int fd_;
};

// Empty error code means success; every failure carries errno and strerror.
Error read_whole_file(int fd, std::vector<std::uint8_t>& out) {
  out.clear();
  std::uint8_t chunk[64 * 1024];
  for (;;) {
    const ssize_t n = ::read(fd, chunk, sizeof chunk);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      Error err{ Errc::io_error, "manifest read failed" };
      return err.with_errno(errno, "read");
    }
    if (n == 0) {
      return Error{};
    }
    const std::size_t got = static_cast<std::size_t>(n);
    out.insert(out.end(), chunk, chunk + got);
  }
}

Error write_whole_file(int fd, const std::uint8_t* data, std::size_t len) {
  std::size_t written = 0;
  while (written < len) {
    const ssize_t n = ::write(fd, data + written, len - written);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      Error err{ Errc::io_error, "manifest write failed" };
      return err.with_errno(errno, "write");
    }
    if (n == 0) {
      return Error{ Errc::io_error, "manifest write returned 0 bytes with " +
                                        std::to_string(len - written) + " bytes left" };
    }
    written += static_cast<std::size_t>(n);
  }
  return Error{};
}

Error corrupted(std::string detail) {
  return Error{ Errc::corrupted_manifest, std::move(detail) };
}

} // namespace

Result<Manifest> Manifest::load(const std::filesystem::path& path) {
  const std::string path_text = path.string();
  const int fd = ::open(path_text.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    const int open_errno = errno;
    Error err = (open_errno == ENOENT || open_errno == ENOTDIR)
                    ? Error{ Errc::not_found, "manifest file does not exist: " + path_text }
                    : Error{ Errc::io_error, "manifest open failed: " + path_text };
    return err.with_errno(open_errno, "open");
  }
  const Fd guard(fd);

  std::vector<std::uint8_t> bytes;
  Error read_error = read_whole_file(fd, bytes);
  if (read_error) {
    read_error.detail += ": " + path_text;
    return read_error;
  }

  if (bytes.size() < kHeaderBytes) {
    return corrupted("manifest header truncated at offset 0: file is " +
                     std::to_string(bytes.size()) + " bytes, the fixed header needs " +
                     std::to_string(kHeaderBytes) + " bytes");
  }

  if (std::memcmp(bytes.data() + kOffMagic, kMagic, sizeof kMagic) != 0) {
    return corrupted("manifest field 'magic' at offset " + std::to_string(kOffMagic) +
                     ": expected 'TAKTKVM1', found '" + printable_magic(bytes.data() + kOffMagic) +
                     "'");
  }

  const std::uint32_t version = load_u32(bytes.data() + kOffVersion);
  if (version != kManifestVersion) {
    return corrupted("manifest field 'version' at offset " + std::to_string(kOffVersion) +
                     ": expected " + std::to_string(kManifestVersion) + ", found " +
                     std::to_string(version));
  }

  const std::uint64_t block_size = load_u64(bytes.data() + kOffBlockSize);
  if (block_size == 0 || block_size % kPageSizeBytes != 0) {
    return corrupted("manifest field 'block_size_bytes' at offset " +
                     std::to_string(kOffBlockSize) +
                     ": expected a non-zero multiple of the " +
                     std::to_string(kPageSizeBytes) + "-byte page size, found " +
                     std::to_string(block_size));
  }

  const std::uint64_t entry_count = load_u64(bytes.data() + kOffEntryCount);
 // Reject an entry_count that cannot possibly be backed by the file before it
 // is multiplied out, so a hostile 0xFFFF... count cannot overflow the size
 // arithmetic and look like a valid length.
  constexpr std::uint64_t kMaxCount =
      (std::numeric_limits<std::uint64_t>::max() - kHeaderBytes - kTrailerBytes) / kEntryBytes;
  if (entry_count > kMaxCount) {
    return corrupted("manifest field 'entry_count' at offset " +
                     std::to_string(kOffEntryCount) + ": " + std::to_string(entry_count) +
                     " entries exceed the addressable file size");
  }
  const std::size_t count = static_cast<std::size_t>(entry_count);
  const std::size_t expected_size = kHeaderBytes + count * kEntryBytes + kTrailerBytes;
  if (bytes.size() < expected_size) {
    return corrupted("manifest truncated at offset " + std::to_string(bytes.size()) + ": " +
                     std::to_string(count) + " entries (entry_count at offset " +
                     std::to_string(kOffEntryCount) + ") need " + std::to_string(expected_size) +
                     " bytes, file is " + std::to_string(bytes.size()) + " bytes");
  }
  if (bytes.size() > expected_size) {
    return corrupted("manifest has " + std::to_string(bytes.size() - expected_size) +
                     " unexpected trailing bytes after offset " +
                     std::to_string(expected_size) + " (entry_count at offset " +
                     std::to_string(kOffEntryCount) + " implies the file ends there)");
  }

  const std::uint64_t stored_header_digest = load_u64(bytes.data() + kOffHeaderDigest);
  const std::uint64_t computed_header_digest = xxh64(bytes.data(), kHeaderDigestCover, 0);
  if (stored_header_digest != computed_header_digest) {
    return corrupted("manifest field 'header_digest' at offset " +
                     std::to_string(kOffHeaderDigest) + ": XXH64 of the " +
                     std::to_string(kHeaderDigestCover) + " preceding header bytes is " +
                     hex_u64(computed_header_digest) + ", file says " +
                     hex_u64(stored_header_digest));
  }

  const std::uint8_t* entry_bytes = bytes.data() + kHeaderBytes;
  std::vector<ManifestEntry> parsed;
  parsed.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint8_t* record = entry_bytes + i * kEntryBytes;
    ManifestEntry entry;
    entry.id = load_u64(record);
    entry.offset_bytes = load_u64(record + 8);
    entry.digest = load_u64(record + 16);
    entry.flags = load_u32(record + 24);
    entry.reserved = load_u32(record + 28);
    parsed.push_back(entry);
  }

  const std::size_t trailer_offset = kHeaderBytes + count * kEntryBytes;
  const std::uint64_t stored_trailer_digest = load_u64(bytes.data() + trailer_offset);
  const std::uint64_t computed_trailer_digest = xxh64(entry_bytes, count * kEntryBytes, 0);
  if (stored_trailer_digest != computed_trailer_digest) {
    return corrupted("manifest field 'trailer_digest' at offset " +
                     std::to_string(trailer_offset) + ": XXH64 of the " +
                     std::to_string(count * kEntryBytes) + "-byte entry array is " +
                     hex_u64(computed_trailer_digest) + ", file says " +
                     hex_u64(stored_trailer_digest));
  }

  Manifest manifest;
  manifest.block_size_bytes = block_size;
  manifest.entries = std::move(parsed);
  return Result<Manifest>(std::move(manifest));
}

Result<void> Manifest::save(const std::filesystem::path& path) const {
  const std::size_t count = entries.size();
  if (count > (std::numeric_limits<std::size_t>::max() - kHeaderBytes - kTrailerBytes) / kEntryBytes) {
    return Error{ Errc::resource_exhausted,
                  "manifest with " + std::to_string(count) + " entries does not fit in memory" };
  }
  const std::size_t entry_bytes_size = count * kEntryBytes;
  const std::size_t trailer_offset = kHeaderBytes + entry_bytes_size;

 // Whole image first: a serialisation failure must never leave a temp file
 // half written, and the manifest is small enough that streaming buys nothing.
  std::vector<std::uint8_t> bytes(trailer_offset + kTrailerBytes, 0);
  std::memcpy(bytes.data() + kOffMagic, kMagic, sizeof kMagic);
  store_u32(bytes.data() + kOffVersion, kManifestVersion);
  store_u64(bytes.data() + kOffBlockSize, block_size_bytes);
  store_u64(bytes.data() + kOffEntryCount, static_cast<std::uint64_t>(count));
  store_u64(bytes.data() + kOffHeaderDigest, xxh64(bytes.data(), kHeaderDigestCover, 0));

  std::uint8_t* entry_bytes = bytes.data() + kHeaderBytes;
  for (std::size_t i = 0; i < count; ++i) {
    std::uint8_t* record = entry_bytes + i * kEntryBytes;
    store_u64(record, entries[i].id);
    store_u64(record + 8, entries[i].offset_bytes);
    store_u64(record + 16, entries[i].digest);
    store_u32(record + 24, entries[i].flags);
    store_u32(record + 28, entries[i].reserved);
  }
  store_u64(bytes.data() + trailer_offset, xxh64(entry_bytes, entry_bytes_size, 0));

  const std::string final_text = path.string();
  std::filesystem::path temp_path = path;
  temp_path += ".tmp";
  const std::string temp_text = temp_path.string();

  const int fd = ::open(temp_text.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
                        static_cast<::mode_t>(0644));
  if (fd < 0) {
    Error err{ Errc::io_error, "manifest temp file open failed: " + temp_text };
    return err.with_errno(errno, "open");
  }
  {
    const Fd guard(fd);
    Error write_error = write_whole_file(fd, bytes.data(), bytes.size());
    if (!write_error && ::fsync(fd) != 0) {
      write_error = Error{ Errc::io_error, "manifest fsync failed: " + temp_text };
      write_error.with_errno(errno, "fsync");
    }
    if (write_error) {
      ::unlink(temp_text.c_str());
      return write_error;
    }
  }

 // rename() is the commit point: readers either see the old manifest or the
 // complete new one, never a half-written file.
  if (::rename(temp_text.c_str(), final_text.c_str()) != 0) {
    const int rename_errno = errno;
    ::unlink(temp_text.c_str());
    Error err{ Errc::io_error, "manifest rename failed: " + temp_text + " -> " + final_text };
    return err.with_errno(rename_errno, "rename");
  }

 // Without the directory fsync the rename itself can be lost on a crash, which
 // silently reverts every entry the ingest tool just wrote.
  const std::filesystem::path directory =
      path.parent_path().empty() ? std::filesystem::path(".") : path.parent_path();
  const std::string directory_text = directory.string();
  const int directory_fd = ::open(directory_text.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (directory_fd < 0) {
    Error err{ Errc::io_error, "manifest directory open failed: " + directory_text };
    return err.with_errno(errno, "open");
  }
  const Fd directory_guard(directory_fd);
  if (::fsync(directory_fd) != 0) {
    Error err{ Errc::io_error, "manifest directory fsync failed: " + directory_text };
    return err.with_errno(errno, "fsync");
  }
  return Result<void>{};
}

Result<void> Manifest::seal() {
  if (block_size_bytes == 0 || block_size_bytes % kPageSizeBytes != 0) {
    return Error{ Errc::invalid_argument,
                  "seal: block_size_bytes=" + std::to_string(block_size_bytes) +
                      " must be a non-zero multiple of the " + std::to_string(kPageSizeBytes) +
                      "-byte page size" };
  }

  std::sort(entries.begin(), entries.end(), [](const ManifestEntry& lhs, const ManifestEntry& rhs) noexcept {
    return lhs.id < rhs.id;
  });

  for (std::size_t i = 0; i < entries.size(); ++i) {
    const ManifestEntry& entry = entries[i];
    if (entry.id == kReservedBlockId) {
      return Error{ Errc::invalid_argument,
                    "seal: entry at index " + std::to_string(i) +
                        " uses the reserved block id " + hex_u64(kReservedBlockId) };
    }
    if (i > 0 && entries[i - 1].id == entry.id) {
      return Error{ Errc::invalid_argument,
                    "seal: duplicate block id " + hex_u64(entry.id) + " at entry indexes " +
                        std::to_string(i - 1) + " and " + std::to_string(i) };
    }
    if (entry.offset_bytes % kPageSizeBytes != 0) {
      return Error{ Errc::invalid_argument,
                    "seal: entry id=" + hex_u64(entry.id) +
                        " has offset_bytes=" + std::to_string(entry.offset_bytes) +
                        ", which is not a multiple of the " + std::to_string(kPageSizeBytes) +
                        "-byte page size" };
    }
  }
  return Result<void>{};
}

const ManifestEntry* Manifest::find(BlockId id) const noexcept {
 // entries[] is sorted by id once sealed, so the lookup is O(log n) and does not
 // need to allocate on the miss path.
  const auto it = std::lower_bound(entries.begin(), entries.end(), id,
                                   [](const ManifestEntry& entry, BlockId sought) noexcept {
                                     return entry.id < sought;
                                   });
  if (it == entries.end() || it->id != id) {
    return nullptr;
  }
  return &*it;
}

} // namespace pfkv
