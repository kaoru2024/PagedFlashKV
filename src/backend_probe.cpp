// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — O_DIRECT capability probe.
//
// The probe is the single source of truth for "can
// this machine host the store": the test fixture, pfkv_ingest and experiment 1
// all route through it. It never guesses — a candidate passes only when a 256 KiB
// aligned write, fdatasync and read-back actually succeed — and every failure
// keeps its errno so that a skipped suite stays explainable instead of silent.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "pfkv/storage_backend.hpp"
#include "pfkv/types.hpp"

namespace pfkv {
namespace {

// The probe runs before any test can report progress and before the ingest tool can
// fail loudly. An unbounded retry (signal storm, hostile mount, stale temp file)
// would hang the suite instead of failing it, so every loop below has a fixed
// budget.
constexpr int kMaxEintrRetries = 8;
constexpr int kMaxNameAttempts = 8;

std::string strerror_text(int error_number) {
  return std::generic_category().message(error_number);
}

std::string align_field(std::size_t alignment) {
  return alignment == 0 ? std::string("unknown") : std::to_string(alignment);
}

struct DioAlignInfo {
  std::size_t mem_align = 0; // 0 => unknown
  std::size_t offset_align = 0; // 0 => unknown
};

#if defined(STATX_DIOALIGN)
// STATX_DIOALIGN can arrive with a newer <linux/stat.h> while the libc copy of
// struct statx predates the fields, so ask the compiler whether both halves are
// new enough instead of assuming the two headers were upgraded together. The query
// has to live in a template: inside a plain function the discarded branch of an
// if-constexpr is still fully type-checked, so the field names would not compile.
template <class Statx>
concept WithDioAlignFields = requires(const Statx& buffer) {
  buffer.stx_dio_mem_align;
  buffer.stx_dio_offset_align;
};

template <class Statx>
DioAlignInfo query_dio_align_impl(const std::filesystem::path& dir) noexcept {
  DioAlignInfo info;
  if constexpr (WithDioAlignFields<Statx>) {
    Statx buffer{};
    if (::statx(AT_FDCWD, dir.c_str(), AT_STATX_SYNC_AS_STAT, STATX_DIOALIGN, &buffer) == 0) {
      constexpr unsigned kDioAlignMask = static_cast<unsigned>(STATX_DIOALIGN);
      if ((buffer.stx_mask & kDioAlignMask) != 0u) {
        info.mem_align = static_cast<std::size_t>(buffer.stx_dio_mem_align);
        info.offset_align = static_cast<std::size_t>(buffer.stx_dio_offset_align);
      }
    }
  }
  return info;
}
#endif

DioAlignInfo query_dio_align([[maybe_unused]] const std::filesystem::path& dir) noexcept {
#if defined(STATX_DIOALIGN)
 // 0 means "unknown" on every path: an old kernel without the mask bit, a libc
 // struct without the fields, or a statx() call that failed outright.
  return query_dio_align_impl<struct statx>(dir);
#else
  return DioAlignInfo{};
#endif
}

struct CandidateVerdict {
  bool ok = false;
  int error_number = 0;
  std::string detail;
  std::size_t mem_align = 0;
  std::size_t offset_align = 0;
};

// Exercises one candidate directory end to end: create, aligned write, fdatasync,
// read-back, compare, unlink. Anything less would accept a filesystem that opens
// with O_DIRECT but fails on the first transfer.
CandidateVerdict probe_candidate(const std::filesystem::path& dir, std::size_t candidate_index) {
  CandidateVerdict verdict;
  std::filesystem::path temp_path;
  int fd = -1;
  int create_errno = 0;
  const std::string stem = "pfkv-dio-probe-" + std::to_string(::getpid());

 // O_EXCL rather than mkstemp(3): the file has to be created *with* O_DIRECT, and
 // mkstemp hands back a buffered descriptor. The name carries the pid, so the
 // bounded attempt loop only ever absorbs a leftover file from a crashed run.
  for (int attempt = 0; attempt < kMaxNameAttempts; ++attempt) {
    temp_path = dir / (stem + "-" + std::to_string(attempt) + ".tmp");
    fd = ::open(temp_path.c_str(), O_RDWR | O_CLOEXEC | O_CREAT | O_EXCL | O_DIRECT,
                static_cast<mode_t>(0600));
    if (fd >= 0) break;
    create_errno = errno;
    if (create_errno != EEXIST) break;
  }

  auto cleanup = [&]() noexcept {
    if (fd >= 0) {
      static_cast<void>(::close(fd));
      fd = -1;
    }
    if (!temp_path.empty()) {
      static_cast<void>(::unlink(temp_path.c_str()));
      temp_path.clear();
    }
  };
  auto fail = [&](const std::string& what, int error_number) {
    cleanup();
    CandidateVerdict bad;
    bad.error_number = error_number;
    bad.detail = error_number == 0 ? what : what + ": " + strerror_text(error_number);
    return bad;
  };

  if (fd < 0) {
    const int reason = create_errno;
    temp_path.clear(); // the path exists but was never ours: do not unlink it
    return fail("open(O_RDWR|O_CREAT|O_EXCL|O_DIRECT)", reason);
  }

  Result<AlignedBuffer> write_buffer = AlignedBuffer::allocate(kBlockSizeBytes);
  if (!write_buffer.ok()) {
    return fail("AlignedBuffer::allocate for the payload failed: " + write_buffer.error().detail,
                0);
  }
  Result<AlignedBuffer> read_buffer = AlignedBuffer::allocate(kBlockSizeBytes);
  if (!read_buffer.ok()) {
    return fail("AlignedBuffer::allocate for the read-back failed: " + read_buffer.error().detail,
                0);
  }

 // The payload depends on the candidate index, so a stale file from an earlier run
 // fails the comparison instead of passing by accident.
  std::byte* payload = write_buffer.value().bytes();
  std::uint64_t state = 0x9e3779b97f4a7c15ull ^ static_cast<std::uint64_t>(candidate_index + 1u);
  for (std::size_t i = 0; i < kBlockSizeBytes; ++i) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    payload[i] = static_cast<std::byte>((state >> 33) & 0xffu);
  }

  std::size_t written = 0;
  int retries = 0;
  while (written < kBlockSizeBytes) {
    const ssize_t n =
        ::pwrite(fd, payload + written, kBlockSizeBytes - written, static_cast<off_t>(written));
    if (n > 0) {
      written += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR && retries < kMaxEintrRetries) {
      ++retries;
      continue;
    }
    return fail("pwrite(offset=" + std::to_string(written) + ")", n < 0 ? errno : EIO);
  }

  for (int attempt = 0;; ++attempt) {
    if (::fdatasync(fd) == 0) break;
    const int sync_errno = errno;
    if (sync_errno == EINTR && attempt < kMaxEintrRetries) continue;
    return fail("fdatasync", sync_errno);
  }

  std::byte* readback = read_buffer.value().bytes();
  std::size_t consumed = 0;
  retries = 0;
  while (consumed < kBlockSizeBytes) {
    const ssize_t n =
        ::pread(fd, readback + consumed, kBlockSizeBytes - consumed, static_cast<off_t>(consumed));
    if (n > 0) {
      consumed += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR && retries < kMaxEintrRetries) {
      ++retries;
      continue;
    }
    return fail("pread(offset=" + std::to_string(consumed) + ")", n < 0 ? errno : EIO);
  }

  if (std::memcmp(payload, readback, kBlockSizeBytes) != 0) {
    return fail("read-back mismatch after O_DIRECT write + fdatasync", 0);
  }

  const DioAlignInfo align = query_dio_align(dir);

  static_cast<void>(::close(fd));
  fd = -1;
  const int unlink_errno = ::unlink(temp_path.c_str()) == 0 ? 0 : errno;
  temp_path.clear();
  if (unlink_errno != 0) {
 // A directory that cannot drop the probe file would leak 256 KiB per run and
 // is not usable as a scratch store either.
    return fail("unlink of the probe file", unlink_errno);
  }

  verdict.ok = true;
  verdict.mem_align = align.mem_align;
  verdict.offset_align = align.offset_align;
  verdict.detail =
      "write, fdatasync and read-back of " + format_bytes(kBlockSizeBytes) + " verified";
  return verdict;
}

} // namespace

std::vector<std::filesystem::path> direct_io_probe_candidates() {
  std::vector<std::filesystem::path> candidates;
  std::vector<std::filesystem::path> keys;
  auto add = [&candidates, &keys](const std::filesystem::path& raw) {
    if (raw.empty()) return;
    std::error_code error;
    if (!std::filesystem::is_directory(raw, error) || error) return;
 // Compare on the resolved path so that $PFKV_TEST_DIR=/tmp/../tmp does not
 // probe the same filesystem twice, but hand back the caller's own spelling:
 // callers print these paths and may compare them with what they set.
    std::error_code resolve_error;
    std::filesystem::path key = std::filesystem::weakly_canonical(raw, resolve_error);
    if (resolve_error) key = raw;
    for (const std::filesystem::path& seen : keys) {
      if (seen == key) return;
    }
    keys.push_back(std::move(key));
    candidates.push_back(raw);
  };

  if (const char* env = std::getenv("PFKV_TEST_DIR"); env != nullptr && env[0] != '\0') add(env);
  if (const char* env = std::getenv("RUNNER_TEMP"); env != nullptr && env[0] != '\0') add(env);
  add("/home/runner");
  add("/var/tmp");
  add("/tmp");
  return candidates;
}

DirectIoProbe probe_direct_io(const std::vector<std::filesystem::path>& candidates) {
  DirectIoProbe probe;
  probe.matrix.reserve(candidates.size() * 96u);
  int first_errno = 0;
  std::string first_failure;

  for (std::size_t index = 0; index < candidates.size(); ++index) {
    const CandidateVerdict verdict = probe_candidate(candidates[index], index);
    if (verdict.ok) {
      if (!probe.supported) {
        probe.supported = true;
        probe.dir = candidates[index];
        probe.mem_align = verdict.mem_align;
        probe.offset_align = verdict.offset_align;
        probe.detail = "O_DIRECT usable in \"" + candidates[index].string() + "\" (" +
                       verdict.detail + ")";
      }
    } else if (first_failure.empty()) {
      first_errno = verdict.error_number;
      first_failure = candidates[index].string() + ": " + verdict.detail + " (errno=" +
                      std::to_string(first_errno) + ")";
    }

 // Exactly one line per candidate: path, verdict, errno. GTEST_SKIP output and
 // CI logs are compared by eye, so the failing syscall and its errno are on the
 // same line as the directory they belong to.
    std::string line = "  " + candidates[index].string() + ": " + (verdict.ok ? "OK" : "FAIL");
    line += " errno=" + std::to_string(verdict.error_number);
    if (verdict.ok) {
      line += " mem_align=" + align_field(verdict.mem_align);
      line += " offset_align=" + align_field(verdict.offset_align);
    } else {
      line += " (" + verdict.detail + ")";
    }
    probe.matrix += line;
    probe.matrix += '\n';
  }

  if (!probe.supported) {
    if (candidates.empty()) {
      probe.errnum = ENOENT;
      probe.detail =
          "no candidate directory exists (PFKV_TEST_DIR/RUNNER_TEMP unset and /home/runner, "
          "/var/tmp, /tmp unavailable)";
    } else {
      probe.errnum = first_errno;
      probe.detail = "O_DIRECT unusable in all " + std::to_string(candidates.size()) +
                     " candidate(s); first failure: " + first_failure;
    }
  }
  return probe;
}

DirectIoProbe probe_direct_io_default() { return probe_direct_io(direct_io_probe_candidates()); }

std::string DirectIoProbe::summary() const {
  std::string out;
  out.reserve(160);
  out += supported ? "O_DIRECT supported" : "O_DIRECT unsupported";
  out += " (dir=";
  if (dir.empty()) {
    out += "<none>";
  } else {
    out += dir.string();
  }
  out += ", mem_align=";
  out += align_field(mem_align);
  out += ", offset_align=";
  out += align_field(offset_align);
  out += ", errno=";
  out += std::to_string(errnum);
  out += ')';
  return out;
}

} // namespace pfkv
