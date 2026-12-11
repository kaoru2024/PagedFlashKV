// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — offline store pre-filler.
//
// A benchmark that reads a fresh file measures the filesystem's allocation and
// writeback path, not the device: the first touch of an unwritten extent pays a
// block-allocation stall, and dirty pages from the fill are still being flushed
// when the measurement starts. This tool removes both artefacts before any
// measurement can see them: it fallocates the whole data file, converts every
// extent to written state with one O_DIRECT zero pass, overwrites each block
// with its deterministic payload, and issues exactly one fdatasync before the
// manifest is committed. O_DIRECT is fail-loud: a store that cannot be written
// that way is refused unless the operator explicitly passes --no-direct.
//
// Store layout is shared with the other tools through pfkv/store_layout.hpp:
//  <dir>/blocks.dat    contiguous payload, block i at offset i * block_size
//  <dir>/manifest.bin  pfkv::Manifest sidecar
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // O_DIRECT and fallocate(2) are GNU extensions hidden by -std=c++20
#endif

#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "pfkv/storage_backend.hpp"
#include "pfkv/store_layout.hpp"
#include "pfkv/types.hpp"
#include "pfkv/xxhash64.hpp"

#ifndef PFKV_VERSION
#define PFKV_VERSION "unversioned"
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kExitOk = 0;
constexpr int kExitUsage = 2;
constexpr int kExitDirectUnsupported = 3;
constexpr int kExitIoError = 4;
constexpr int kExitVerification = 5;

constexpr std::size_t kDefaultBlockSize = pfkv::kBlockSizeBytes;
constexpr std::size_t kMaxBlockSize = 64u * 1024u * 1024u;
constexpr std::size_t kMaxThreads = 1024;

struct Options {
  std::filesystem::path dir;
  std::size_t blocks = 0;
  std::size_t block_size = kDefaultBlockSize;
  std::uint64_t total_bytes = 0;
  std::uint64_t seed = 0;
  std::size_t threads = 16;
  bool have_blocks = false;
  bool selftest = false;
  bool verify_only = false;
  bool force = false;
  bool no_direct = false;
  bool verbose = false;
};

[[noreturn]] void fail(int code, const std::string& message) {
  std::fprintf(stderr, "pfkv_ingest: %s\n", message.c_str());
  std::fflush(nullptr);
  std::_Exit(code);
}

std::string errno_text(int error_number) {
  return std::generic_category().message(error_number);
}

void print_usage(std::FILE* out) {
  std::fprintf(out,
               "pfkv_ingest %s — offline PagedFlashKV store pre-filler\n"
               "\n"
               "usage: pfkv_ingest --dir <path> --blocks <n> [options]\n"
               "       pfkv_ingest --dir <path> --verify-only [--blocks <n>]\n"
               "\n"
               "  --dir <path>          store directory (created when missing)\n"
               "  --blocks <n>          blocks to write, ids 1..n (required unless --verify-only)\n"
               "  --block-size <bytes>  payload block size (default %zu, multiple of %zu)\n"
               "  --seed <n>            payload seed (default 0)\n"
               "  --threads <n>         concurrent writers / backend I/O threads (default 16)\n"
               "  --selftest            write the store, then reopen it through\n"
               "                        ODirectThreadPoolBackend and verify every digest\n"
               "  --verify-only         verify an existing store without writing; --blocks, when\n"
               "                        given, must match the manifest entry count\n"
               "  --force               overwrite an existing store\n"
               "  --no-direct           write through the page cache (loud opt-out; cannot be\n"
               "                        combined with --selftest/--verify-only)\n"
               "  --verbose             progress lines on stderr\n"
               "  --help                this text\n"
               "\n"
               "exit codes: 0 ok, 2 usage, 3 O_DIRECT unsupported, 4 I/O error, 5 verification failure\n",
               PFKV_VERSION, kDefaultBlockSize, pfkv::kPageSizeBytes);
}

std::uint64_t parse_u64(std::string_view text, std::string_view flag) {
  std::uint64_t value = 0;
  if (!text.empty()) {
    const char* const first = text.data();
    const char* const last = first + text.size();
    const std::from_chars_result parsed = std::from_chars(first, last, value);
    if (parsed.ec == std::errc{} && parsed.ptr == last) {
      return value;
    }
  }
  fail(kExitUsage, "invalid value for " + std::string(flag) + ": '" + std::string(text) + "'");
}

std::size_t parse_size(std::string_view text, std::string_view flag) {
  const std::uint64_t value = parse_u64(text, flag);
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    fail(kExitUsage, "value for " + std::string(flag) + " does not fit in size_t");
  }
  return static_cast<std::size_t>(value);
}

Options parse_options(int argc, char** argv) {
  Options options;
  bool help = false;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    const auto value = [&](std::string_view flag) -> std::string_view {
      if (index + 1 >= argc) {
        fail(kExitUsage, "missing value for " + std::string(flag));
      }
      ++index;
      return std::string_view(argv[index]);
    };
    if (argument == "--dir") {
      options.dir = std::string(value(argument));
    } else if (argument == "--blocks") {
      options.blocks = parse_size(value(argument), argument);
      options.have_blocks = true;
    } else if (argument == "--block-size") {
      options.block_size = parse_size(value(argument), argument);
    } else if (argument == "--seed") {
      options.seed = parse_u64(value(argument), argument);
    } else if (argument == "--threads") {
      options.threads = parse_size(value(argument), argument);
    } else if (argument == "--selftest") {
      options.selftest = true;
    } else if (argument == "--verify-only") {
      options.verify_only = true;
    } else if (argument == "--force") {
      options.force = true;
    } else if (argument == "--no-direct") {
      options.no_direct = true;
    } else if (argument == "--verbose") {
      options.verbose = true;
    } else if (argument == "--help" || argument == "-h") {
      help = true;
    } else {
      fail(kExitUsage, "unknown option: " + std::string(argument));
    }
  }

  if (help) {
    print_usage(stdout);
    std::exit(kExitOk);
  }
  if (options.dir.empty()) {
    fail(kExitUsage, "--dir is required");
  }
  if (options.selftest && options.verify_only) {
    fail(kExitUsage, "--selftest and --verify-only are mutually exclusive");
  }
  if (!options.verify_only && !options.have_blocks) {
    fail(kExitUsage, "--blocks is required unless --verify-only is given");
  }
  if (options.have_blocks && options.blocks == 0) {
    fail(kExitUsage, "--blocks must be at least 1");
  }
  if (options.block_size < pfkv::kPageSizeBytes ||
      options.block_size % pfkv::kPageSizeBytes != 0) {
    fail(kExitUsage, "--block-size must be a non-zero multiple of " +
                         std::to_string(pfkv::kPageSizeBytes) + " bytes");
  }
  if (options.block_size > kMaxBlockSize) {
    fail(kExitUsage, "--block-size exceeds the " + std::to_string(kMaxBlockSize) + "-byte limit");
  }
  if (options.threads == 0 || options.threads > kMaxThreads) {
    fail(kExitUsage, "--threads must be between 1 and " + std::to_string(kMaxThreads));
  }
  if (options.no_direct && (options.selftest || options.verify_only)) {
    fail(kExitUsage, "--no-direct cannot be combined with --selftest/--verify-only: "
                     "verification reopens the store through ODirectThreadPoolBackend");
  }
  if (options.have_blocks) {
    const std::uint64_t block_count = static_cast<std::uint64_t>(options.blocks);
    const std::uint64_t block_bytes = static_cast<std::uint64_t>(options.block_size);
    if (block_count > std::numeric_limits<std::uint64_t>::max() / block_bytes) {
      fail(kExitUsage, "store size overflows 64 bits");
    }
    const std::uint64_t total_bytes = block_count * block_bytes;
    if (total_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
      fail(kExitUsage, "store size does not fit in size_t on this host");
    }
    if (total_bytes > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
      fail(kExitUsage, "store size exceeds the off_t range on this host");
    }
    options.total_bytes = total_bytes;
  }
  return options;
}

class Fd {
 public:
  explicit Fd(int handle) noexcept : fd_(handle) {}
  ~Fd() {
    if (fd_ >= 0) {
      ::close(fd_);
    }
  }

  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;

  [[nodiscard]] int get() const noexcept { return fd_; }

 private:
  int fd_;
};

bool pwrite_all(int fd, const std::byte* data, std::size_t length, std::uint64_t offset,
                int& error_number) {
  std::size_t written = 0;
  while (written < length) {
    const ssize_t result = ::pwrite(fd, data + written, length - written,
                                    static_cast<off_t>(offset + static_cast<std::uint64_t>(written)));
    if (result < 0) {
      if (errno == EINTR) {
        continue;
      }
      error_number = errno;
      return false;
    }
    if (result == 0) {
      error_number = EIO;
      return false;
    }
    written += static_cast<std::size_t>(result);
  }
  return true;
}

// Deterministic payload rule: one splitmix64 stream keyed by (seed, block id).
// The stream depends only on those two values, never on thread scheduling, so a
// multi-threaded fill produces exactly the bytes a single-threaded fill would.
void fill_payload(std::byte* destination, std::size_t length, std::uint64_t seed,
                  std::uint64_t block_id) noexcept {
  std::uint64_t state = seed ^ (block_id * 0x9E3779B97F4A7C15ull);
  std::size_t offset = 0;
 // The block size is validated as a multiple of the 4096-byte page, so the
 // 8-byte word loop always lands exactly on the end of the buffer.
  while (offset < length) {
    state += 0x9E3779B97F4A7C15ull;
    std::uint64_t mixed = state;
    mixed = (mixed ^ (mixed >> 30)) * 0xBF58476D1CE4E5B9ull;
    mixed = (mixed ^ (mixed >> 27)) * 0x94D049BB133111EBull;
    mixed ^= mixed >> 31;
    std::memcpy(destination + offset, &mixed, sizeof mixed);
    offset += sizeof mixed;
  }
}

void print_direct_io_diagnostic(const std::filesystem::path& dir,
                                const pfkv::DirectIoProbe& probe) {
  std::fprintf(stderr, "pfkv_ingest: O_DIRECT diagnostic for %s\n", dir.string().c_str());
  std::fprintf(stderr, "  candidates probed: %s\n", dir.string().c_str());
  std::fprintf(stderr, "  supported: %s, mem_align: %zu, offset_align: %zu, errnum: %d\n",
               probe.supported ? "yes" : "no", probe.mem_align, probe.offset_align, probe.errnum);
  if (probe.errnum != 0) {
    std::fprintf(stderr, "  errno %d: %s\n", probe.errnum,
                 errno_text(probe.errnum).c_str());
  }
  if (!probe.detail.empty()) {
    std::fprintf(stderr, "  detail: %s\n", probe.detail.c_str());
  }
  if (!probe.matrix.empty()) {
    std::fprintf(stderr, "  per-candidate matrix:\n%s", probe.matrix.c_str());
    if (probe.matrix.back() != '\n') {
      std::fputc('\n', stderr);
    }
  }
}

void probe_direct_or_die(const std::filesystem::path& dir) {
  const pfkv::DirectIoProbe probe =
      pfkv::probe_direct_io(std::vector<std::filesystem::path>{dir});
  if (probe.supported) {
    return;
  }
  print_direct_io_diagnostic(dir, probe);
  fail(kExitDirectUnsupported,
       "O_DIRECT is not usable in " + dir.string() +
           " (exit 3); pass --no-direct to accept a page-cache-written store");
}

std::filesystem::path ensure_store_directory(const std::filesystem::path& dir) {
  std::error_code error;
  std::filesystem::create_directories(dir, error);
  if (error) {
    fail(kExitIoError, "cannot create store directory " + dir.string() + ": " + error.message());
  }
  if (!std::filesystem::is_directory(dir, error) || error) {
    fail(kExitUsage, "store path is not a directory: " + dir.string());
  }
  return dir;
}

pfkv::Manifest load_manifest_or_die(const std::filesystem::path& manifest_path) {
  pfkv::Result<pfkv::Manifest> loaded = pfkv::Manifest::load(manifest_path);
  if (!loaded.ok()) {
    fail(kExitIoError, "manifest load failed: " + loaded.error().to_string());
  }
  return std::move(loaded.value());
}

// Shared by --selftest and --verify-only: read every manifest entry through the
// O_DIRECT backend and compare the payload digest with the recorded one.
int verify_store(const Options& options) {
  const pfkv::StorePaths paths = pfkv::store_paths(options.dir);
  std::error_code error;
  if (!std::filesystem::is_regular_file(paths.data, error) || error) {
    fail(kExitUsage, "store data file not found: " + paths.data.string() +
                         " (run pfkv_ingest --dir <path> --blocks <n> first)");
  }
  if (!std::filesystem::is_regular_file(paths.manifest, error) || error) {
    fail(kExitUsage, "store manifest not found: " + paths.manifest.string() +
                         " (run pfkv_ingest --dir <path> --blocks <n> first)");
  }

  const pfkv::Manifest manifest = load_manifest_or_die(paths.manifest);
  if (manifest.entries.empty()) {
    std::fprintf(stderr, "pfkv_ingest: selftest FAILED: manifest %s has no entries\n",
                 paths.manifest.string().c_str());
    return kExitVerification;
  }
  if (options.have_blocks && options.blocks != manifest.size()) {
    fail(kExitUsage, "--blocks " + std::to_string(options.blocks) + " does not match the " +
                         std::to_string(manifest.size()) + " manifest entries in " +
                         paths.manifest.string());
  }
  if (manifest.block_size_bytes > static_cast<std::uint64_t>(
                                      std::numeric_limits<std::size_t>::max())) {
    fail(kExitIoError, "manifest block size does not fit in size_t");
  }
  const std::size_t block_size = static_cast<std::size_t>(manifest.block_size_bytes);

  pfkv::BackendConfig config;
  config.kind = pfkv::BackendKind::ODirect;
  config.data_path = paths.data;
  config.manifest_path = paths.manifest;
  config.io_threads = options.threads;

  pfkv::ODirectThreadPoolBackend backend(config);
  const pfkv::Error open_error = backend.open();
  if (open_error) {
    std::fprintf(stderr, "pfkv_ingest: selftest FAILED: cannot open store through "
                         "ODirectThreadPoolBackend: %s\n",
                 open_error.to_string().c_str());
    if (open_error.code.value() == static_cast<int>(pfkv::Errc::unsupported_direct_io)) {
      const pfkv::DirectIoProbe probe =
          pfkv::probe_direct_io(std::vector<std::filesystem::path>{options.dir});
      print_direct_io_diagnostic(options.dir, probe);
      return kExitDirectUnsupported;
    }
    return kExitIoError;
  }
  if (backend.block_count() != manifest.size() || backend.block_size() != block_size) {
    std::fprintf(stderr,
                 "pfkv_ingest: selftest FAILED: backend reports %zu blocks of %zu bytes, "
                 "manifest has %zu blocks of %zu bytes\n",
                 backend.block_count(), backend.block_size(), manifest.size(), block_size);
    return kExitVerification;
  }

  pfkv::Result<pfkv::AlignedBuffer> allocated = pfkv::AlignedBuffer::allocate(block_size);
  if (!allocated.ok()) {
    fail(kExitIoError, "aligned verification buffer: " + allocated.error().to_string());
  }
  pfkv::AlignedBuffer buffer = std::move(allocated.value());

  const Clock::time_point started = Clock::now();
  std::uint64_t verified_bytes = 0;
  for (const pfkv::ManifestEntry& entry : manifest.entries) {
    const pfkv::Error read_error = backend.read_sync(entry.id, buffer.bytes(), block_size);
    if (read_error) {
      std::fprintf(stderr, "pfkv_ingest: selftest FAILED: block %" PRIu64 " read: %s\n",
                   entry.id, read_error.to_string().c_str());
      return kExitIoError;
    }
    const std::uint64_t digest = pfkv::xxh64(buffer.bytes(), block_size, 0);
    if (digest != entry.digest) {
      std::fprintf(stderr,
                   "pfkv_ingest: selftest FAILED: block %" PRIu64
                   " digest mismatch: manifest %016" PRIx64 ", payload %016" PRIx64 "\n",
                   entry.id, entry.digest, digest);
      return kExitVerification;
    }
    verified_bytes += static_cast<std::uint64_t>(block_size);
  }
  backend.close();

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - started).count();
  const double verified_mib =
      static_cast<double>(verified_bytes) / (1024.0 * 1024.0);
  std::printf("selftest OK: %zu blocks, %.2f MiB verified, %.1f ms\n", manifest.size(),
              verified_mib, elapsed_ms);
  return kExitOk;
}

void ingest_store(const Options& options) {
  const std::filesystem::path dir = ensure_store_directory(options.dir);
  const pfkv::StorePaths paths = pfkv::store_paths(dir);

  std::error_code error;
  if (!options.force) {
    for (const std::filesystem::path& existing : {paths.data, paths.manifest}) {
      const bool present = std::filesystem::exists(existing, error);
      if (error) {
        fail(kExitIoError, "cannot stat " + existing.string() + ": " + error.message());
      }
      if (present) {
        fail(kExitUsage, "refusing to overwrite existing store file " + existing.string() +
                             " (pass --force)");
      }
    }
  }

  if (!options.no_direct) {
    probe_direct_or_die(dir);
    if (options.verbose) {
      std::fprintf(stderr, "O_DIRECT supported in %s\n", dir.string().c_str());
    }
  } else {
    std::fprintf(stderr,
                 "pfkv_ingest: warning: --no-direct: payloads are written through the page "
                 "cache and no O_DIRECT probe was performed\n");
  }

  const std::uint64_t total_bytes = options.total_bytes;

  const Clock::time_point started = Clock::now();

  int open_flags = O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC;
  if (!options.no_direct) {
    open_flags |= O_DIRECT;
  }
  const int raw_fd = ::open(paths.data.c_str(), open_flags, static_cast<::mode_t>(0644));
  if (raw_fd < 0) {
    fail(kExitIoError, "open(" + paths.data.string() + ") failed: " + errno_text(errno));
  }
  const Fd fd(raw_fd);

  if (::fallocate(fd.get(), 0, 0, static_cast<off_t>(total_bytes)) != 0) {
    fail(kExitIoError, "fallocate(" + std::to_string(total_bytes) + " bytes) on " +
                           paths.data.string() + " failed: " + errno_text(errno));
  }

  pfkv::Result<pfkv::AlignedBuffer> zeros_result =
      pfkv::AlignedBuffer::allocate(options.block_size);
  if (!zeros_result.ok()) {
    fail(kExitIoError, "aligned zero buffer: " + zeros_result.error().to_string());
  }
  pfkv::AlignedBuffer zeros = std::move(zeros_result.value());
  zeros.zero();

  const std::size_t progress_step = std::max<std::size_t>(1, options.blocks / 10);
  for (std::size_t block = 0; block < options.blocks; ++block) {
    const std::uint64_t offset =
        static_cast<std::uint64_t>(block) * static_cast<std::uint64_t>(options.block_size);
    int write_error = 0;
    if (!pwrite_all(fd.get(), zeros.bytes(), options.block_size, offset, write_error)) {
      fail(kExitIoError, "zero-fill pwrite at offset " + std::to_string(offset) + ": " +
                             errno_text(write_error));
    }
    if (options.verbose && ((block + 1) % progress_step == 0 || block + 1 == options.blocks)) {
      std::fprintf(stderr, "zero-fill: %zu/%zu blocks\n", block + 1, options.blocks);
    }
  }

  const std::size_t worker_count = std::min(options.threads, options.blocks);
  std::vector<pfkv::AlignedBuffer> buffers;
  buffers.reserve(worker_count);
  for (std::size_t worker = 0; worker < worker_count; ++worker) {
    pfkv::Result<pfkv::AlignedBuffer> allocated =
        pfkv::AlignedBuffer::allocate(options.block_size);
    if (!allocated.ok()) {
      fail(kExitIoError, "aligned payload buffer: " + allocated.error().to_string());
    }
    buffers.push_back(std::move(allocated.value()));
  }

  std::vector<std::uint64_t> digests(options.blocks, 0);
  std::atomic<std::size_t> next_block{0};
  std::atomic<std::size_t> written_blocks{0};
  std::atomic<int> first_write_errno{0};
  std::atomic<bool> write_failed{false};

  const auto writer = [&](std::size_t worker_index) {
    pfkv::AlignedBuffer& buffer = buffers[worker_index];
    for (;;) {
      if (write_failed.load(std::memory_order_relaxed)) {
        return;
      }
      const std::size_t block = next_block.fetch_add(1, std::memory_order_relaxed);
      if (block >= options.blocks) {
        return;
      }
      const std::uint64_t block_id = static_cast<std::uint64_t>(block) + 1u;
      fill_payload(buffer.bytes(), options.block_size, options.seed, block_id);
      digests[block] = pfkv::xxh64(buffer.bytes(), options.block_size, 0);
      const std::uint64_t offset =
          static_cast<std::uint64_t>(block) * static_cast<std::uint64_t>(options.block_size);
      int write_error = 0;
      if (!pwrite_all(fd.get(), buffer.bytes(), options.block_size, offset, write_error)) {
        int expected = 0;
        first_write_errno.compare_exchange_strong(expected, write_error);
        write_failed.store(true, std::memory_order_relaxed);
        return;
      }
      const std::size_t completed = written_blocks.fetch_add(1, std::memory_order_relaxed) + 1;
      if (options.verbose &&
          (completed % progress_step == 0 || completed == options.blocks)) {
        std::fprintf(stderr, "payload: %zu/%zu blocks\n", completed, options.blocks);
      }
    }
  };

  std::vector<std::thread> workers;
  workers.reserve(worker_count);
  for (std::size_t worker = 0; worker < worker_count; ++worker) {
    workers.emplace_back(writer, worker);
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  if (write_failed.load(std::memory_order_relaxed)) {
    fail(kExitIoError, "payload pwrite failed: " + errno_text(first_write_errno.load()));
  }

  while (::fdatasync(fd.get()) != 0) {
    if (errno == EINTR) {
      continue;
    }
    fail(kExitIoError, "fdatasync(" + paths.data.string() + ") failed: " + errno_text(errno));
  }

  pfkv::Manifest manifest;
  manifest.block_size_bytes = static_cast<std::uint64_t>(options.block_size);
  manifest.entries.reserve(options.blocks);
  for (std::size_t block = 0; block < options.blocks; ++block) {
    pfkv::ManifestEntry entry;
    entry.id = static_cast<pfkv::BlockId>(block) + 1u;
    entry.offset_bytes =
        static_cast<std::uint64_t>(block) * static_cast<std::uint64_t>(options.block_size);
    entry.digest = digests[block];
    entry.flags = pfkv::kManifestFlagTrusted;
    manifest.entries.push_back(entry);
  }
  const pfkv::Result<void> sealed = manifest.seal();
  if (!sealed.ok()) {
    fail(kExitIoError, "manifest seal failed: " + sealed.error().to_string());
  }
  const pfkv::Result<void> saved = manifest.save(paths.manifest);
  if (!saved.ok()) {
    fail(kExitIoError, "manifest save failed: " + saved.error().to_string());
  }

  const double elapsed_s =
      std::chrono::duration<double>(Clock::now() - started).count();
  std::printf("ingest OK: %zu blocks x %zu B = %s, direct=%s, %.1f s\n", options.blocks,
              options.block_size,
              pfkv::format_bytes(static_cast<std::size_t>(total_bytes)).c_str(),
              options.no_direct ? "no" : "yes", elapsed_s);
}

} // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    if (options.verify_only) {
      return verify_store(options);
    }
    ingest_store(options);
    if (options.selftest) {
      return verify_store(options);
    }
    return kExitOk;
  } catch (const std::exception& unexpected) {
    std::fprintf(stderr, "pfkv_ingest: unexpected failure: %s\n", unexpected.what());
    return kExitIoError;
  }
}
