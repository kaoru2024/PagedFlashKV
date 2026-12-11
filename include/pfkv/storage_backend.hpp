// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — Tier-2 storage backend abstraction, manifest format, O_DIRECT probe.
//
// tiers), 3.2 (block/IOPS budget) and 4.2-I5
// (O_DIRECT is fail-loud: it is never silently downgraded to buffered I/O).
#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "pfkv/types.hpp"

namespace pfkv {

// ---------------------------------------------------------------------------
// Backend kind. Both concrete backends share one thread-pool implementation;
// the only difference is the open flags and the alignment discipline. Keeping
// them as separate kinds (instead of a "direct_io" bool) makes it impossible to
// accidentally compare a buffered run against an O_DIRECT run in experiment 1.
// ---------------------------------------------------------------------------
enum class BackendKind : std::uint8_t {
  ODirect = 0, // open(..., O_RDONLY | O_DIRECT); Linux only; fail-loud
  Buffered = 1, // open(..., O_RDONLY); baseline for experiment 1
  IoUring = 2, // same O_DIRECT file, shared submission/completion ring
};

const char* to_string(BackendKind kind) noexcept;

// ---------------------------------------------------------------------------
// Manifest: the sidecar that turns a flat pre-filled file into a typed block
// store. Written by pfkv_ingest, read by the runtime. Little-endian binary.
//
//  magic   : 8 bytes  "TAKTKVM1"
//  version : u32      == 1
//  block_size_bytes : u64
//  entry_count : u64
//  header_digest : u64   XXH64 over the 28 preceding bytes (no padding)
//  entries[entry_count] : { id u64, offset u64, digest u64, flags u32, reserved u32 }
//  trailer_digest : u64  XXH64 over the entry array
//
// Fixed header = 36 bytes, entry = 32 bytes, trailer = 8 bytes; file size =
// 36 + 32 * entry_count + 8. Every field is written as an explicit little-endian
// byte sequence, never as a struct image.
// ---------------------------------------------------------------------------
inline constexpr std::uint32_t kManifestVersion = 1;
inline constexpr std::uint32_t kManifestFlagTrusted = 0x1; // ingest verified the bytes on write

struct ManifestEntry {
  BlockId id = 0;
  std::uint64_t offset_bytes = 0;
  std::uint64_t digest = 0; // XXH64 of the 256 KiB payload, seed 0
  std::uint32_t flags = 0;
  std::uint32_t reserved = 0;
};

class Manifest {
 public:
  std::uint64_t block_size_bytes = kBlockSizeBytes;
  std::vector<ManifestEntry> entries; // kept sorted by id

  static Result<Manifest> load(const std::filesystem::path& path);
  Result<void> save(const std::filesystem::path& path) const;
  Result<void> seal(); // sort entries and reject duplicates / reserved ids

  [[nodiscard]] const ManifestEntry* find(BlockId id) const noexcept; // binary search
  [[nodiscard]] std::size_t size() const noexcept { return entries.size(); }
  [[nodiscard]] bool empty() const noexcept { return entries.empty(); }
};

// ---------------------------------------------------------------------------
// O_DIRECT capability probe. The probe is shared by the test
// fixture, pfkv_ingest and experiment 1 so that all three agree on where the
// store lives. Candidate order is fixed and documented:
//  $PFKV_TEST_DIR -> $RUNNER_TEMP -> /home/runner -> /var/tmp -> /tmp
// A candidate passes when: (a) it is a writable directory on a real filesystem,
// (b) statx(STATX_DIOALIGN) reports usable alignments when the kernel is new
//    enough, and (c) a 256 KiB blocksize-aligned write+read actually succeeds.
// ---------------------------------------------------------------------------
struct DirectIoProbe {
  bool supported = false;
  std::filesystem::path dir; // candidate that passed
  std::size_t mem_align = 0; // stx_dio_mem_align (0 => unknown / not probed)
  std::size_t offset_align = 0; // stx_dio_offset_align (0 => unknown / not probed)
  int errnum = 0; // first hard failure, if any
  std::string detail; // one-line summary for stderr
  std::string matrix; // multi-line per-candidate diagnostic (GTEST_SKIP log)

  [[nodiscard]] std::string summary() const;
};

std::vector<std::filesystem::path> direct_io_probe_candidates();
DirectIoProbe probe_direct_io(const std::vector<std::filesystem::path>& candidates);
DirectIoProbe probe_direct_io_default(); // uses direct_io_probe_candidates()

// ---------------------------------------------------------------------------
// Backend configuration and statistics.
// ---------------------------------------------------------------------------
struct BackendConfig {
  BackendKind kind = BackendKind::ODirect;
  std::filesystem::path data_path; // flat pre-filled block file
  std::filesystem::path manifest_path; // sidecar manifest
  std::size_t io_threads = 16;
 // io_uring only: how many reads to prepare before one submit syscall. Default 1
 // (submit immediately) is what BlockPool needs — it submits one read and blocks on
 // the completion, so a batched submission would starve it. Benchmarks may raise
 // this and call flush() themselves.
  std::size_t io_batch = 1; // : 16 jthreads feed ~24k IOPS
  bool use_manifest_offsets = true; // false => offset = id * block_size (contiguous store)
};

struct IoStats {
  std::uint64_t reads_submitted = 0;
  std::uint64_t reads_completed = 0;
  std::uint64_t read_errors = 0;
  std::uint64_t bytes_read = 0;
  std::uint64_t short_reads = 0;
  std::uint64_t latency_ns_sum = 0;
  std::uint64_t latency_ns_max = 0;
  std::uint64_t queue_high_water = 0;
};

// ---------------------------------------------------------------------------
// IStorageBackend: asynchronous, thread-pool backed block reads.
//
// Threading contract (this is what keeps invariant I4 alive):
//  * submit_read() may be called from any thread and MUST NOT block on I/O.
//  * Exactly one Completion is invoked per accepted submission, always on a
//    backend I/O thread, never while a BlockPool meta-lock is held by that
//    thread. If submit_read() itself fails, it returns the error and invokes
//    NO completion; the caller owns the failure path.
//  * The destination buffer must stay alive until the completion has run.
//  * Completion must not block (it runs on an I/O thread); a blocking
//    completion would cap the achievable IOPS.
// ---------------------------------------------------------------------------
class IStorageBackend {
 public:
  using Completion = void (*)(void* ctx, const Error& err, std::size_t bytes_read) noexcept;

  virtual ~IStorageBackend() = default;

 // Opens the backing file + manifest. Must be called once before submit_read.
 // Returns unsupported_direct_io (with errno in detail) if O_DIRECT is not
 // possible here — never a silent buffered fallback.
  virtual Error open() = 0;

 // Drains the queue, joins I/O threads. Idempotent.
  virtual void close() noexcept = 0;

 // Enqueue one block read into dst (len must be >= block_size()). Returns an
 // error only when the request is rejected (not open, unknown block, closed).
  virtual Error submit_read(BlockId id, std::byte* dst, std::size_t len, void* ctx,
                            Completion done) = 0;

 // Blocking convenience wrapper (ingest self-check, experiment 1 harness).
  virtual Error read_sync(BlockId id, std::byte* dst, std::size_t len);

  [[nodiscard]] virtual bool has_block(BlockId id) const noexcept = 0;
  [[nodiscard]] virtual std::optional<std::uint64_t> expected_digest(BlockId id) const noexcept = 0;
  [[nodiscard]] virtual std::size_t block_count() const noexcept = 0;
  [[nodiscard]] virtual std::size_t block_size() const noexcept = 0;
  [[nodiscard]] virtual std::size_t io_threads() const noexcept = 0;
  [[nodiscard]] virtual bool is_open() const noexcept = 0;
  [[nodiscard]] virtual BackendKind kind() const noexcept = 0;
  [[nodiscard]] virtual IoStats stats() const noexcept = 0;
  [[nodiscard]] virtual std::string describe() const = 0;
};

// ---------------------------------------------------------------------------
// Concrete backends.
// ---------------------------------------------------------------------------
class ODirectThreadPoolBackend final : public IStorageBackend {
 public:
  explicit ODirectThreadPoolBackend(BackendConfig config);
  ~ODirectThreadPoolBackend() override;

  ODirectThreadPoolBackend(const ODirectThreadPoolBackend&) = delete;
  ODirectThreadPoolBackend& operator=(const ODirectThreadPoolBackend&) = delete;

  Error open() override;
  void close() noexcept override;
  Error submit_read(BlockId id, std::byte* dst, std::size_t len, void* ctx,
                    Completion done) override;
  bool has_block(BlockId id) const noexcept override;
  std::optional<std::uint64_t> expected_digest(BlockId id) const noexcept override;
  std::size_t block_count() const noexcept override;
  std::size_t block_size() const noexcept override;
  std::size_t io_threads() const noexcept override;
  bool is_open() const noexcept override;
  BackendKind kind() const noexcept override { return BackendKind::ODirect; }
  IoStats stats() const noexcept override;
  std::string describe() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// io_uring backend: one ring for the whole process, a single completion thread,
// no per-request thread handoff. Built only when liburing is found; otherwise
// open() returns Errc::unsupported with an explanation (never a silent fallback).
class IoUringBackend final : public IStorageBackend {
 public:
  explicit IoUringBackend(BackendConfig config);
  ~IoUringBackend() override;

  IoUringBackend(const IoUringBackend&) = delete;
  IoUringBackend& operator=(const IoUringBackend&) = delete;

  Error open() override;
  void close() noexcept override;
  Error submit_read(BlockId id, std::byte* dst, std::size_t len, void* ctx,
                    Completion done) override;
  bool has_block(BlockId id) const noexcept override;
  std::optional<std::uint64_t> expected_digest(BlockId id) const noexcept override;
  std::size_t block_count() const noexcept override;
  std::size_t block_size() const noexcept override;
  std::size_t io_threads() const noexcept override;
  bool is_open() const noexcept override;
  BackendKind kind() const noexcept override { return BackendKind::IoUring; }
  IoStats stats() const noexcept override;
  std::string describe() const override;

 // Submits anything still sitting in the submission queue. Reads are prepared in
 // batches and handed to the kernel only when the batch is worth a syscall, so a
 // caller issuing fewer reads than the threshold must flush them itself.
  void flush();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class BufferedThreadPoolBackend final : public IStorageBackend {
 public:
  explicit BufferedThreadPoolBackend(BackendConfig config);
  ~BufferedThreadPoolBackend() override;

  BufferedThreadPoolBackend(const BufferedThreadPoolBackend&) = delete;
  BufferedThreadPoolBackend& operator=(const BufferedThreadPoolBackend&) = delete;

  Error open() override;
  void close() noexcept override;
  Error submit_read(BlockId id, std::byte* dst, std::size_t len, void* ctx,
                    Completion done) override;
  bool has_block(BlockId id) const noexcept override;
  std::optional<std::uint64_t> expected_digest(BlockId id) const noexcept override;
  std::size_t block_count() const noexcept override;
  std::size_t block_size() const noexcept override;
  std::size_t io_threads() const noexcept override;
  bool is_open() const noexcept override;
  BackendKind kind() const noexcept override { return BackendKind::Buffered; }
  IoStats stats() const noexcept override;
  std::string describe() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Factory used by tools, benchmarks and the pool fixture.
Result<std::unique_ptr<IStorageBackend>> make_backend(const BackendConfig& config);

} // namespace pfkv
