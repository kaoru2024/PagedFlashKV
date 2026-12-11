// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — Phase 2 dual-stream lookahead engine.
//
// The engine is deliberately small: it owns the CUDA side (streams, events,
// VRAM slots, the staging ring, the cuBLAS workspace) and borrows the host
// block pool for the NVMe -> host hop. Nothing here allocates after open(), so
// a timing loop never pays for a lazy allocation.
//
// Lookahead semantics (k = config.lookahead_k):
//  k = 0  strictly serial: restore(i), GEMM(i), synchronise. No overlap by
//         construction, and the synchronisation cost is part of the number.
//  k > 0  at most k+1 restores may be in flight; GEMM(i) always waits on the
//         H2D copy of block i (it consumes that block), but restore(i+1..i+k)
//         is issued while GEMM(i) still runs on the compute stream.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "pfkv/block_pool.hpp"
#include "pfkv/lookahead_scheduler.hpp"

namespace pfkv {

namespace {

std::string cuda_error_text(const char* what, cudaError_t status) {
  return std::string(what) + ": " + cudaGetErrorString(status) + " (" +
         std::to_string(static_cast<int>(status)) + ")";
}

std::string cublas_error_text(const char* what, cublasStatus_t status) {
  return std::string(what) + " failed with cuBLAS status " + std::to_string(static_cast<int>(status));
}

std::uint64_t now_ns() noexcept {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
 .count());
}

// Deterministic FP16 fill, so every run multiplies the same matrices.
__global__ void fill_half(__half* buffer, std::size_t count, unsigned seed) {
  const std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (index >= count) return;
  unsigned state = seed + static_cast<unsigned>(index) * 2654435761u;
  state ^= state >> 15;
  state *= 2246822519u;
  state ^= state >> 13;
  const float value = static_cast<float>(state & 0x3FFu) / 1024.0f - 0.5f;
  buffer[index] = __float2half(value);
}

} // namespace

struct LookaheadScheduler::Impl {
  LookaheadConfig config;
  BlockPool* pool = nullptr;

  cudaStream_t compute_stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  cublasHandle_t blas = nullptr;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;

  __half* matrix_a = nullptr; // m x k
  __half* matrix_b = nullptr; // k x n
  __half* matrix_c = nullptr; // m x n

  std::byte* vram = nullptr; // slot_count blocks
  std::vector<cudaEvent_t> vram_events; // one per VRAM slot
  std::vector<bool> vram_event_recorded;
  std::size_t next_vram_slot = 0;

  std::byte* staging = nullptr; // pinned ring (Path A)
  std::size_t staging_slots = 0;
  std::size_t next_staging_slot = 0;

  bool host_registered = false; // Path B
  bool opened = false;

  struct PendingCopy {
    cudaEvent_t event = nullptr;
    PinnedBlock pin; // keeps the host slot alive until the copy completed
    std::size_t vram_slot = 0;
  };
  std::deque<PendingCopy> pending; // oldest first
  std::vector<cudaEvent_t> copy_events; // recycled FIFO, one per in-flight copy
  std::size_t next_copy_event = 0;
  cudaEvent_t last_copy_event = nullptr; // most recent copy, for the GEMM dependency
  bool last_copy_valid = false;

  std::vector<std::uint64_t> completion_ns;

 // Statistics, reported by describe().
  std::uint64_t restores = 0;
  std::uint64_t gemms = 0;
  std::uint64_t bytes_copied = 0;
  std::uint64_t cpu_copy_ns = 0;
  std::uint64_t wait_ns = 0;

  std::size_t block_bytes() const { return config.block_size_bytes; }

  Error sync_pending_front(bool record_timestamp) {
    if (pending.empty()) return {};
    PendingCopy& front = pending.front();
    const std::uint64_t wait_start = now_ns();
    cudaError_t status = cudaEventSynchronize(front.event);
    wait_ns += now_ns() - wait_start;
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("cudaEventSynchronize", status)};
    if (record_timestamp) completion_ns.push_back(now_ns());
 // The copy is complete: the host slot may now be recycled and the VRAM slot reused.
    front.pin.reset();
    pending.pop_front();
    return {};
  }

  Error open_locked() {
    if (opened) return {};
    const BlockPoolConfig pool_config = pool->config();
    if (pool_config.block_size_bytes != config.block_size_bytes) {
      return Error{Errc::invalid_configuration,
                   "scheduler block size " + std::to_string(config.block_size_bytes) +
                       " != pool block size " + std::to_string(pool_config.block_size_bytes)};
    }
    staging_slots = std::max<std::size_t>(config.staging_slots, static_cast<std::size_t>(config.lookahead_k) + 1);

    cudaError_t status = cudaSetDevice(config.device);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("cudaSetDevice", status)};

 // Non-blocking streams: the default stream (0) implicitly serialises with
 // everything, which would destroy exactly the overlap being measured.
    status = cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("cudaStreamCreate(compute)", status)};
    status = cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("cudaStreamCreate(copy)", status)};

 // VRAM block pool (Tier 0).
    status = cudaMalloc(reinterpret_cast<void**>(&vram), config.slot_count * block_bytes());
    if (status != cudaSuccess) return Error{Errc::resource_exhausted, cuda_error_text("cudaMalloc(vram pool)", status)};
    vram_events.assign(config.slot_count, nullptr);
    vram_event_recorded.assign(config.slot_count, false);
    for (std::size_t i = 0; i < config.slot_count; ++i) {
      status = cudaEventCreateWithFlags(&vram_events[i], cudaEventDisableTiming);
      if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("cudaEventCreate", status)};
    }

 // Pinned staging ring (Path A). Mapped/portable flags are unnecessary: the
 // ring is only ever the source of an H2D copy on the same device.
    status = cudaHostAlloc(reinterpret_cast<void**>(&staging), staging_slots * block_bytes(), cudaHostAllocDefault);
    if (status != cudaSuccess) return Error{Errc::resource_exhausted, cuda_error_text("cudaHostAlloc(staging)", status)};

 // Path B: register the pool's host memory once. On WSL2 this goes through
 // /dev/dxg; whether the driver accepts it is exactly what experiment 2
 // reports, so a refusal is surfaced as an error, never worked around.
    if (config.register_host_memory) {
      status = cudaHostRegister(pool->host_bytes(), pool->host_bytes_size(), cudaHostRegisterDefault);
      if (status != cudaSuccess) {
        return Error{Errc::unsupported,
                     std::string("cudaHostRegister on the host block pool: ") + cudaGetErrorString(status) +
                         " - this environment cannot host the zero-copy path (Path B); run with "
                         "register_host_memory=false for Path A"};
      }
      host_registered = true;
    }

    cublasStatus_t blas_status = cublasCreate(&blas);
    if (blas_status != CUBLAS_STATUS_SUCCESS) return Error{Errc::io_error, cublas_error_text("cublasCreate", blas_status)};
    blas_status = cublasSetStream(blas, compute_stream);
    if (blas_status != CUBLAS_STATUS_SUCCESS) return Error{Errc::io_error, cublas_error_text("cublasSetStream", blas_status)};

 // The workspace must be bound before the first GEMM: a lazily allocated
 // workspace would land inside the timed region and pollute every sample.
    workspace_bytes = config.cublas_workspace_bytes;
    if (workspace_bytes > 0) {
      status = cudaMalloc(&workspace, workspace_bytes);
      if (status != cudaSuccess) return Error{Errc::resource_exhausted, cuda_error_text("cudaMalloc(workspace)", status)};
      blas_status = cublasSetWorkspace(blas, workspace, workspace_bytes);
      if (blas_status != CUBLAS_STATUS_SUCCESS) return Error{Errc::io_error, cublas_error_text("cublasSetWorkspace", blas_status)};
    }

    const std::size_t a_bytes = config.gemm_m * config.gemm_k * sizeof(__half);
    const std::size_t b_bytes = config.gemm_k * config.gemm_n * sizeof(__half);
    const std::size_t c_bytes = config.gemm_m * config.gemm_n * sizeof(__half);
    status = cudaMalloc(reinterpret_cast<void**>(&matrix_a), a_bytes);
    if (status != cudaSuccess) return Error{Errc::resource_exhausted, cuda_error_text("cudaMalloc(A)", status)};
    status = cudaMalloc(reinterpret_cast<void**>(&matrix_b), b_bytes);
    if (status != cudaSuccess) return Error{Errc::resource_exhausted, cuda_error_text("cudaMalloc(B)", status)};
    status = cudaMalloc(reinterpret_cast<void**>(&matrix_c), c_bytes);
    if (status != cudaSuccess) return Error{Errc::resource_exhausted, cuda_error_text("cudaMalloc(C)", status)};

    constexpr unsigned kThreads = 256;
    const auto launch_fill = [&](__half* buffer, std::size_t count, unsigned seed) {
      const std::size_t blocks = (count + kThreads - 1) / kThreads;
      fill_half<<<static_cast<unsigned>(blocks), kThreads, 0, compute_stream>>>(buffer, count, seed);
    };
    launch_fill(matrix_a, config.gemm_m * config.gemm_k, 11u);
    launch_fill(matrix_b, config.gemm_k * config.gemm_n, 23u);
    launch_fill(matrix_c, config.gemm_m * config.gemm_n, 37u);
    status = cudaGetLastError();
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("fill kernels", status)};

    status = cudaStreamSynchronize(compute_stream);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("warm fill", status)};

    opened = true;
 // Warm the cuBLAS kernel selection and the workspace outside any timed region.
    Error warm = enqueue_gemm(1);
    if (warm) return warm;
    status = cudaStreamSynchronize(compute_stream);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("warmup gemm", status)};
    return {};
  }

  Error enqueue_gemm(std::uint64_t iterations) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (std::uint64_t i = 0; i < iterations; ++i) {
 // Column-major cuBLAS computing C^T = B^T A^T is exactly C = A*B for
 // row-major buffers, so the shapes passed are (n, m, k) in that order.
      const cublasStatus_t status = cublasGemmEx(
          blas, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(config.gemm_n),
          static_cast<int>(config.gemm_m), static_cast<int>(config.gemm_k), &alpha, matrix_b,
          CUDA_R_16F, static_cast<int>(config.gemm_n), matrix_a, CUDA_R_16F,
          static_cast<int>(config.gemm_k), &beta, matrix_c, CUDA_R_16F,
          static_cast<int>(config.gemm_n), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      if (status != CUBLAS_STATUS_SUCCESS) return Error{Errc::io_error, cublas_error_text("cublasGemmEx", status)};
      ++gemms;
    }
    return {};
  }

 // Copies in flight are bounded by BOTH the requested lookahead depth and the
 // number of resources a copy holds: one host pool slot (pinned until the copy
 // lands) and one VRAM slot. Asking for k > slots - 1 pins every pool slot and
 // then waits for a copy that can never be retired: a real deadlock, observed
 // as experiment 3 hanging. One slot is always left free for the next acquire.
  std::size_t effective_window() const {
    const std::size_t requested = static_cast<std::size_t>(config.lookahead_k) + 1;
    const std::size_t slots = std::min(config.slot_count, pool->slot_count());
    const std::size_t usable = slots > 1 ? slots - 1 : 1;
    return std::max<std::size_t>(1, std::min(requested, usable));
  }

  Error restore(BlockId id) {
    if (!opened) return Error{Errc::not_open, "scheduler is not open"};

 // k = 0 gives a window of one, i.e. the previous copy must complete before the
 // next one is even enqueued: the serial baseline by construction.
    const std::size_t window = effective_window();
    while (pending.size() >= window) {
      if (Error err = sync_pending_front(true)) return err;
    }

    Result<PinnedBlock> acquired = pool->acquire(id);
    if (!acquired.ok()) return acquired.error();
    PinnedBlock pin = std::move(acquired).value();

    const std::size_t vram_slot = next_vram_slot;
    next_vram_slot = (next_vram_slot + 1) % config.slot_count;
 // Synchronise before reusing a VRAM slot: the invariant forbids recycling device
 // memory that a previous copy or kernel may still read.
    if (vram_event_recorded[vram_slot]) {
      const cudaError_t status = cudaEventSynchronize(vram_events[vram_slot]);
      if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("cudaEventSynchronize(vram)", status)};
      vram_event_recorded[vram_slot] = false;
    }

    std::byte* destination = vram + vram_slot * block_bytes();
    const std::byte* source = pin.bytes();
    if (!host_registered) {
 // Path A: host slot -> pinned ring (CPU memcpy) -> VRAM.
      std::byte* ring = staging + (next_staging_slot % staging_slots) * block_bytes();
      next_staging_slot = (next_staging_slot + 1) % staging_slots;
      const std::uint64_t copy_start = now_ns();
      std::memcpy(ring, pin.bytes(), block_bytes());
      cpu_copy_ns += now_ns() - copy_start;
      source = ring;
    }

    const cudaError_t status =
        cudaMemcpyAsync(destination, source, block_bytes(), cudaMemcpyHostToDevice, copy_stream);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("cudaMemcpyAsync(H2D)", status)};

    if (copy_events.empty()) {
 // pending holds at most k+1 copies, so k+2 events always suffice and no
 // event is ever re-recorded while a waiter still holds it.
      const std::size_t count = static_cast<std::size_t>(config.lookahead_k) + 2;
      for (std::size_t i = 0; i < count; ++i) {
        cudaEvent_t event = nullptr;
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
          return Error{Errc::io_error, "cudaEventCreate(copy)"};
        }
        copy_events.push_back(event);
      }
    }
    PendingCopy entry;
    entry.pin = std::move(pin);
    entry.vram_slot = vram_slot;
    entry.event = copy_events[next_copy_event];
    next_copy_event = (next_copy_event + 1) % copy_events.size();
    if (cudaEventRecord(entry.event, copy_stream) != cudaSuccess) {
      return Error{Errc::io_error, "cudaEventRecord(copy)"};
    }
    last_copy_event = entry.event;
    last_copy_valid = true;
    vram_event_recorded[vram_slot] = true;
    if (cudaEventRecord(vram_events[vram_slot], copy_stream) != cudaSuccess) {
      return Error{Errc::io_error, "cudaEventRecord(vram)"};
    }
    pending.push_back(std::move(entry));
    ++restores;
    bytes_copied += block_bytes();
    return {};
  }

  Error drain() {
    while (!pending.empty()) {
      if (Error err = sync_pending_front(true)) return err;
    }
    const cudaError_t compute_status = cudaStreamSynchronize(compute_stream);
    if (compute_status != cudaSuccess) {
      return Error{Errc::io_error, cuda_error_text("cudaStreamSynchronize(compute)", compute_status)};
    }
    const cudaError_t copy_status = cudaStreamSynchronize(copy_stream);
    if (copy_status != cudaSuccess) {
      return Error{Errc::io_error, cuda_error_text("cudaStreamSynchronize(copy)", copy_status)};
    }
    return {};
  }

  void close_all() noexcept {
    if (pending.size() > 0) { (void)drain(); }
    if (compute_stream != nullptr) cudaStreamSynchronize(compute_stream);
    if (copy_stream != nullptr) cudaStreamSynchronize(copy_stream);
    for (PendingCopy& entry : pending) entry.pin.reset();
    pending.clear();

    for (cudaEvent_t& event : vram_events) {
      if (event != nullptr) cudaEventDestroy(event);
    }
    vram_events.clear();
    for (cudaEvent_t& event : copy_events) {
      if (event != nullptr) cudaEventDestroy(event);
    }
    copy_events.clear();
    last_copy_event = nullptr;

    if (host_registered) {
      cudaHostUnregister(pool->host_bytes());
      host_registered = false;
    }
    if (staging != nullptr) cudaFreeHost(staging);
    staging = nullptr;
    if (vram != nullptr) cudaFree(vram);
    vram = nullptr;
    if (matrix_a != nullptr) cudaFree(matrix_a);
    matrix_a = nullptr;
    if (matrix_b != nullptr) cudaFree(matrix_b);
    matrix_b = nullptr;
    if (matrix_c != nullptr) cudaFree(matrix_c);
    matrix_c = nullptr;
    if (workspace != nullptr) cudaFree(workspace);
    workspace = nullptr;
    if (blas != nullptr) cublasDestroy(blas);
    blas = nullptr;
    if (copy_stream != nullptr) cudaStreamDestroy(copy_stream);
    copy_stream = nullptr;
    if (compute_stream != nullptr) cudaStreamDestroy(compute_stream);
    compute_stream = nullptr;
    opened = false;
  }
};

LookaheadScheduler::LookaheadScheduler(LookaheadConfig config, BlockPool& pool)
    : impl_(std::make_unique<Impl>()) {
  impl_->config = config;
  impl_->pool = &pool;
}

LookaheadScheduler::~LookaheadScheduler() {
  if (impl_) impl_->close_all();
}

Error LookaheadScheduler::open() {
  Error err = impl_->open_locked();
  return err;
}

void LookaheadScheduler::close() noexcept { impl_->close_all(); }

Error LookaheadScheduler::prefetch_block(BlockId id) {
  if (!impl_->opened) return Error{Errc::not_open, "scheduler is not open"};
 // Best effort by construction: the pool drops the hint when no slot is free and
 // a later restore_block() simply takes the slow path.
  const Result<void> result = impl_->pool->prefetch(id);
  return result.ok() ? Error{} : result.error();
}

Error LookaheadScheduler::restore_block(BlockId id) { return impl_->restore(id); }

Error LookaheadScheduler::run_gemm(std::uint64_t iterations) {
  if (!impl_->opened) return Error{Errc::not_open, "scheduler is not open"};
  if (iterations == 0) return {};
  if (impl_->last_copy_valid) {
 // The GEMM consumes the most recently restored block: it must not start
 // before that H2D copy landed, or it would read stale VRAM.
    const cudaError_t status = cudaStreamWaitEvent(impl_->compute_stream, impl_->last_copy_event, 0);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("cudaStreamWaitEvent", status)};
  }
  Error err = impl_->enqueue_gemm(iterations);
  if (err) return err;
  if (impl_->config.lookahead_k == 0) {
    const cudaError_t status = cudaStreamSynchronize(impl_->compute_stream);
    if (status != cudaSuccess) return Error{Errc::io_error, cuda_error_text("cudaStreamSynchronize(compute)", status)};
  }
  return {};
}

Error LookaheadScheduler::drain() { return impl_->drain(); }

const std::vector<std::uint64_t>& LookaheadScheduler::completion_timestamps_ns() const noexcept {
  return impl_->completion_ns;
}

std::string LookaheadScheduler::describe() const {
  char buffer[512];
  std::snprintf(buffer, sizeof(buffer),
                "LookaheadScheduler(k=%d, vram_slots=%zu, staging_slots=%zu, path=%s, gemm=%zux%zux%zu, "
                "restores=%llu, gemms=%llu, copied=%.1f MiB, cpu_copy=%.2f ms)",
                impl_->config.lookahead_k, impl_->config.slot_count, impl_->staging_slots,
                impl_->host_registered ? "B(cudaHostRegister)" : "A(staging ring)",
                impl_->config.gemm_m, impl_->config.gemm_n, impl_->config.gemm_k,
                static_cast<unsigned long long>(impl_->restores),
                static_cast<unsigned long long>(impl_->gemms),
                static_cast<double>(impl_->bytes_copied) / (1024.0 * 1024.0),
                static_cast<double>(impl_->cpu_copy_ns) / 1e6);
  return std::string(buffer);
}

} // namespace pfkv
