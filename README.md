# PagedFlashKV

PagedFlashKV is a read-only KV prefix cache for vLLM (C++20 / CUDA / O_DIRECT). When the KV of a long prefix has been evicted from VRAM, the next request carrying the same prefix gets it restored from local storage straight into vLLM's KV blocks, instead of paying for the prefill again. The repository also ships a dual-CUDA-stream lookahead microbenchmark that measures how much of an SSD read the compute stream can hide under a PCIe budget.

On Qwen2.5-0.5B-Instruct with vLLM 0.31 and a 4096-token prefix, recomputing the prefill takes 168 ms while PagedFlashKV restore takes 44 ms (about 3.8x, with 15/15 outputs identical to the recomputed one); at 8192 tokens it is 119.3 ms against 635.0 ms (5.3x).

Linux only (developed on WSL2), Apache-2.0. Phases 1-3 are implemented and measured, the vLLM integration runs end to end, GTest and TensorRT are optional dependencies, and everything else is self-contained.

## End-to-end measurement in vLLM

Conditions: Qwen2.5-0.5B-Instruct, vLLM 0.31, `gpu_memory_utilization` between 0.30 and 0.50, same machine and same prompt. Every run is gated: the greedy first token produced after a restore must match the one produced by an uncached recompute.

4096-token prefix:

| Path | Time to a correct first token | Runs returning the correct token |
|---|---|---|
| Recompute (no cache) | 168 ms (162.6-176.2) | - |
| PagedFlashKV restore | **44 ms (43.0-54.0)** | **15 / 15** |
| LMCache 0.5.9 (cache hit) | 66-114 ms | 0 / 6 |
| LMCache 0.5.9 (cache miss) | 206 ms | 15 / 15 |

With a batch of four identical requests, PagedFlashKV reaches 25.6 req/s against 7.5 req/s for recomputing (3.4x). Restores are issued one request at a time, so growing the batch from 1 to 4 inflates the per-batch wall time by only 1.2x.

The per-request pairings inside a single LMCache run look like this:

`(208.1 ms, 15588)  miss -> recomputed -> correct
(102.4 ms, 21018)  hit -> wrong
( 76.8 ms, 21018)  hit -> wrong
( 65.7 ms, 21018)  hit -> wrong`

This reproduces across 1024 and 4096 token prefixes, chunk sizes 16 and 256, both the `kv_both` and the `kv_producer`/`kv_consumer` topologies, and five server restarts. Stepwise isolation points at a **race between the asynchronous save and the next request reusing the same KV blocks**: with an empty cache (no hits) 6/6 are correct; with a single save followed by reads, 4/4 are correct; with a two-second gap between requests, 5/5 are correct; back-to-back requests go wrong from the third one on, because what lands in the cache is a mixture of old and new KV. Hit latency is therefore not a usable number, and the only comparison published is time to a correct answer: 44 ms against 206 ms (4.7x).

Restoring 48 MiB of KV went through two optimisation rounds, from 83.7 ms to 70.5 ms (pinned buffers plus a single contiguous read), then to 44-50 ms (preadv straight into a reusable buffer). Phase timing shows vLLM's own per-request overhead at 27.7 ms even for a 128-token restore; the rest is 8.2-9.3 ms reading the store, 4.7-5.0 ms gathering into pinned memory, 3.0-3.3 ms of pinned H2D and 3.1 ms of scatter plus synchronization.

## Architecture

Four pieces carry the design: a block pool with pinned buffers and zero dynamic allocation at runtime, aligned to 4 KiB; an asynchronous read engine that bypasses the page cache; a dual-CUDA-stream N+k lookahead scheduler; and a TensorRT double-buffered vision module that shares the same block pool.

### Three tiers and the block state machine

The block size is fixed at 256 KiB (64 pages) by a `static_assert` and cannot change at runtime:

- **Tier 0 (VRAM)**: the lookahead scheduler's device pool with one CUDA event per slot.
- **Tier 1 (host RAM)**: a fixed slot pool allocated once with `posix_memalign(4096, ...)`.
- **Tier 2 (NVMe)**: `O_DIRECT` with a `std::jthread` pool (16 by default), or the io_uring backend; writes are performed by the offline `pfkv_ingest` tool.

The on-disk format is `blocks.dat` (256 KiB aligned blocks) plus `manifest.bin` (36-byte header, 32-byte little-endian entries, one clean-room XXH64 digest per block), and the manifest is written atomically via tmp + fsync + rename + directory fsync. Backends are `ODirectThreadPoolBackend` (default), `BufferedThreadPoolBackend` (experiment control) and `IoUringBackend` (single ring, single completion thread, immediate submission by default with optional `io_batch` batching plus `flush()`). Without `liburing-dev`, `open()` returns `Errc::unsupported` with an explanation and never falls back silently.

Slots move strictly along `FREE -> LOADING -> RESIDENT -> EVICTING -> FREE` and maintain six invariants:

| Id | Invariant | Test |
|---|---|---|
| I1 | A victim is flipped to EVICTING under the lock; concurrent requesters park and miss anew, and half-evicted data is never revived | `test_evict_tombstone` |
| I2 | Concurrent misses of one BlockId issue exactly one pread | `test_loading_dedup` |
| I3 | EIO, short reads and checksum failures return the slot to FREE and hand every waiter the same error | `test_error_propagation` |
| I4 | No lock is held across pread, memcpy, condvar::wait or cudaEventSynchronize | `test_lock_discipline` |
| I5 | O_DIRECT is fail-loud and never silently degrades to buffered | `test_odirect_probe` |
| I6 | A slot with a pending load fan-out is never chosen as a victim | `test_evict_tombstone` |

I4 is enforced at runtime in test builds: every blocking call-out asserts `BlockPool::meta_lock_held_by_current_thread() == false`.

### CUDA lookahead, vision module and the vLLM path

The lookahead scheduler uses two non-blocking CUDA streams (one for H2D, one for compute), a device block pool and a per-slot event, at depths k in {0, 1, 2}: k=0 is synchronous per block, while k>0 enqueues k blocks ahead. Overlap efficiency is `OE = (T_comp + T_io_pipe - T_actual) / T_io_pipe` clamped to [0, 100]. When `T_actual < max(T_comp, T_io_pipe)` the row is flagged `impossible=yes` and treated as timer noise.

The vision module loads an ONNX graph with TensorRT and runs two independent `IExecutionContext` objects in ping-pong through `enqueueV3`, with a serialized engine cache and a content-hashed feature cache. In experiment 8 a 224x224 input passes through a stand-in CNN (not SigLIP) and produces 65536 fp32 values, which is exactly 256 KiB and one whole block, so it reuses the KV store, block pool and XXH64 verification unchanged.

The vLLM connector implements `KVConnectorBase_V1` on both the scheduler and the worker side. The producer writes KV layer by layer, and the consumer's `start_load_kv` runs entirely on one CUDA side stream: a single span preadv, a single strided gather into pinned memory, a persistent device twin, per-layer `copy_` / `index_copy_`, then `wait_event`. The assumed KV layout is `(num_blocks, 2, block_size, 128)` bf16 over 24 layers (the connector is verified against `(blocks, 2, 16, 128)`; one vLLM block across 24 layers is 192 KiB and fits in a 256 KiB block).

## Benchmarks and trace replay

Every number below was measured inside a Win11 + WSL2 Ubuntu 22.04 guest (16 vCPU, 32 GB RAM, ext4 on VHDX, RTX 3080 Laptop 16 GB, CUDA 12.8, TensorRT 11.5, g++ 11.4, CMake 3.31). There is no bare-metal data.

### Storage path, checksum and io_uring

| Experiment | Result | Conditions |
|---|---|---|
| exp0 XXH64 | 4.271 GiB/s single-threaded; extrapolates to 0.936 s for 4 GiB (32K context) | 1 GiB, 5 repeats |
| exp1 O_DIRECT | 3258.9 MiB/s, P50 695.6 us; page-cache delta +4 kB | 1 GiB, 4096 blocks, QD 16 |
| exp1 buffered, cold | 1607.6 MiB/s, P50 1391.5 us, P99.9 26.8 ms | same, page cache cold |
| exp1 buffered, warm | 10201.5 MiB/s (Cached delta +1 048 580 kB) | same |
| exp1b QD x threads | peak 2290.8 MiB/s / 9163 IOPS at QD=64 | 256 blocks x 3 rounds |

On this host's VHDX-backed disk, io_uring delivers less throughput than the pread pool, and the gap widens with queue depth. That is the WSL2 virtual disk stack talking, not physical NVMe:

| QD | pread pool | io_uring | Delta |
|---|---|---|---|
| 16 | 2148.9 MiB/s | 1998.5 MiB/s | -7.0% |
| 32 | 2634.3 MiB/s | 2352.9 MiB/s | -10.7% |
| 64 | 2982.3 MiB/s | 2589.0 MiB/s | -13.2% |

### Lookahead, Mooncake replay and vision

| Experiment | Result | Conditions |
|---|---|---|
| exp2 Path A | 350.24 -> 386.00 MiB/s (k=0 -> k=2) | 512 blocks, 16 threads |
| exp2 Path B | 364.86 -> 384.50 MiB/s | same (cudaHostRegister 512 MiB, VmRSS +524 288 kB) |
| exp2 single-thread memcpy | 51 557 MiB/s (about 5.1 us per block) | 256 KiB |
| exp3 small (I/O bound) | k=0: 75.63 ms (comp 34.54 + io 40.42) -> k=2: 48.41 ms, OE 76.9%, 1.56x | 64 blocks |
| exp3 large (compute bound) | k=0: 288.0 ms -> k=2: 287.9 ms, OE 100%, 1.20x | 288.0 / 36.6 |
| exp3 medium | flagged impossible (faster than the physical lower bound, treated as DVFS noise) | - |

Trace replay uses `kvcache-ai/Mooncake` `FAST25-release/traces/toolagent_trace.jsonl` (4.4 MB, 23 608 requests, 1 180 arrival batches over 3.537 s; the full trace is 183 300 unique blocks, 44.8 GiB). The measured slice is 2 000 requests, 21 548 unique blocks and 256 slots, with a block hit ratio of 0.288:

- 0.02x slow motion: P50 38.58 ms, P99 176.77 ms, P999 218.12 ms.
- 1.0x real time: P50 6027.96 ms with 1999/2000 lag violations; the engine is not built to catch up in real time.
- Pool against a naive serial loop (exp4b): 11.59 s versus 14.26 s (1.23x).

Vision experiments use a stand-in CNN (not SigLIP):

- exp5 feature cache (512 requests, 64 images, capacity 64): 4.95 ms against 41.54 ms (8.39x) at a hit ratio of 0.889, with 58 encodes.
- exp8 frames through the block pool (32 frames, 224x224, 65536 fp32 = 256 KiB per frame): encode 9.37 ms (0.29 ms per frame), cold restore 17.38 ms (0.54 ms per frame), warm restore 1.75 ms (0.05 ms per frame), a cold-to-warm ratio of 5.35x.

## Verification

- Host suites (debug / release / asan / tsan): **11/11** each.
- CUDA + TensorRT build: **13/13**.
- `compute-sanitizer memcheck` (lookahead, vision, exp8): **0 errors**.
- `compute-sanitizer racecheck` (lookahead): **0 hazards, 0 warnings**.
- Invariants I1-I6 each have a named test, and I4 carries a runtime assertion.

## Known limitations

- Restores prefixes only; it does not stream KV per token and does not offload dense decode.
- Blocks are fixed at 256 KiB; 4 KiB random reads above 100K IOPS need an SPDK-class design.
- No durability guarantee: KV is recomputable and only the manifest is written atomically.
- No online admission or eviction policy.
- Every measured number comes from a WSL2 guest with no bare-metal data; it reflects ratios and correctness on this machine.
- The vision encoder is a stand-in CNN, not SigLIP; the 5.35x only shows that sharing the pool works.
- The vLLM connector assumes a `(blocks, 2, 16, 128)` bf16 layout and is verified only on Qwen2.5-0.5B-Instruct (24 layers).
- Asynchronous loading (`is_async=True`) is implemented but disabled by default: on this vLLM version the scheduler self-deadlocks while waiting for the completion signal.

## Build and run

```bash
# Linux; on Windows, scripts/wsl_run.ps1 mirrors the tree to ext4 first
cmake --preset release
cmake --build --preset release
ctest --preset release
```

Presets are release / bench / debug / asan / tsan. `PFKV_ENABLE_CUDA` and `PFKV_ENABLE_TENSORRT` default to off; io_uring needs `liburing-dev`. Stores are produced with `pfkv_ingest`, and the stand-in vision ONNX with `tools/gen_standin_vision_onnx.py`.

## Repository layout

```
PagedFlashKV/
├── CMakeLists.txt / CMakePresets.json   release / bench / debug / asan / tsan
├── .github/workflows/ci.yml             ubuntu-22.04, no GPU, 3 presets
├── LICENSE                              Apache-2.0
├── README.md
├── include/pfkv/                        8 headers
├── src/                                 12 translation units (including lookahead_scheduler.cu,
│                                        io_uring_backend.cpp, trt_vision_cache.cpp)
├── tests/                               13 GTest suites + support fixture
├── benchmarks/                          experiments 0/1/1b/1c/2/3/4/4b/5/6/8/9 and scripts
│   └── results/                         16 CSVs (measurement output)
├── integrations/vllm/                   connector, store implementation, drivers, LMCache config
├── tools/                               offline ingest, XXH64 vector generator, stand-in ONNX
└── scripts/wsl_run.ps1                  mirror the tree to ext4 and run there
```
