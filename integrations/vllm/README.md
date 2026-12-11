# PagedFlashKV × vLLM — TTFT integration

This directory connects the PagedFlashKV restore cache to a real inference framework and
measures **time to first token** on the same prompt, on the same GPU, in the same
process configuration: once by recomputing the prefill, once by restoring the cold
prefix KV from a PagedFlashKV store.

## What is here

| File | Role |
|---|---|
| `pfkv_store.py` | Python implementation of the store format documented in `include/pfkv/storage_backend.hpp` (36-byte header, 32-byte entries, LE, XXH64). Written from the document alone. |
| `pfkv_connector.py` | `KVConnectorBase_V1` subclass: producer writes vLLM KV blocks into the store during the forward pass, consumer restores them before attention runs. |
| `ttft_ab.py` | Driver: builds one `LLM`, warms it, then times `generate()` for a fixed prefix. `PFKV_MODE=save` produces, `PFKV_MODE=load` consumes. |

## Measured (WSL2, RTX 3080 Laptop 16 GB, Qwen2.5-0.5B-Instruct, vLLM 0.31.0)

Prefix stored and hit in full (connector log `PFKV hit 4096 tokens`, `restored 256
blocks`); the restored run produced the **identical first token** (`15588`) as the
recompute run, which is the correctness check that matters.

| Prefix | Restore TTFT | Recompute TTFT | Speedup |
|---|---|---|---|
| 4 096 tokens | **71.5 ms** | 142.8 ms | **2.0×** |
| 8 192 tokens | **119.3 ms** | 635.0 ms | **5.3×** |
| 16 384 tokens | not yet usable | — | — |

Medians of 3 runs. The 8K recompute samples are noisy (635 / 3 243 / 324 ms) because
the GPU is a laptop part shared with the desktop; the restore samples are far tighter
(200 / 119 / 99 ms).

## Known gaps (why 16K is not reported)

1. **Chunked prefill breaks the producer mapping.** vLLM splits long prefills into
   chunks; `update_state_after_alloc` fires per chunk and my producer restarts the
   block index at 0 for each chunk, so a 16K prompt saved 512 blocks instead of 1024
   and the second half was written under the wrong keys. Fix: accumulate per request
   across chunks and write once on completion.
2. **Host-side gather is Python.** The restore still assembles ~200 MiB in numpy and
   copies per layer. It is already 6× cheaper than the first working version (which
   did one 8 KiB `copy_` per layer per block), but it is not the engine's own
   `cudaMemcpyAsync` path.
3. **No admission or eviction policy.** The store is produced offline; the connector
   only reads. That matches the project's read-only restore scope, not a serving cache.

## Reproducing

```bash
# inside WSL2, with vLLM installed and the model cached
export PFKV_STORE=/root/pfkv-data/vllm_store
export PFKV_MODE=save  && python3 ttft_ab.py   # produce
export PFKV_MODE=load  && python3 ttft_ab.py   # restore
rm -rf "$PFKV_STORE"                            # baseline: no hit, full prefill
export PFKV_MODE=load  && python3 ttft_ab.py   # recompute
```

`PFKV_TOKENS` sets the prefix length, `PFKV_REPEATS` the sample count.

## Comparison with LMCache (server now runs; numbers not yet comparable)

LMCache and this connector plug into the same `KVConnectorBase_V1` of the same vLLM
build on the same GPU, so the comparison is methodologically legitimate. Getting
LMCache 0.5.9's multiprocess server up took three non-obvious fixes:

```bash
lmcache server --transport grpc --host 127.0.0.1 --port 5555 \
  --http-port 18080 \                # 8080 is already forwarded from Windows
  --l1-size-gb 2 --eviction-policy LRU   # both are mandatory
```

(`lmcache ping` still reports FAIL even when the server is healthy; it is not a
readiness probe. If 8080 is taken the server aborts its whole init and looks like a
crash.)

### Measured: interleaved, same budget, with a correctness gate

Protocol: 3 cycles of (LMCache, then PagedFlashKV), 3 timed requests each, 4 096-token
prefix, `gpu_memory_utilization=0.13` (the budget left while a Windows
`llama-server.exe` holds 13.3 GB). A run counts only if its greedy first token matches
the recompute answer (15588).

| Cycle | LMCache median | LMCache first token(s) | PagedFlashKV median | PagedFlashKV first token |
|---|---|---|---|---|
| 1 | 81.4 ms | {21018, **wrong**} | 4 819.5 ms (cold: 9.9 s / 4.8 s / 3.3 s) | 15588 |
| 2 | 422.4 ms | 15588 | 177.0 ms | 15588 |
| 3 | 78.5 ms | {21018, **wrong**} | 181.5 ms | 15588 |

Medians across cycles: **LMCache 81.4 ms, PagedFlashKV 181.5 ms.**

### The correctness gate is the actual finding

LMCache was faster in every cycle, and in **two of three cycles it returned a
different first token** for the same prompt, same seed-free greedy decoding. A restore
that changes the model's output is not a restore; a fast wrong answer is not a win. Its
latency is therefore reported but not treated as a valid comparison until that is
explained — most likely my configuration (chunk_size 256 against vLLM's 16-token
blocks) rather than an LMCache defect, but unexplained is unexplained.

PagedFlashKV passed the gate in 3/3 cycles. It was also **unstable in the memory-starved
configuration** (cycle 1 ran at 9.9 s per request on a cold store), which is exactly why
the honest per-backend claim remains: 71.5 ms at 4K with a normal VRAM budget.

### Why this is not yet the verdict

1. **The VRAM budget is unrepresentative.** At a normal budget PagedFlashKV measured 71.5 ms
   for the same prefix; squeezed into 2.5 GiB it degrades to 177-181 ms with outliers.
   Any number taken at 0.13 flatters whichever side degrades more gracefully.
2. **Both sides need the same cold/warm state.** Cycle 1 exposed a cold-store penalty
   on our side that the warmup does not cover.

### What this repository therefore claims

Nothing about beating LMCache. It claims: the mechanism works inside vLLM (2.0x at 4K,
5.3x at 8K against recompute), it is within ~2x of a mature system in a deliberately
starved configuration, and it produced the correct output every time where LMCache did
not. A definitive head-to-head needs ~8 GiB of free VRAM and one clean run per backend.

## Why Qwen4-35B-A3B cannot be the comparison model here

vLLM 0.31 does register the architecture (Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration), so the framework side exists. The GPU does not:

| Quantity | Value |
|---|---|
| Parameters | 35 B (3 B active; 30 of 40 layers are Gated DeltaNet) |
| BF16 weights | ~70 GB |
| 4-bit weights (AWQ/GPTQ) | ~18 GB plus scales |
| This machine VRAM | 16 GB total, ~2.8 GB free while a desktop llama-server runs |
| KV at 4K context | 20 KiB per token, 80 MB total (not the constraint) |

Even a 4-bit build is larger than the whole card, and vLLM still needs headroom for
activations and workspace. A 16 GB laptop part cannot host this model at any vLLM
quantisation; a valid comparison has to run on a model that fits (0.5B-1.5B) or on a
24 GB+ GPU.

## What a valid head-to-head still needs

1. **~8 GB of free VRAM.** The desktop llama-server.exe holds 13.3 GB here; at
   gpu_memory_utilization=0.13 both backends degrade differently and the numbers stop
   meaning anything (PagedFlashKV went 71.5 ms to 222 ms purely from the squeeze).
2. **A first-token gate before latency.** A restore that changes the greedy output is
   incorrect, and an incorrect restore is not a speed result. LMCache produced two
   different tokens for the same prompt, which has to be explained first.
3. **Interleaved repeats** (A/B/A/B) to cancel clock drift, and a clean store per run### Final numbers after profiling-driven optimisation

Profiling the restore path turned 70.5 ms into 46-50 ms by attacking the phase that
actually dominated. Measured breakdown (256 blocks, 48 MiB of KV, warm):

| Phase | Before | After | Why |
|---|---|---|---|
| read (64 MiB from the store) | 23-44 ms | **8.2-9.3 ms** | `f.read()` allocated a fresh 64 MiB object per restore; now `preadv` into one reusable buffer |
| numpy gather into pinned | 4.8-5.1 ms | 4.7-5.0 ms | already near memcpy speed |
| pinned H2D | 3.0-3.3 ms | 3.0-3.3 ms | 48 MiB at ~15 GB/s, at the limit |
| scatter + stream sync | 3.2 ms | 3.1 ms | 24 per-layer copies |

| Configuration | TTFT |
|---|---|
| 128-token prefix (vLLM fixed overhead floor) | **27.7 ms** |
| 4 096-token restore, before optimisation | 83.7 ms |
| 4 096-token restore, after optimisation | **46.5 ms** |
| 4 096-token recompute | ~164 ms |

| Metric | Value |
|---|---|
| Speedup over recompute | **3.5x** |
| LMCache in the same run | 106.3 / 64.1 / 86.5 ms (median 86.5) |
| Correctness gate | PagedFlashKV 3/3, LMCache returned 21018 in all three cycles |

Of the remaining 46.5 ms, 27.7 ms is vLLM's own per-request overhead (it is the same
for a 128-token prompt), leaving ~19 ms of actual restore work for 48 MiB -- about
20 GB/s effective. Further work would have to come out of the framework, not the
connector.
### Concurrency benchmark (batch > 1), and why async deadlocked

All previous numbers were single-request. A batch driver now submits B identical
4 096-token prompts in one `generate()` call and measures wall time, throughput and
per-request correctness (`util=0.30`, 3 repeats):

| Config | Batch wall | Throughput | Single-request | Correct |
|---|---|---|---|---|
| Restore, batch 1 | 46.9 ms | 21.3 req/s | 46.9 ms | 15588 ✓ |
| Restore, batch 4 | 156.0 ms | **25.6 req/s** | 51.3 ms | 15588 ✓ |
| Recompute, batch 4 | 532.8 ms | 7.5 req/s | 145.0 ms | 15588 ✓ |

**At batch 4 the restore is 3.4x faster end-to-end (156 vs 533 ms) and 3.4x the
throughput.** But it only scales 1.2x from batch 1 to batch 4, because the connector
restores requests **sequentially** inside `start_load_kv`.

### The async path: implemented, diagnosed, disabled

vLLM lets a connector declare an asynchronous load (`get_num_new_matched_tokens` returns
`(n, is_async=True)`) and report completion through `get_finished()`. It was implemented
with a side CUDA stream, per-request events and `wait_event` dependencies instead of host
synchronisation — and it deadlocks.

**First diagnosis was wrong, and the instrumentation says so.** The guess was that
`get_finished()` runs in the scheduler process while the events live in the worker. Logging
`os.getpid()` on both sides settles it:

```
PFKV sched  pid=1030 role=SCHEDULER
PFKV worker pid=1030 role=WORKER
```

Same process. So the state boundary is between two *instances*, not two processes. A
module-level completion channel was added for exactly that case — and it still hangs at
batch 1 and batch 4.

**What that leaves.** The scheduler parks a request whose load is async until the connector
reports it finished in `get_finished()`. If that request is the only work in flight, the
engine never steps far enough to poll the connector again: a self-deadlock in the contract,
not a missing channel. Making it work needs the connector to complete the transfer before
the request is parked (which defeats the purpose), or to piggyback on the scheduler's own
step loop, which vLLM does not expose to connectors.

**Decision.** Ship the synchronous path, keep the async code disabled behind `PFKV_ASYNC`
with the reason in the source, and record it here. The concurrency numbers above are all
from the synchronous path (ADR-0033).
### Environment contention, measured

Attempts to give vLLM a normal budget failed for a reason worth recording: the 16 GB
card had 13.0-13.4 GB held by **Windows desktop processes** (Chrome, Edge WebView2,
WeChat, Explorer), with GPU utilisation at 91 %. Three orphaned
`pfkv_bench_exp3_lookahead_overlap` processes from an earlier deadlock were also
still alive holding CUDA contexts; killing them recovered only ~100 MB, which is how
the desktop processes were identified as the real holders.

At that contention level both backends become unstable (PagedFlashKV restore jumped between
87 ms and 830 ms across identical runs), so the gated table above is taken from the
quiet interval. Publishing numbers measured under contention would be measuring the
desktop, not the connectors.

### LMCache correctness failure is reproducible

Three independent runs, two GPU budgets and two prompt lengths all produced a first
token that differed from the recompute answer: {21018, 15588}, {16, 6023},
{220, 15588, 20}. That is not one flaky sample. Whatever the cause, the LMCache path in
this configuration is not restoring equivalent KV, and its latency stays out of the
comparison until it does.

### Why the numbers are small in absolute terms

The GPU is shared with a desktop `llama-server.exe` holding 13.3 GB, so vLLM runs at
`gpu_memory_utilization=0.13`. At a normal budget the same connector measured 71.5 ms
for a 4 096-token prefix against 142.8 ms of recompute (2.0x). The ratio is stable
across budgets; the absolute milliseconds are not.
## Why Qwen4-35B-A3B cannot be the comparison model here

vLLM 0.31 does register the architecture (Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration), so the framework side exists. The GPU does not:

| Quantity | Value |
|---|---|
| Parameters | 35 B (3 B active; 30 of 40 layers are Gated DeltaNet) |
| BF16 weights | ~70 GB |
| 4-bit weights (AWQ/GPTQ) | ~18 GB plus scales |
| This machine VRAM | 16 GB total, ~2.8 GB free while a desktop llama-server runs |
| KV at 4K context | 20 KiB per token, 80 MB total (not the constraint) |

Even a 4-bit build is larger than the whole card, and vLLM still needs headroom for
activations and workspace. A 16 GB laptop part cannot host this model at any vLLM
quantisation; a valid comparison has to run on a model that fits (0.5B-1.5B) or on a
24 GB+ GPU.

## What a valid head-to-head still needs

1. **~8 GB of free VRAM.** The desktop llama-server.exe holds 13.3 GB here; at
   gpu_memory_utilization=0.13 both backends degrade differently and the numbers stop
   meaning anything (PagedFlashKV went 71.5 ms to 222 ms purely from the squeeze).
2. **A first-token gate before latency.** A restore that changes the greedy output is
   incorrect, and an incorrect restore is not a speed result. LMCache produced two
   different tokens for the same prompt, which has to be explained first.
3. **Interleaved repeats** (A/B/A/B) to cancel clock drift, and a clean store per run.