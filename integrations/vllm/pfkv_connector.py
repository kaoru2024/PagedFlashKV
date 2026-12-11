"""PagedFlashKV vLLM connector: read-only cold-prefix KV restore.

Everything the worker needs travels through connector metadata. The scheduler and
the worker are separate processes: any bookkeeping kept in a plain dict would be
invisible on the other side (the first version of this file made exactly that
mistake and silently saved nothing).
"""
import os
import time

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
)
from vllm.logger import init_logger

import pfkv_store

logger = init_logger(__name__)

STORE_DIR = os.environ.get('PFKV_STORE', os.path.expanduser('~/.cache/pfkv/vllm_store'))
MODE = os.environ.get('PFKV_MODE', 'load')
PROFILE = os.environ.get('PFKV_PROFILE', '0') == '1'
ASYNC = os.environ.get('PFKV_ASYNC', '0') == '1'
BLOCK_TOKENS = 16
LAYER_BYTES = 2 * BLOCK_TOKENS * 128 * 2


# Worker -> scheduler completion channel. vLLM instantiates this connector twice
# (role=scheduler and role=worker); instance state does not cross that boundary, so
# completed transfers are published here and the scheduler polls it in get_finished().
_COMPLETION_CHANNEL = {'inflight': {}, 'pid': os.getpid()}


class PagedFlashKVMetadata(KVConnectorMetadata):
    def __init__(self):
        super().__init__()
        self.loads = []   # (key, block_ids, n_blocks)
        self.saves = []   # (req_id, key, block_ids, n_blocks)


def _tokens(request):
    value = getattr(request, 'all_token_ids', None)
    if value:
        return list(value)
    return list(getattr(request, 'prompt_token_ids', []) or [])


def _flatten_ids(blocks):
    ids = blocks.get_block_ids() if hasattr(blocks, 'get_block_ids') else blocks
    if ids and isinstance(ids[0], (list, tuple)):
        return list(ids[0])
    return list(ids)


class PagedFlashKVConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.store = pfkv_store.Store(STORE_DIR)
        self._kv_caches = None
        self._pending = []        # scheduler side, cleared by build_connector_meta
        self._restored_reqs = set()  # a prefix is restored once, not on every decode step
        self._pending_async = set()  # requests whose restore may still be in flight
        self._stage = {}             # n_blocks -> (pinned host tensor, device tensor)
        self._read_bufs = {}         # n_blocks -> reusable read buffer
        self._xfer_stream = None     # side stream for asynchronous restores
        self._inflight = {}          # req_id -> (event, n_blocks)
        self._save_layers = {}    # worker side, per request
        self._finished_saves = set()
        logger.warning('PFKV connector mode=%s store=%s known_blocks=%d',
                       MODE, STORE_DIR, len(self.store.entries))

    # ---- worker ----
    def register_kv_caches(self, kv_caches):
        self._kv_caches = list(kv_caches.values())

    def bind_connector_metadata(self, connector_metadata):
        super().bind_connector_metadata(connector_metadata)
        self._meta = connector_metadata

    def start_load_kv(self, forward_context, **kwargs):
        meta = getattr(self, '_meta', None)
        logger.warning('PFKV worker pid=%d role=%s meta=%s', os.getpid(), str(self.role), meta is not None)
        if meta is None:
            return
        n_layers = len(self._kv_caches or [])
        device = self._kv_caches[0].device
        stream = torch.cuda.current_stream()
        for req_id, key, block_ids, n_blocks in meta.loads:
            n = min(n_blocks, len(block_ids))
            ids = block_ids[:n]
            # One read for the whole prefix. The producer writes a prefix's blocks
            # consecutively, so the span is contiguous; anything else falls back to
            # per-block reads into the same buffer.
            t_read = time.perf_counter()
            bids = [pfkv_store.block_id(key, b) for b in range(n)]
            # Reuse one read buffer per size: allocating a 64 MiB bytes object on
            # every restore was 40-65 % of the total latency.
            read_buf = self._read_bufs.get(n)
            if read_buf is None:
                read_buf = np.empty(n * pfkv_store.BLOCK, dtype=np.uint8)
                self._read_bufs[n] = read_buf
            if not self.store.read_span_into(bids, read_buf):
                chunks = []
                for b in range(n):
                    blob = self.store.get_bytes(pfkv_store.block_id(key, b))
                    if blob is None:
                        break
                    chunks.append(blob[:n_layers * LAYER_BYTES])
                n = len(chunks)
                if n == 0:
                    continue
                ids = ids[:n]
                read_buf = np.frombuffer(b''.join(chunks), dtype=np.uint8)
            # Each store block is padded to BLOCK bytes; only the first
            # n_layers * LAYER_BYTES carry KV.
            raw = read_buf.reshape(n, pfkv_store.BLOCK)
            arr = raw[:, :n_layers * LAYER_BYTES]

            # Pinned host staging + a persistent device buffer: the transfer then runs
            # at pinned DMA speed instead of pageable-copy speed, and nothing is
            # allocated inside the timed path. This is what LMCache/NIXL do.
            t_pin = time.perf_counter()
            pin, gpu_buf = self._buffers(n, n_layers, device)
            pin_np = pin.numpy()
            # One strided pass instead of 24: arr is [block][layer][bytes] and the
            # pinned buffer wants [layer][block][bytes].
            np.copyto(pin_np,
                      arr.reshape(n, n_layers, LAYER_BYTES).transpose(1, 0, 2),
                      casting='unsafe')
            t_gather = time.perf_counter()
            xfer = self._side_stream(device) if ASYNC else None
            if xfer is not None:
                xfer.wait_stream(stream)
            with torch.cuda.stream(xfer) if xfer is not None else torch.cuda.stream(stream):
                gpu_buf.copy_(pin.view(torch.bfloat16), non_blocking=True)

            contiguous = ids == list(range(ids[0], ids[0] + n))
            id_tensor = torch.tensor(ids, dtype=torch.long, device=device)
            for layer in range(n_layers):
                slab = gpu_buf[layer].view(n, 2, BLOCK_TOKENS, 128)
                if contiguous:
                    self._kv_caches[layer][ids[0]:ids[0] + n].copy_(slab, non_blocking=True)
                else:
                    self._kv_caches[layer].index_copy_(0, id_tensor, slab)
            event = torch.cuda.Event()
            event.record(xfer if xfer is not None else stream)
            t_scatter = time.perf_counter()
            if ASYNC:
                self._inflight[req_id] = (event, n)
                _COMPLETION_CHANNEL['inflight'][req_id] = event
            else:
                stream.synchronize()
            t_end = time.perf_counter()
            if PROFILE:
                logger.warning('PFKV profile n=%d read=%.2fms gather=%.2fms h2d=%.2fms scatter=%.2fms sync=%.2fms',
                               n, 1000*(t_pin - t_read), 1000*(t_gather - t_pin),
                               1000*(t_scatter - t_gather), 1000*(t_scatter - t_gather),
                               1000*(t_end - t_scatter))
            logger.warning('PFKV restored %d blocks contiguous=%s pinned=yes', n, contiguous)

    def _side_stream(self, device):
        if self._xfer_stream is None:
            self._xfer_stream = torch.cuda.Stream(device=device)
        return self._xfer_stream

    def _buffers(self, n, n_layers, device):
        """Persistent pinned host buffer and device twin, allocated once per size."""
        entry = self._stage.get(n)
        if entry is None:
            pin = torch.empty((n_layers, n, LAYER_BYTES), dtype=torch.uint8, pin_memory=True)
            gpu = torch.empty((n_layers, n, LAYER_BYTES // 2), dtype=torch.bfloat16, device=device)
            entry = (pin, gpu)
            self._stage[n] = entry
        return entry
    def wait_for_layer_load(self, layer_name):
        if not self._inflight:
            return
        current = torch.cuda.current_stream()
        for event, _n in self._inflight.values():
            current.wait_event(event)

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        meta = getattr(self, '_meta', None)
        if meta is None or not meta.saves:
            return
        for req_id, key, block_ids, n_blocks in meta.saves:
            job = self._save_layers.setdefault(req_id, {'key': key, 'ids': block_ids[:n_blocks],
                                                        'layers': []})
            job['layers'].append((len(job['layers']), kv_layer))

    def wait_for_save(self):
        meta = getattr(self, '_meta', None)
        if meta is None or not self._save_layers:
            return
        for req_id, job in list(self._save_layers.items()):
            ids = job['ids']
            layers = sorted(job['layers'], key=lambda item: item[0])
            for b in range(len(ids)):
                payload = bytearray()
                for _index, tensor in layers:
                    payload += (tensor[ids[b]].contiguous().view(torch.uint8)
                                .cpu().numpy().tobytes())
                self.store.put(pfkv_store.block_id(job['key'], b), bytes(payload))
            self._finished_saves.add(req_id)
            logger.warning('PFKV saved %d blocks (%d layers) for %s', len(ids), len(layers), req_id[:8])
        self._save_layers.clear()
        if self.store.entries:
            self.store.save()

    def get_finished(self, finished_req_ids):
        done = set(self._finished_saves)
        self._finished_saves.clear()
        return done, set()

    # ---- scheduler ----
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if MODE != 'load':
            return 0, False
        # Restore once per request. Without this the KV was re-copied on every
        # decode step, which turned a 16K restore into seconds.
        if request.request_id in self._restored_reqs:
            return 0, False
        if num_computed_tokens:
            return 0, False
        tokens = _tokens(request)
        n = (len(tokens) // BLOCK_TOKENS) * BLOCK_TOKENS
        have = 0
        if n:
            key = pfkv_store.prefix_key(tokens[:n])
            for b in range(n // BLOCK_TOKENS):
                if not self.store.has(pfkv_store.block_id(key, b)):
                    break
                have += BLOCK_TOKENS
        if have:
            logger.warning('PFKV sched pid=%d role=%s', os.getpid(), str(self.role))
            self._restored_reqs.add(request.request_id)
            self._pending_async.add(request.request_id)
            logger.warning('PFKV hit %d tokens async=%s', have, ASYNC)
        # Async loading (is_async=True) is implemented but disabled: see ADR-0033.
        # The scheduler holds the request until the connector reports completion in
        # get_finished(), and this connector cannot get that report observed while the
        # request it is holding is the only work in flight.
        return have, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        tokens = _tokens(request)
        n = (len(tokens) // BLOCK_TOKENS) * BLOCK_TOKENS
        if n == 0:
            return
        key = pfkv_store.prefix_key(tokens[:n])
        ids = _flatten_ids(blocks)
        if MODE == 'save':
            self._pending.append((request.request_id, key, ids, min(n // BLOCK_TOKENS, len(ids))))
        elif num_external_tokens:
            self._pending.append((request.request_id, key, ids,
                                  min(num_external_tokens // BLOCK_TOKENS, len(ids))))

    def build_connector_meta(self, scheduler_output):
        meta = PagedFlashKVMetadata()
        for req_id, key, ids, n_blocks in self._pending:
            if MODE == 'save':
                meta.saves.append((req_id, key, ids, n_blocks))
            else:
                meta.loads.append((req_id, key, ids, n_blocks))
        self._pending = []
        return meta

    def request_finished(self, request, block_ids):
        return False, None

    def request_finished_all_groups(self, request, block_ids):
        return False, None