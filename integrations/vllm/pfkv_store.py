"""Minimal Python implementation of the documented PagedFlashKV store format.

Proof that the format in include/pfkv/storage_backend.hpp is implementable from
the document alone: 36-byte header, 32-byte entries, LE byte order, XXH64 digests.
"""
import os
import struct

import xxhash

MAGIC = b'TAKTKVM1'
VERSION = 1
BLOCK = 256 * 1024


def xxh64(data, seed=0):
    return xxhash.xxh64(data, seed=seed).intdigest()


class Store:
    def __init__(self, path):
        self.path = path
        self.data_path = os.path.join(path, 'blocks.dat')
        self.manifest_path = os.path.join(path, 'manifest.bin')
        os.makedirs(path, exist_ok=True)
        self.entries = {}  # id -> (offset, digest)
        if os.path.exists(self.manifest_path):
            self._load()

    def _load(self):
        with open(self.manifest_path, 'rb') as f:
            blob = f.read()
        magic, version, block_size, count = struct.unpack_from('<8sIQQ', blob, 0)
        assert magic == MAGIC, magic
        assert version == VERSION, version
        assert block_size == BLOCK, block_size
        pos = 36
        for _ in range(count):
            bid, offset, digest, _flags, _res = struct.unpack_from('<QQQII', blob, pos)
            self.entries[bid] = (offset, digest)
            pos += 32

    def save(self):
        items = sorted(self.entries.items())
        header = struct.pack('<8sIQQ', MAGIC, VERSION, BLOCK, len(items))
        header_digest = struct.pack('<Q', xxh64(header))
        body = b''.join(struct.pack('<QQQII', bid, off, dig, 1, 0) for bid, (off, dig) in items)
        payload = header + header_digest + body + struct.pack('<Q', xxh64(body))
        with open(self.manifest_path + '.tmp', 'wb') as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(self.manifest_path + '.tmp', self.manifest_path)

    def put(self, bid, payload):
        assert len(payload) <= BLOCK
        offset = len(self.entries) * BLOCK
        blob = payload + b'\x00' * (BLOCK - len(payload))
        with open(self.data_path, 'r+b' if os.path.exists(self.data_path) else 'wb') as f:
            f.seek(offset)
            f.write(blob)
        self.entries[bid] = (offset, xxh64(payload))

    def get(self, bid):
        item = self.entries.get(bid)
        if item is None:
            return None
        offset, digest = item
        with open(self.data_path, 'rb') as f:
            f.seek(offset)
            payload = f.read(BLOCK)
        return payload[:192 * 1024], digest

    def get_bytes(self, bid):
        item = self.entries.get(bid)
        if item is None:
            return None
        offset, _digest = item
        handle = getattr(self, '_fh', None)
        if handle is None:
            handle = open(self.data_path, 'rb')
            self._fh = handle
        handle.seek(offset)
        return handle.read(BLOCK)

    def get_span(self, bids):
        """Reads a run of consecutively stored blocks in one go."""
        try:
            offsets = [self.entries[b][0] for b in bids]
        except KeyError:
            return None
        if not offsets:
            return None
        if offsets != list(range(offsets[0], offsets[0] + len(offsets) * BLOCK, BLOCK)):
            return None
        handle = getattr(self, '_fh', None)
        if handle is None:
            handle = open(self.data_path, 'rb')
            self._fh = handle
        handle.seek(offsets[0])
        return handle.read(len(offsets) * BLOCK)

    def fd(self):
        """Keeps one read-only fd open: opening per block was measurable."""
        if getattr(self, '_fd', None) is None:
            self._fd = os.open(self.data_path, os.O_RDONLY)
        return self._fd

    def span_offsets(self, bids):
        try:
            offsets = [self.entries[b][0] for b in bids]
        except KeyError:
            return None
        if not offsets:
            return None
        if offsets != list(range(offsets[0], offsets[0] + len(offsets) * BLOCK, BLOCK)):
            return None
        return offsets[0]

    def read_span_into(self, bids, buffer):
        """preadv into a caller-owned buffer: no 64 MiB allocation per restore."""
        start = self.span_offsets(bids)
        if start is None:
            return False
        need = len(bids) * BLOCK
        if buffer.nbytes < need:
            return False
        view = memoryview(buffer)[:need]
        got = os.preadv(self.fd(), [view], start)
        return got == need

    def has(self, bid):
        return bid in self.entries


def prefix_key(token_ids):
    payload = struct.pack('<%dI' % len(token_ids), *token_ids)
    return xxh64(payload, 0)


def block_id(key, index):
    return xxh64(struct.pack('<Q', key), index + 1)