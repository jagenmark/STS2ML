"""Sparse, bit-preserving transport for private Schema 13 rollout shards."""

import ctypes as C
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import struct
from threading import local

import numpy as np


LIBRARY = Path(__file__).resolve().parents[3] / "artifacts/public-ppo-schema13-wire-deps/schema13_sparse2.dll"
FIELDS = 288
RECORD = 4 + FIELDS * 4
_buffers = local()


@cache
def library():
    path = LIBRARY if LIBRARY.exists() else LIBRARY.with_name("schema13_sparse.dll")
    if not path.exists():
        return None
    try:
        from numpy._core._multiarray_umath import __cpu_features__
    except ImportError:
        return None
    if not __cpu_features__.get("AVX512F"):
        return None
    dll = C.CDLL(str(path))
    dll.pack_board.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t]
    dll.pack_board.restype = C.c_size_t
    dll.expand_fields.argtypes = [C.POINTER(C.c_char_p), C.POINTER(C.c_size_t), C.POINTER(C.c_size_t),
                                  C.c_size_t, C.c_void_p, C.c_size_t]
    dll.expand_fields.restype = C.c_int
    return dll


def pack(raw):
    if not isinstance(raw, bytes):
        raw = bytes(raw)
    n = len(raw)
    required = n + n // 32 + 8
    buf = getattr(_buffers, "out", None)
    if buf is None or len(buf) < required:
        buf = _buffers.out = C.create_string_buffer(1 << required.bit_length())
    written = library().pack_board(raw, n, buf, len(buf))
    if not written:
        raise ValueError("Invalid Schema 13 board")
    return buf[:written]


@dataclass(frozen=True, slots=True)
class SparseFields:
    rows: int
    data: bytes
    dtype = np.dtype(np.float32)

    @property
    def shape(self):
        return self.rows, FIELDS

    def __len__(self):
        return self.rows

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("Expanding sparse fields requires a copy")
        out = np.empty(self.shape, self.dtype)
        expand([self], out)
        return out if dtype is None else out.astype(dtype, copy=False)


def expand(chunks, dest):
    if (not dest.flags.c_contiguous or dest.dtype != np.float32 or not dest.flags.writeable
            or dest.ndim != 2 or dest.shape[1] != FIELDS):
        raise ValueError("Invalid expansion destination")
    n = len(chunks)
    ptrs = (C.c_char_p * n)(*(a.data for a in chunks))
    sizes = (C.c_size_t * n)(*(len(a.data) for a in chunks))
    counts = (C.c_size_t * n)(*(a.rows for a in chunks))
    if library().expand_fields(ptrs, sizes, counts, n, dest.ctypes.data, dest.nbytes):
        raise ValueError("Malformed sparse field stream")


def copy_fields(chunks, dest):
    """Expand live rows directly into the transfer buffer, interleaved with dense auxiliary rows."""
    if not any(isinstance(a, SparseFields) for a in chunks):
        np.concatenate(chunks, out=dest)
        return
    start = pos = 0
    for i, a in enumerate(chunks):
        if not isinstance(a, SparseFields):
            if i != start:
                width = sum(map(len, chunks[start:i]))
                expand(chunks[start:i], dest[pos:pos + width])
                pos += width
            dest[pos:pos + len(a)] = a
            pos += len(a)
            start = i + 1
    if start < len(chunks):
        expand(chunks[start:], dest[pos:])
    elif pos != len(dest):
        raise ValueError("Wrong number of board fields")


@dataclass(frozen=True, slots=True)
class SparseBoard:
    data: bytes

    @classmethod
    def pack(cls, raw):
        return cls(pack(raw))

    @property
    def raw_size(self):
        header = 5 + 2 * struct.unpack_from("<H", self.data, 1)[0]
        return header + RECORD * struct.unpack_from("<I", self.data, header)[0]

    def decode(self, dtype):
        if dtype.itemsize != RECORD or dtype["fields"].shape != (FIELDS,):
            raise ValueError("Wrong Schema 13 record layout")
        try:
            domain, groups, history = struct.unpack_from("<BHH", self.data)
            header = 5 + groups * 2
            n, hlen = struct.unpack_from("<II", self.data, header)
        except struct.error as exc:
            raise ValueError("Truncated sparse header") from exc
        counts = np.frombuffer(self.data, "<u2", count=groups, offset=5)
        offset = header + 8 + 4 * n
        # Each bank has at least one 16-bit mask for every 16 field words.
        if (domain > 1 or n <= history or history + int(counts.sum()) != n or not counts.all()
                or hlen < history * (FIELDS // 8) or offset + hlen + (n - history) * (FIELDS // 8) > len(self.data)):
            raise ValueError("Invalid sparse header")
        ids = np.frombuffer(self.data, "<u2", count=2 * n, offset=header + 8).reshape(n, 2)
        past = np.empty(history, dtype)
        if history:
            past["ids"] = ids[:history]
            past["fields"] = np.asarray(SparseFields(history, self.data[offset:offset + hlen]))
        elif hlen:
            raise ValueError("Unexpected history fields")
        records = {"ids": ids[history:], "fields": SparseFields(n - history, self.data[offset + hlen:])}
        return domain, counts, past, records

    def unpack(self):
        from schema13_features import DTYPE
        _, counts, past, records = self.decode(DTYPE)
        raw = np.empty(len(records["ids"]), DTYPE)
        raw["ids"] = records["ids"]
        raw["fields"] = np.asarray(records["fields"])
        return self.data[:5 + 2 * len(counts)] + past.tobytes() + raw.tobytes()
