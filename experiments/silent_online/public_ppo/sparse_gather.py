"""Batch collation for immutable, validated Schema 13 documents.

The native path only builds the same 16 input tensors as schema10_features.
Pooling, deck and attention plans still use the shared implementations.
"""

import ctypes as C
import math

import numpy as np

from sparse_wire import FIELDS, SparseBoard, library

_lib = library()
_size = C.c_size_t
_ptr = C.c_void_p
AVAILABLE = hasattr(_lib, "batch_counts")
if AVAILABLE:
    _lib.batch_counts.argtypes = [_ptr, _ptr]
    _lib.batch_layout.argtypes = [_ptr] * 3 + [_size] * 8 + [_ptr]
    _lib.batch_fields.argtypes = [_ptr] * 3 + [_size] * 3 + [_ptr, _size]


class _Source(C.Structure):
    _fields_ = [(name, _ptr) for name in ("boards", "sizes", "actions", "lengths", "offsets", "priors")]
    _fields_ += [("rows", _size), ("choices", _size)]


class FieldPlane:
    dtype = np.dtype(np.float32)

    def __init__(self, batch, indices, plane, shape):
        self.batch = batch
        self.indices = indices
        self.plane = plane
        self.shape = shape
        self.nbytes = math.prod(shape) * self.dtype.itemsize

    def fill(self, dest):
        if (dest.shape != self.shape or dest.dtype != self.dtype
                or not dest.flags.c_contiguous or not dest.flags.writeable):
            raise ValueError("Invalid minibatch destination")
        past = self.shape[1] if self.plane == 6 else 0
        if _lib.batch_fields(C.byref(self.batch._source), self.indices.ctypes.data, self.batch._counts.ctypes.data,
                             len(self.indices), self.plane, past, dest.ctypes.data, dest.nbytes):
            raise ValueError("Invalid field plane")
        return dest


class SparseBatch:
    def __init__(self, rows):
        boards = [bytes(r[0].data) if isinstance(r[0], SparseBoard) else SparseBoard.pack(r[0]).data for r in rows]
        choices = [bytes(doc) for row in rows for doc in row[1]]
        counts = [len(row[1]) for row in rows]
        if any(len(row[2]) != n for row, n in zip(rows, counts, strict=True)):
            raise ValueError("Incorrect prior count")
        # c_char_p arrays hold all binary bytes objects alive. Always use
        # explicit lengths, since both boards and actions contain NULs.
        self._boards = (C.c_char_p * len(boards))(*boards)
        self._actions = (C.c_char_p * len(choices))(*choices)
        self._sizes = np.fromiter(map(len, boards), dtype=np.uintp, count=len(boards))
        self._lengths = np.fromiter(map(len, choices), dtype=np.uintp, count=len(choices))
        self._offsets = np.cumsum([0, *counts], dtype=np.int64)
        self._priors = np.concatenate([r[2] for r in rows], dtype=np.float32)
        if self._priors.shape != (len(choices),):
            raise ValueError("Invalid priors")
        self._source = _Source(C.addressof(self._boards), self._sizes.ctypes.data,
                               C.addressof(self._actions), self._lengths.ctypes.data,
                               self._offsets.ctypes.data, self._priors.ctypes.data,
                               len(boards), len(choices))
        self._counts = np.empty((len(rows), 7), np.int64)
        if _lib.batch_counts(C.byref(self._source), self._counts.ctypes.data):
            raise ValueError("Invalid sparse batch")
        for array in (self._offsets, self._priors, self._counts, self._lengths, self._sizes):
            array.flags.writeable = False

    def map_select_mask(self, role):
        return self._counts[:, 6] == role

    def token_counts(self, live):
        return self._counts[:live, 1:3]

    def collate(self, indices, transfer):
        from schema11_features import pooling_plan
        from schema13_features import deck_plan

        ix = np.array(indices, dtype=np.int64, copy=True, order="C")
        if ix.ndim != 1 or not len(ix) or ix.min() < 0 or ix.max() >= len(self._counts):
            raise ValueError("Invalid minibatch indices")
        ix.flags.writeable = False
        counts = self._counts[ix]
        tokens, _, records, commands, candidates = map(int, counts[:, 1:6].sum(0))
        groups, past, _, choices = map(int, counts[:, 1:5].max(0))
        past = max(1, past)
        rows = len(ix)

        def fields(plane, *shape):
            block = FieldPlane(self, ix, plane, (*shape, FIELDS))
            return block if transfer else block.fill(np.empty(block.shape, block.dtype))

        data = (
            np.empty((records, 2), np.int64), fields(1, records), np.empty(tokens + 1, np.int64),
            np.zeros((rows, groups), np.int64), np.zeros((rows, groups), bool),
            np.zeros((rows, past, 2), np.int64), fields(6, rows, past), np.zeros((rows, past), bool),
            np.empty((candidates, 2), np.int64), fields(9, candidates), np.empty(commands + 1, np.int64),
            np.empty((commands, 3), np.int64), np.zeros((rows, choices), np.int64),
            np.zeros((rows, choices), bool), np.empty(rows, bool), np.full((rows, choices), -1e6, np.float32),
        )
        out = (_ptr * len(data))(*(None if isinstance(a, FieldPlane) else a.ctypes.data for a in data))
        if _lib.batch_layout(C.byref(self._source), ix.ctypes.data, self._counts.ctypes.data, rows,
                             groups, past, choices, records, commands, tokens, candidates, out):
            raise ValueError("Invalid minibatch layout")
        return deck_plan((*data, *pooling_plan(data[0][:, 0], data[2])))
