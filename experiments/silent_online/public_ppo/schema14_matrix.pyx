# Appended to the unchanged public projection for the private CPU actor.
import numpy as np
from libc.string cimport memcpy


cdef class PackedRow:
    """Immutable ID and FP32 weight bytes, local to one frozen vocabulary."""
    cdef bytes ids, weights
    cdef Py_ssize_t n

    def __init__(self, list terms):
        self.n = len(terms)
        if not self.n:
            raise ValueError("Empty feature row")
        cdef bytearray ids = bytearray(self.n * sizeof(long long))
        cdef bytearray weights = bytearray(self.n * sizeof(float))
        cdef long long[::1] index = memoryview(ids).cast("q")
        cdef float[::1] coefficient = memoryview(weights).cast("f")
        cdef Py_ssize_t j
        for j in range(self.n):
            index[j], coefficient[j] = terms[j]
        self.ids, self.weights = bytes(ids), bytes(weights)


def matrix(list records, record):
    cdef list rows = []
    cdef PackedRow packed
    cdef Py_ssize_t i, width = 0
    for row in records:
        packed = record(tuple(row.items()))
        if packed is None or packed.n <= 0:
            raise ValueError("Invalid cached feature row")
        rows.append(packed)
        if packed.n > width:
            width = packed.n
    ids = np.zeros((len(rows), width), dtype=np.int64)
    weights = np.zeros((len(rows), width), dtype=np.float32)
    cdef long long[:, ::1] index = ids
    cdef float[:, ::1] coefficient = weights
    for i in range(len(rows)):
        packed = rows[i]
        memcpy(&index[i, 0], <const char*>packed.ids, packed.n * sizeof(long long))
        memcpy(&coefficient[i, 0], <const char*>packed.weights, packed.n * sizeof(float))
    return ids, weights
