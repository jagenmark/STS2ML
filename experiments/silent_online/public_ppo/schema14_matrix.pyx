# Appended to the unchanged public projection for the private CPU actor.
import numpy as np
from cpython.bytes cimport PyBytes_FromStringAndSize, PyBytes_AS_STRING
from cpython.dict cimport PyDict_Next
from cpython.ref cimport PyObject, Py_INCREF
from cpython.tuple cimport PyTuple_New, PyTuple_SET_ITEM
from libc.stdint cimport int32_t, uint16_t
from libc.string cimport memcpy


cdef inline tuple _flat_key(dict d):
    """Field order and values are unchanged. Keep one tuple per record."""
    cdef Py_ssize_t n = len(d), pos = 0, i = 0
    cdef PyObject *k
    cdef PyObject *v
    cdef tuple out = PyTuple_New(2 * n)
    while PyDict_Next(d, &pos, &k, &v):
        Py_INCREF(<object>k)
        Py_INCREF(<object>v)
        PyTuple_SET_ITEM(out, i, <object>k)
        PyTuple_SET_ITEM(out, i+1, <object>v)
        i += 2
    return out


cdef class PackedRow:
    """Immutable ID and FP32 weight bytes, local to one frozen vocabulary."""
    cdef bytes ids, weights, ids16, ids32
    cdef Py_ssize_t n
    cdef bint fit_u16

    def __init__(self, list terms):
        self.n = len(terms)
        if not self.n:
            raise ValueError("Empty feature row")
        # Fill fresh, unpublished buffers directly. Never mutate cached bytes.
        cdef bytes ids = PyBytes_FromStringAndSize(NULL, self.n * sizeof(long long))
        cdef bytes weights = PyBytes_FromStringAndSize(NULL, self.n * sizeof(float))
        cdef bytes ids32 = PyBytes_FromStringAndSize(NULL, self.n * sizeof(int32_t))
        cdef long long* index = <long long*>PyBytes_AS_STRING(ids)
        cdef float* coefficient = <float*>PyBytes_AS_STRING(weights)
        cdef int32_t* idx32 = <int32_t*>PyBytes_AS_STRING(ids32)
        cdef uint16_t* idx16
        cdef bytes ids16
        cdef Py_ssize_t j
        cdef long long v
        cdef bint u16 = True
        for j in range(self.n):
            v, coefficient[j] = terms[j]
            if v < 0 or v > 2147483647:
                raise ValueError('Invalid feature ID')
            index[j] = v
            idx32[j] = <int32_t>v
            if v > 65535:
                u16 = False
        self.ids, self.weights, self.ids32 = ids, weights, ids32
        self.fit_u16 = u16
        if u16:
            ids16 = PyBytes_FromStringAndSize(NULL, self.n * sizeof(uint16_t))
            idx16 = <uint16_t*>PyBytes_AS_STRING(ids16)
            for j in range(self.n):
                idx16[j] = <uint16_t>index[j]
            self.ids16 = ids16
        else:
            self.ids16 = None


def matrix(list records, record):
    cdef list rows = []
    cdef PackedRow packed
    cdef Py_ssize_t i, width = 0, hits = 0
    cdef object cache_obj = getattr(record, "cache", None)
    cdef dict cache = <dict>cache_obj if type(cache_obj) is dict else None
    cdef tuple key
    cdef object miss = getattr(record, "pack_miss", None)
    for row in records:
        if cache is not None and miss is not None and type(row) is dict:
            key = _flat_key(<dict>row)
            packed = cache.get(key)
            if packed is not None:
                hits += 1
            else:
                packed = miss(key, row)
        else:
            packed = record(tuple(row.items()))
        if packed is None or packed.n <= 0:
            raise ValueError("Invalid cached feature row")
        rows.append(packed)
        if packed.n > width:
            width = packed.n
    if hits:
        record._hits += hits
    ids = np.zeros((len(rows), width), dtype=np.int64)
    weights = np.zeros((len(rows), width), dtype=np.float32)
    cdef long long[:, ::1] index = ids
    cdef float[:, ::1] coefficient = weights
    for i in range(len(rows)):
        packed = rows[i]
        memcpy(&index[i, 0], <const char*>packed.ids, packed.n * sizeof(long long))
        memcpy(&coefficient[i, 0], <const char*>packed.weights, packed.n * sizeof(float))
    return ids, weights


def matrix_with_flat(list records, record):
    cdef list rows = []
    cdef PackedRow packed
    cdef Py_ssize_t i, width = 0, total = 0, pos = 0, n_rows, hits = 0
    cdef bint all_u16 = True
    cdef object cache_obj = getattr(record, "cache", None)
    cdef dict cache = <dict>cache_obj if type(cache_obj) is dict else None
    cdef tuple key
    cdef object miss = getattr(record, "pack_miss", None)
    for row in records:
        if cache is not None and miss is not None and type(row) is dict:
            key = _flat_key(<dict>row)
            packed = cache.get(key)
            if packed is not None:
                hits += 1
            else:
                packed = miss(key, row)
        else:
            packed = record(tuple(row.items()))
        if packed is None or packed.n <= 0:
            raise ValueError("Invalid cached feature row")
        rows.append(packed)
        if packed.n > width:
            width = packed.n
        total += packed.n
        if not packed.fit_u16:
            all_u16 = False
    if hits:
        record._hits += hits
    n_rows = len(rows)
    ids = np.zeros((n_rows, width), dtype=np.int64)
    weights = np.zeros((n_rows, width), dtype=np.float32)
    lengths = np.empty(n_rows, dtype=np.int32)
    flat_weights = np.empty(total, dtype=np.float32)
    cdef long long[:, ::1] index = ids
    cdef float[:, ::1] coefficient = weights
    cdef int32_t[::1] len_view = lengths
    cdef float[::1] fw_view = flat_weights
    cdef uint16_t[::1] fi16_view
    cdef int32_t[::1] fi32_view
    if all_u16:
        flat_ids = np.empty(total, dtype=np.uint16)
        fi16_view = flat_ids
        for i in range(n_rows):
            packed = rows[i]
            memcpy(&index[i, 0], <const char*>packed.ids, packed.n * sizeof(long long))
            memcpy(&coefficient[i, 0], <const char*>packed.weights, packed.n * sizeof(float))
            memcpy(&fi16_view[pos], <const char*>packed.ids16, packed.n * sizeof(uint16_t))
            memcpy(&fw_view[pos], <const char*>packed.weights, packed.n * sizeof(float))
            len_view[i] = <int32_t>packed.n
            pos += packed.n
    else:
        flat_ids = np.empty(total, dtype=np.int32)
        fi32_view = flat_ids
        for i in range(n_rows):
            packed = rows[i]
            memcpy(&index[i, 0], <const char*>packed.ids, packed.n * sizeof(long long))
            memcpy(&coefficient[i, 0], <const char*>packed.weights, packed.n * sizeof(float))
            memcpy(&fi32_view[pos], <const char*>packed.ids32, packed.n * sizeof(int32_t))
            memcpy(&fw_view[pos], <const char*>packed.weights, packed.n * sizeof(float))
            len_view[i] = <int32_t>packed.n
            pos += packed.n
    return ids, weights, flat_ids, flat_weights, lengths
