# cython: language_level=3, cdivision=True
"""Canonical JSON bytes for the private CPython 3.14 response-digest path.

The caller supplies a decoded, lane-local JSON tree. Every value is serialized
again on every call. Return None for the pinned serializer on unsupported data.
"""

from json.encoder import encode_basestring_ascii as quote

cimport cython
from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
from cpython.dict cimport PyDict_Next
from cpython.long cimport PyLong_AsLongAndOverflow
from cpython.object cimport PyObject, PyObject_Hash
from cpython.ref cimport Py_XINCREF, Py_XDECREF
from cpython.tuple cimport PyTuple_GET_ITEM
from cpython.unicode cimport PyUnicode_CheckExact, PyUnicode_Compare, PyUnicode_DATA
from libc.math cimport isfinite
from libc.stdint cimport uint64_t
from libc.string cimport memcpy

cdef extern from "Python.h":
    int PyUnicode_IS_ASCII(object)

DEF LIMIT = 65536
DEF WIDTH = 64
DEF SLOTS = 2048


@cython.final
cdef class Plan:
    cdef tuple keys
    cdef bytes labels
    cdef unsigned char order[WIDTH]
    cdef unsigned int ends[WIDTH]


@cython.final
cdef class Encoder:
    cdef dict fields, strings
    cdef list recent
    cdef char buf[LIMIT]
    cdef int used
    cdef bint busy

    def __cinit__(self):
        self.fields = {}
        self.recent = [None] * SLOTS
        self.strings = {}

    cdef inline bint put(self, const char* data, Py_ssize_t n) noexcept:
        if n > LIMIT - self.used:
            return False
        memcpy(self.buf + self.used, data, n)
        self.used += <int>n
        return True

    cdef inline bint byte(self, char c) noexcept:
        if self.used >= LIMIT:
            return False
        self.buf[self.used] = c
        self.used += 1
        return True

    cdef inline bint integer(self, object value) except -1:
        cdef int overflow = 0
        cdef long x = PyLong_AsLongAndOverflow(value, &overflow)
        cdef unsigned long n
        cdef char digits[24]
        cdef int i = 24
        if overflow:
            return False
        if 0 <= x < 10:
            return self.byte(<char>(x + 48))
        # Negate in unsigned arithmetic to handle LONG_MIN.
        n = <unsigned long>x if x >= 0 else 0 - <unsigned long>x
        while n:
            i -= 1
            digits[i] = <char>((n % 10) + 48)
            n //= 10
        if x < 0:
            i -= 1
            digits[i] = 45
        return self.put(digits + i, 24 - i)

    cdef bint string(self, str value) except -1:
        cdef const unsigned char* text
        cdef Py_ssize_t n = len(value), i
        cdef bytes data
        if n > LIMIT:
            return False
        if n <= 256 and n + 2 <= LIMIT - self.used and PyUnicode_IS_ASCII(value):
            text = <const unsigned char*>PyUnicode_DATA(value)
            for i in range(n):
                if text[i] < 32 or text[i] == 127 or text[i] == 34 or text[i] == 92:
                    break
            else:
                self.buf[self.used] = 34
                memcpy(self.buf + self.used + 1, text, n)
                self.buf[self.used + n + 1] = 34
                self.used += n + 2
                return True
        data = self.strings.get(value)
        if data is None:
            data = quote(value).encode("ascii")
            if len(data) <= 256:
                if len(self.strings) >= 256:
                    self.strings.clear()
                self.strings[value] = data
        return self.put(PyBytes_AS_STRING(data), len(data))

    cdef Plan make_fields(self, tuple keys):
        # The source insertion order determines which slot holds each value.
        # Sort the original names by Python code point before quoting.
        cdef Plan plan = Plan()
        cdef list pieces = []
        cdef bytes label
        cdef unsigned int end = 0
        cdef int i, j
        if len(keys) > WIDTH:
            return None
        for key in keys:
            if type(key) is not str or len(key) > 128:
                return None
        for i, j in enumerate(sorted(range(len(keys)), key=keys.__getitem__)):
            label = (("{" if i == 0 else ",") + quote(keys[j]) + ":").encode("ascii")
            pieces.append(label)
            plan.order[i] = j
            end += len(label)
            plan.ends[i] = end
        plan.keys = keys
        plan.labels = b"".join(pieces)
        if end <= 2048:
            if len(self.fields) >= 256:
                self.recent = [None] * SLOTS
                self.fields.clear()
            self.fields[keys] = plan
        return plan

    cdef bint mapping(self, dict data, int level) except -1:
        cdef PyObject *values[WIDTH]
        cdef PyObject *names[WIDTH]
        cdef PyObject *key
        cdef PyObject *value
        cdef Py_ssize_t pos = 0
        cdef int i, n = 0, slot
        cdef uint64_t h = 0
        cdef tuple keys
        cdef Plan plan
        cdef const char* labels
        cdef unsigned int start = 0, end
        if not data:
            return self.put("{}", 2)
        if len(data) > WIDTH:
            return False
        # Borrow only while under the GIL, with exact dict and str operations.
        while PyDict_Next(data, &pos, &key, &value):
            if n >= WIDTH or not PyUnicode_CheckExact(<object>key):
                return False
            h = h * 33 + <uint64_t>PyObject_Hash(<object>key)
            names[n] = key
            values[n] = value
            n += 1
        # This hash is only a prediction. Check every key in insertion order.
        slot = (h ^ (h >> 21)) & (SLOTS - 1)
        plan = self.recent[slot]
        if plan is not None:
            if len(plan.keys) != n:
                plan = None
            else:
                for i in range(n):
                    key = PyTuple_GET_ITEM(plan.keys, i)
                    if key != names[i] and PyUnicode_Compare(<object>key, <object>names[i]) != 0:
                        plan = None
                        break
        # Own all values across allocations and recursion, including cache eviction.
        for i in range(n):
            Py_XINCREF(values[i])
        try:
            if plan is None:
                keys = tuple(data)
                if len(keys) != n:
                    return False
                plan = self.fields.get(keys)
                if plan is None:
                    plan = self.make_fields(keys)
                    if plan is None:
                        return False
                if len(plan.labels) <= 2048:
                    self.recent[slot] = plan
            labels = PyBytes_AS_STRING(plan.labels)
            for i in range(n):
                end = plan.ends[i]
                if not self.put(labels + start, end - start):
                    return False
                if not self.item(<object>values[plan.order[i]], level + 1):
                    return False
                start = end
            return self.byte(125)
        finally:
            for i in range(n):
                Py_XDECREF(values[i])

    cdef inline bint array(self, list data, int level) except -1:
        cdef bint sep = False
        if not self.byte(91):
            return False
        for value in data:
            if sep and not self.byte(44):
                return False
            if not self.item(value, level + 1):
                return False
            sep = True
        return self.byte(93)

    cdef bint number(self, object value) except -1:
        # Match json.dumps(..., allow_nan=False) including negative zero.
        if not isfinite(<double>value):
            return False
        cdef bytes data = repr(value).encode("ascii")
        return self.put(PyBytes_AS_STRING(data), len(data))

    cdef bint item(self, object value, int level) except -1:
        if level > 32:
            return False
        if type(value) is str:
            return self.string(value)
        if type(value) is int:
            return self.integer(value)
        if value is True:
            return self.put("true", 4)
        if value is False:
            return self.put("false", 5)
        if value is None:
            return self.put("null", 4)
        if type(value) is dict:
            return self.mapping(value, level)
        if type(value) is list:
            return self.array(value, level)
        if type(value) is float:
            return self.number(value)
        return False

    def encode(self, value):
        if self.busy:
            return None
        self.busy = True
        self.used = 0
        try:
            if not self.item(value, 0):
                return None
            # hashlib may drop the GIL, so publish an immutable snapshot.
            return PyBytes_FromStringAndSize(self.buf, self.used)
        finally:
            self.busy = False
