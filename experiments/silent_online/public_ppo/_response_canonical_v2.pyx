# cython: language_level=3, cdivision=True
"""Canonical JSON bytes for the private CPython 3.14 response-digest path.

The caller supplies a decoded, lane-local JSON tree. For ordinary calls every value is
serialized again. Compact calls expand private immutable templates. Return None for the pinned serializer on unsupported data.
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
cdef class _PublicRow:
    """A private template. Only the transport decoder can create and fill it."""
    cdef dict fields
    cdef list mutable
    cdef bytes data

    cdef dict copy(self):
        cdef dict row = self.fields.copy()
        for name in self.mutable:
            row[name] = _copy_child(row[name])
        return row


cdef object _copy_child(object value):
    cdef dict fields
    cdef list items
    cdef Py_ssize_t i
    if type(value) is list:
        items = (<list>value).copy()
        for i in range(len(items)):
            if type(items[i]) is list or type(items[i]) is dict:
                items[i] = _copy_child(items[i])
        return items
    if type(value) is dict:
        fields = (<dict>value).copy()
        for key, child in (<dict>value).items():
            if type(child) is dict or type(child) is list:
                fields[key] = _copy_child(child)
        return fields
    return value


@cython.final
cdef class Plan:
    cdef tuple keys
    cdef bytes labels
    cdef unsigned char order[WIDTH]
    cdef unsigned int ends[WIDTH]


@cython.final
cdef class Encoder:
    cdef dict fields, strings, cached
    cdef list recent
    cdef char buf[LIMIT]
    cdef int used
    cdef bint busy, large
    cdef list chunks

    def __cinit__(self):
        self.fields = {}
        self.recent = [None] * SLOTS
        self.strings = {}
        self.cached = None

    cdef bint flush(self) except -1:
        if not self.large:
            return False
        if self.chunks is None:
            self.chunks = []
        # Long combats can accumulate thousands of exhausted cards. Keep
        # the usual 64 KiB scratch space and grow only for this message.
        if len(self.chunks) == 16:
            return False
        self.chunks.append(PyBytes_FromStringAndSize(self.buf, self.used))
        self.used = 0
        return True

    cdef inline bint put(self, const char* data, Py_ssize_t n) except -1:
        if n > LIMIT or (n > LIMIT - self.used and not self.flush()):
            return False
        memcpy(self.buf + self.used, data, n)
        self.used += <int>n
        return True

    cdef inline bint byte(self, char c) except -1:
        if self.used >= LIMIT and not self.flush():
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
        cdef object hit
        if self.cached is not None:
            hit = self.cached.get(<Py_ssize_t><void*>data)
            if hit is not None:
                return self.put(PyBytes_AS_STRING(<bytes>hit), len(<bytes>hit))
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
        if self.large and type(value) is _PublicRow:
            if (<_PublicRow>value).data is None:
                return False
            return self.put(PyBytes_AS_STRING((<_PublicRow>value).data), len((<_PublicRow>value).data))
        return False

    def encode(self, value, dict cached=None):
        if self.busy:
            return None
        self.busy = True
        self.used = 0
        self.cached = cached
        try:
            if not self.item(value, 0):
                return None
            # hashlib may drop the GIL, so publish an immutable snapshot.
            tail = PyBytes_FromStringAndSize(self.buf, self.used)
            if self.chunks is not None:
                self.chunks.append(tail)
                return b"".join(self.chunks)
            return tail
        finally:
            self.cached = None
            self.chunks = None
            self.busy = False


DEF ROW_LIMIT = 1024


@cython.final
cdef class RowDecoder:
    """One bounded dictionary per private simulator, independent of lane threads.

    Called by the pinned fingerprint hook, after removing any PIMC telemetry and
    before returning a response to the client. A bad stream invalidates the RPC.
    Never share a mutable object, even across duplicates in the same response.
    """
    cdef list entries
    cdef Encoder writer
    cdef readonly long long serial
    cdef bint valid

    def __cinit__(self):
        self.entries = []
        self.writer = Encoder()
        self.writer.large = True
        self.valid = True

    cdef void bind(self, list cards) except *:
        cdef Py_ssize_t i
        cdef object value
        cdef _PublicRow row
        cdef dict fields
        for i in range(len(cards)):
            value = cards[i]
            if type(value) is int:
                if value < 0 or value >= len(self.entries):
                    raise ValueError("Invalid public row reference")
                cards[i] = self.entries[value]
            elif type(value) is list:
                if (len(value) != 2 or type(value[0]) is not int or value[0] != len(self.entries)
                        or len(self.entries) >= ROW_LIMIT or type(value[1]) is not dict):
                    raise ValueError("Invalid public row definition")
                fields = _copy_child(value[1])
                row = _PublicRow.__new__(_PublicRow)
                row.fields = fields
                row.mutable = [k for k, v in fields.items() if type(v) is list or type(v) is dict]
                row.data = self.writer.encode(fields)
                self.entries.append(row)
                cards[i] = row
            elif type(value) is not dict and value is not None:
                raise ValueError("Invalid public row")

    cdef void groups(self, dict view, list result, int scope) except *:
        # The host assigns IDs in JSON traversal order, not in sorted-key order.
        for key, value in view.items():
            if type(value) is dict:
                if scope == 0 and key == "combat_state":
                    self.groups(value, result, 1)
                elif scope < 2 and key == "player":
                    self.groups(value, result, 2)
            elif type(value) is list:
                if scope == 2:
                    if key == "deck" or key == "relics":
                        result.append(value)
                elif key in ("draw_pile", "discard_pile", "play_pile", "exhaust_pile", "public_combat_history"):
                    result.append(value)

    def consume(self, dict response):
        cdef list groups = [], group
        cdef Py_ssize_t i
        cdef bytes data
        if not self.valid:
            raise ValueError("Invalidated public row stream")
        self.valid = False
        header = response.pop("_public_rows_v1", None)
        if len(self.entries) == ROW_LIMIT:
            self.entries.clear()
        if (type(header) is not list or len(header) != 2 or type(header[0]) is not int
                or type(header[1]) is not int or header[0] != self.serial + 1 or header[1] != len(self.entries)):
            raise ValueError("Public row sequence or count mismatch")
        self.serial += 1
        self.groups(response, groups, 0)
        for group in groups:
            self.bind(group)
        # Calculate the exact bytes while references are identifiable. Restore
        # the ordinary tree even if a large number or unusual field needs the
        # original Python serializer (data is None).
        data = self.writer.encode(response)
        for group in groups:
            for i in range(len(group)):
                if type(group[i]) is _PublicRow:
                    group[i] = (<_PublicRow>group[i]).copy()
        self.valid = True
        return data
