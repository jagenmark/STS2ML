# PERF-06. Appended to the exact action projector at private build time.
# Use CPython math for the same double round trip as schema14_tensor._terms.
from collections import deque, namedtuple
from schema14_tensor import _encode, _term_key, history_layout as _reference_layout
from libc.math cimport isfinite
import json
import math
import numpy as np

_CacheInfo = namedtuple("CacheInfo", ["hits", "misses", "maxsize", "currsize"])


cdef class RowEncoder:
    """Preindex the frozen term names once. Direct Cython FIFO cache with PackedRow."""
    cdef dict vocab, strings, numbers
    cdef public dict cache
    cdef public Py_ssize_t _hits, _misses
    cdef Py_ssize_t _maxsize
    cdef object pack, log1p, copysign, order
    cdef list small

    def __init__(self, vocab, pack, Py_ssize_t maxsize=8192):
        self.vocab, self.pack = dict(vocab), pack
        self.log1p, self.copysign = math.log1p, math.copysign
        self.small = [self.log1p(float(i)) for i in range(256)]
        self.strings, self.numbers = {}, {}
        self.cache = {}
        self.order = deque()
        self._hits = 0
        self._misses = 0
        self._maxsize = maxsize
        for term, index in self.vocab.items():
            if not term.startswith('['):
                continue
            try:
                parts = json.loads(term)
            except ValueError:
                continue
            if (not isinstance(parts, list) or not all(type(p) is str for p in parts)
                    or _term_key(*parts) != term):
                continue
            if len(parts) == 3 and parts[0] == "str":
                self.strings[parts[1], parts[2]] = index
            elif len(parts) == 2 and parts[0] == "present":
                other = self.vocab.get(_term_key("number", parts[1]))
                if other is not None:
                    self.numbers[parts[1]] = index, other

    def cache_info(self):
        return _CacheInfo(self._hits, self._misses, self._maxsize, len(self.cache))

    def cache_clear(self):
        self.cache.clear()
        self.order.clear()
        self._hits = 0
        self._misses = 0

    def __call__(self, items):
        packed = self.cache.get(items)
        if packed is not None:
            self._hits += 1
            return packed
        return self.pack_miss(items, dict(items))

    def pack_miss(self, items, dict record):
        self._misses += 1
        packed = None
        cdef list features = []
        cdef double number
        if not record or "vars.randomcard" in record:
            packed = self.pack(next(_encode([record], self.vocab)))
        else:
            for key in sorted(record):
                value = record[key]
                if type(key) is not str or not key:
                    break
                if type(value) is str:
                    index = self.strings.get((key, value))
                    if index is None:
                        break
                    features.append((index, 1.0))
                elif type(value) is int or type(value) is float or type(value) is bool:
                    indices = self.numbers.get(key)
                    if indices is None:
                        break
                    number = value
                    if not isfinite(number):
                        break
                    if type(value) is int and 0 <= number < 256:
                        weight = self.small[<int>number]
                    else:
                        weight = self.copysign(self.log1p(abs(number)), number)
                    features.append((indices[0], 1.0))
                    features.append((indices[1], weight))
                else:
                    break
            else:
                packed = self.pack(features)
            if packed is None:
                # Unknown, unusual, or localized fields must use the exact legacy guards.
                packed = self.pack(next(_encode([record], self.vocab)))
        if self._maxsize > 0:
            if len(self.cache) >= self._maxsize:
                del self.cache[self.order.popleft()]
            self.order.append(items)
            self.cache[items] = packed
        return packed


def layout(public, menu):
    """Fast path for ordinary integer references. Delegate all exceptions."""
    cdef list base = [], actions = [], enemies = [], mapped = []
    cdef list positions = [], ages = []
    cdef Py_ssize_t n
    records = public["records"]
    for row in records:
        role = row.get("role")
        if role == "history" or role == "past_enemy":
            age = row.get("age")
            if type(age) is not int or not 1 <= age <= 65535:
                return _reference_layout(public, menu)
            (actions if role == "history" else enemies).append(row)
            positions.append(-1)
        else:
            positions.append(len(base))
            base.append(row)
    if not base:
        return _reference_layout(public, menu)
    n = len(positions)
    for i in public["refs"].values():
        if type(i) is not int or not 0 <= i < n or positions[i] < 0:
            return _reference_layout(public, menu)
    for pair in menu["refs"]:
        if type(pair) is not tuple or len(pair) != 2:
            return _reference_layout(public, menu)
        a, b = pair
        if (type(a) is not int or type(b) is not int or not -1 <= a < n or not -1 <= b < n
                or (a != -1 and positions[a] < 0) or (b != -1 and positions[b] < 0)):
            return _reference_layout(public, menu)
        mapped.append((-1 if a == -1 else positions[a], -1 if b == -1 else positions[b]))
    ages = [0] * len(base)
    for row in actions:
        ages.append(row["age"])
    for row in enemies:
        ages.append(-row["age"])
    return base + actions + enemies, ages, mapped


def layout_arrays(public, menu):
    """Fast path returning (ordered, history_age[1,t], refs[n,2]) directly as int64 arrays."""
    cdef list base = [], actions = [], enemies = []
    cdef list positions = []
    cdef Py_ssize_t n, m, i, nb, na, ne, idx
    cdef long long a_val, b_val
    records = public["records"]
    for row in records:
        role = row.get("role")
        if role == "history" or role == "past_enemy":
            age = row.get("age")
            if type(age) is not int or not 1 <= age <= 65535:
                ordered, age_l, mapped_l = _reference_layout(public, menu)
                refs_fb = np.asarray(mapped_l, dtype=np.int64)
                if refs_fb.shape != (len(menu["refs"]), 2):
                    raise ValueError("Expected two action references")
                return ordered, np.array([age_l], dtype=np.int64), refs_fb
            (actions if role == "history" else enemies).append(row)
            positions.append(-1)
        else:
            positions.append(len(base))
            base.append(row)
    nb = len(base)
    if not nb:
        ordered, age_l, mapped_l = _reference_layout(public, menu)
        refs_fb = np.asarray(mapped_l, dtype=np.int64)
        if refs_fb.shape != (len(menu["refs"]), 2):
            raise ValueError("Expected two action references")
        return ordered, np.array([age_l], dtype=np.int64), refs_fb
    n = len(positions)
    for val in public["refs"].values():
        if type(val) is not int or not 0 <= val < n or positions[val] < 0:
            ordered, age_l, mapped_l = _reference_layout(public, menu)
            refs_fb = np.asarray(mapped_l, dtype=np.int64)
            if refs_fb.shape != (len(menu["refs"]), 2):
                raise ValueError("Expected two action references")
            return ordered, np.array([age_l], dtype=np.int64), refs_fb
    menu_refs = menu["refs"]
    m = len(menu_refs)
    refs_arr = np.empty((m, 2), dtype=np.int64)
    cdef long long[:, ::1] refs_v = refs_arr
    for i in range(m):
        pair = menu_refs[i]
        if type(pair) is not tuple or len(pair) != 2:
            ordered, age_l, mapped_l = _reference_layout(public, menu)
            refs_fb = np.asarray(mapped_l, dtype=np.int64)
            if refs_fb.shape != (m, 2):
                raise ValueError("Expected two action references")
            return ordered, np.array([age_l], dtype=np.int64), refs_fb
        a, b = pair
        if (type(a) is not int or type(b) is not int or not -1 <= a < n or not -1 <= b < n
                or (a != -1 and positions[a] < 0) or (b != -1 and positions[b] < 0)):
            ordered, age_l, mapped_l = _reference_layout(public, menu)
            refs_fb = np.asarray(mapped_l, dtype=np.int64)
            if refs_fb.shape != (m, 2):
                raise ValueError("Expected two action references")
            return ordered, np.array([age_l], dtype=np.int64), refs_fb
        refs_v[i, 0] = -1 if a == -1 else <long long>positions[a]
        refs_v[i, 1] = -1 if b == -1 else <long long>positions[b]
    na = len(actions)
    ne = len(enemies)
    ages_arr = np.zeros((1, nb + na + ne), dtype=np.int64)
    cdef long long[:, ::1] ages_v = ages_arr
    idx = nb
    for i in range(na):
        ages_v[0, idx] = <long long>actions[i]["age"]
        idx += 1
    for i in range(ne):
        ages_v[0, idx] = -(<long long>enemies[i]["age"])
        idx += 1
    if na:
        base.extend(actions)
    if ne:
        base.extend(enemies)
    return base, ages_arr, refs_arr
