# PERF-06. Appended to the exact action projector at private build time.
# Use CPython math for the same double round trip as schema14_tensor._terms.
from schema14_tensor import _encode, _term_key, history_layout as _reference_layout
from libc.math cimport isfinite
import json
import math


cdef class RowEncoder:
    """Preindex the frozen term names once. Keep the existing LRU and PackedRow."""
    cdef dict vocab, strings, numbers
    cdef object pack, log1p, copysign
    cdef list small

    def __init__(self, vocab, pack):
        self.vocab, self.pack = dict(vocab), pack
        self.log1p, self.copysign = math.log1p, math.copysign
        self.small = [self.log1p(float(i)) for i in range(256)]
        self.strings, self.numbers = {}, {}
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

    def __call__(self, items):
        cdef dict record = dict(items)
        cdef list features = []
        cdef double number
        if not record or "vars.randomcard" in record:
            return self.pack(next(_encode([record], self.vocab)))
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
            return self.pack(features)
        # Unknown, unusual, or localized fields must use the exact legacy guards.
        return self.pack(next(_encode([record], self.vocab)))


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
