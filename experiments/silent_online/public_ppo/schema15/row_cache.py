"""Bounded cache for immutable subtrees in decoded, JSON-only host views."""

from array import array
from .projection import card, counted, enemy, equipment
from .staging import CSR, stage


class Rows:
    def __init__(self, encode):
        self.encode = encode
        self.records = {}
        self.sparse = {}

    def lookup(self, key, fn, *args):
        if key not in self.records:
            if len(self.records) >= 2048:
                self.records.clear()
            self.records[key] = fn(*args)
        return self.records[key]

    def projectors(self, refs):
        # A preview's only external dependency is the local enemy address map.
        addresses = tuple((k[1], v) for k, v in refs.items() if k[0] == "enemy")

        def get(raw, role, refs):
            fn = equipment if role in ("relic", "potion") else card
            return self.lookup((role, addresses, self.encode(raw)), fn, raw, role, refs)

        def pile(raw, role, refs):
            return self.lookup(
                ("pile", role, addresses, self.encode(raw)), counted, raw, role, refs
            )

        return get, pile

    def past(self, raw, age, turn):
        return self.lookup(("past", age, turn, self.encode(raw)), enemy, raw, age, turn)

    def pack(self, rows):
        # Validate each new immutable Sparse once, then append its binary32
        # segment to the current slice. No complete observation is cached.
        out = CSR(array("I", [0]), array("H"), array("B"), array("B"), array("f"))
        for row in rows:
            packed = self.sparse.get(row)
            if packed is None:
                if len(self.sparse) >= 4096:
                    self.sparse.clear()
                packed = self.sparse[row] = stage((row,))
            out.layouts.append(row.layout_id)
            out.masks.append(row.mask)
            out.ordinals.extend(packed.ordinals)
            out.values.extend(packed.values)
            out.offsets.append(len(out.values))
        return out
