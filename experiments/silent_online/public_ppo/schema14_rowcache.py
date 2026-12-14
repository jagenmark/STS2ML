"""One detached and ordered public row table, shared with the compiled worker."""
from copy import deepcopy


class _RowCache:
    """One bounded public table per host, retained across training_restore.

    fast18b's serial and IDs follow actual JSON traversal order, not sorted
    keys. Materialize each use from a detached template to isolate frame edits.
    """
    def __init__(self, writer=None):
        from schema14_env import _extension
        module = _extension()
        self._clone = module.clone if module else deepcopy
        self._writer = writer
        self._canon = []
        self._canon_by_id = {}
        self._slot_of = {}
        self._projected = []
        self._relic_proj = []
        self._card_proj = []
        self._hist_proj = []
        self._deck_pool_cache = {}
        self.entries = []
        self.serial = self.hits = 0

    def _encode_canonical(self, row):
        if self._writer is not None:
            encoded = self._writer.encode(row)
            if encoded is not None:
                return encoded
        from schema14_env import _canonical
        return _canonical(row)

    def pile_key(self, row):
        cached = self._canon_by_id.get(id(row))
        return cached if cached is not None else self._encode_canonical(row)

    def _slot(self, row):
        item = self._slot_of.get(id(row))
        if item is None or item[0] is not row:
            return -1
        slot = item[1]
        return slot if row == self.entries[slot] else -1

    def pile_record(self, row, project):
        """Cache immutable visible fields only. Slot IDs never enter model inputs."""
        item = self._slot_of.get(id(row))
        if item is None or item[0] is not row or not item[2] or row != self.entries[item[1]]:
            return project(row)
        slot = item[1]
        if self._projected[slot] is None:
            self._projected[slot] = project(row)
        return self._projected[slot]

    def relic_record(self, row, project):
        slot = self._slot(row)
        if slot < 0:
            return project(row)
        cached = self._relic_proj[slot]
        if cached is None:
            cached = self._relic_proj[slot] = project(row)
        return cached

    def card_record(self, row, project):
        slot = self._slot(row)
        if slot < 0:
            return project(row)
        cached = self._card_proj[slot]
        if cached is None:
            cached = self._card_proj[slot] = project(row)
        return cached

    def history_enemies(self, turn, project):
        slot = self._slot(turn)
        if slot < 0:
            return [project(e) for e in turn["enemies"]]
        cached = self._hist_proj[slot]
        if cached is None:
            cached = self._hist_proj[slot] = [project(e) for e in turn["enemies"]]
        return cached

    def deck_pool(self, deck, pool_fn):
        slots = []
        for card in deck:
            slot = self._slot(card)
            if slot < 0:
                modifiers = {}
                pooled = pool_fn(deck, modifiers)
                mods = [({field: name, "amount": amount, **dict(sorted(counts.items()))})
                        for (field, name, amount), counts in sorted(modifiers.items())]
                return pooled, mods
            slots.append(slot)
        key = tuple(slots)
        cached = self._deck_pool_cache.get(key)
        if cached is None:
            modifiers = {}
            pooled = pool_fn(deck, modifiers)
            mods = [({field: name, "amount": amount, **dict(sorted(counts.items()))})
                    for (field, name, amount), counts in sorted(modifiers.items())]
            cached = (pooled, mods)
            if len(self._deck_pool_cache) >= 256:
                self._deck_pool_cache.clear()
            self._deck_pool_cache[key] = cached
        return cached

    def _bind(self, group: list, pile=False):
        entries, clone = self.entries, self._clone
        slots, canon_by_id, canonical = self._slot_of, self._canon_by_id, self._canon
        for i, item in enumerate(group):
            if type(item) is int:
                if not 0 <= item < len(entries):
                    raise ValueError("Invalid public row reference")
                slot = item
                group[i] = clone(entries[slot])
                self.hits += 1
            elif type(item) is list:
                if (len(item) != 2 or type(item[0]) is not int or item[0] != len(entries)
                        or item[0] >= 1024 or type(item[1]) is not dict):
                    raise ValueError("Invalid public row definition")
                slot = item[0]
                entries.append(clone(item[1]))
                canonical.append(None)
                self._projected.append(None)
                self._relic_proj.append(None)
                self._card_proj.append(None)
                self._hist_proj.append(None)
                group[i] = item[1]
            elif type(item) is not dict and item is not None:
                raise ValueError("Invalid public row")
            else:
                continue
            obj = group[i]
            obj_id = id(obj)
            slots[obj_id] = (obj, slot, pile)
            canon = canonical[slot]
            if canon is None:
                canon = canonical[slot] = self._encode_canonical(entries[slot])
            canon_by_id[obj_id] = canon

    def _visit(self, obj: dict, scope=0):
        for key, value in obj.items():
            if type(value) is dict:
                if scope == 0 and key == "combat_state":
                    self._visit(value, 1)
                elif scope < 2 and key == "player":
                    self._visit(value, 2)
            elif type(value) is list:
                if key in (("deck", "relics") if scope == 2 else
                           ("draw_pile", "discard_pile", "play_pile", "exhaust_pile",
                            "public_combat_history")):
                    self._bind(value, scope != 2 and key != "public_combat_history")

    def consume(self, reply):
        if self.serial is None:
            raise ValueError("Invalidated public row stream")
        expected, self.serial = self.serial+1, None
        self._slot_of.clear()
        self._canon_by_id.clear()
        if len(self.entries) == 1024:
            self.entries.clear()
            self._canon.clear()
            self._projected.clear()
            self._relic_proj.clear()
            self._card_proj.clear()
            self._hist_proj.clear()
            self._deck_pool_cache.clear()
        header = reply.pop("_public_rows_v1", None)
        if (type(header) is not list or any(type(i) is not int for i in header)
                or header != [expected, len(self.entries)]):
            raise ValueError("Public row sequence or count mismatch")
        self._visit(reply)
        self.serial = expected
