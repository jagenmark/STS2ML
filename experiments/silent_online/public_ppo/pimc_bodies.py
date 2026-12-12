"""Bounded public combat frames. Scope one PIMC lane and one sampled root."""

from collections import OrderedDict
import marshal

import schema12_features as wire
import schema13_features as features
from policy_options import ACTIVE


def combat_cache():
    """Only the fixed Schema 13 combat codec has the frame convention used here."""
    if (ACTIVE.keys() - {"commit_smith"} or wire._key_encoder is None
            or not hasattr(wire._native, "board_frame")):
        return None
    return PublicBodies()


class PublicBody:
    """Save only groups preceding the latest command. All prior commands get current ages."""

    __slots__ = ("layout", "body", "groups", "documents", "prior", "size")

    def __init__(self, row, history):
        board, docs, prior, extra = row
        count = len(history._commands)
        header = wire.base.HEADER
        width = wire.RECORD.size
        combat, groups, old = header.unpack_from(board)
        start = header.size + 2 * groups
        if not combat or old != max(0, count - 1) or extra is not None:
            raise ValueError("Unexpected Schema 13 combat layout")
        if count and board[start-2:start] != b"\x01\x00":
            raise ValueError("Expected the latest command to occupy one token")
        self.groups = groups - bool(count)
        self.layout = board[header.size:header.size + self.groups * 2]
        # The full source bytes remain alive through this view and count towards the cap.
        self.body = memoryview(board)[start + old * width:len(board) - width * bool(count)]
        self.documents = tuple(docs)
        self.prior = prior.copy()
        self.size = len(board) + len(self.layout) + self.prior.nbytes + sum(map(len, docs))

    def resolve(self, history):
        header = wire.base.HEADER
        width = wire.RECORD.size
        packed = wire._board_frame(True, [], history)
        _, latest, old = header.unpack_from(packed)
        if latest not in (0, 1) or len(packed) != header.size + 2 * latest + (old + latest) * width:
            raise ValueError("Unexpected packed command history")
        prefix = header.pack(True, self.groups + latest, old)
        if latest:
            data = memoryview(packed)
            raw = b"".join((prefix, self.layout, b"\x01\x00", data[header.size + 2:-width],
                            self.body, data[-width:]))
        else:
            raw = b"".join((prefix, self.layout, self.body))
        return raw, list(self.documents), self.prior.copy(), None


class PublicBodies:
    """Only for private host JSON and fixed model schema. No copied action handles or values."""

    def __init__(self, capacity=16 << 20):
        self.items = OrderedDict()
        self.capacity = capacity
        self.used = self.hits = self.misses = 0

    def clear(self):
        self.items.clear()
        self.used = 0

    def key(self, view, legal):
        # Every public field in its original insertion order and with its JSON scalar type.
        # Derived macro data may also contain tuples. Keep these different from lists.
        base = view.copy()
        del base["observed_history"]
        macro = base.pop("macro_context")
        return wire._key_encoder(base), marshal.dumps((macro, [(a.kind, a.args) for a in legal]), 2)

    def encode(self, view, inherited, legal, encoder):
        history = view["observed_history"]
        if type(history) is not features.CommandHistory:
            return None
        try:
            key = self.key(view, legal)
        except (OverflowError, TypeError, RecursionError, ValueError):
            return None
        item = self.items.get(key)
        if item is not None:
            self.hits += 1
            self.items.move_to_end(key)
            return item.resolve(history)
        from root_signals import root_signals

        view["root_signals"] = root_signals(inherited)
        row = encoder(view, legal, include_teacher=False, share_history=False, canonical=True)
        self.misses += 1
        item = PublicBody(row, history)
        item.size += sum(map(len, key))
        if item.size <= self.capacity:
            while self.used + item.size > self.capacity:
                self.used -= self.items.popitem(last=False)[1].size
            self.items[key] = item
            self.used += item.size
        return row
