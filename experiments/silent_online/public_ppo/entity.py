"""Variable-length public entity records, shared by rollout and learning."""

import json
import math
import struct
import zlib
from functools import lru_cache

import numpy as np

WIDTH = 24
SKETCH = 32
NUMERIC_KEYS = (
    "hp",
    "max_hp",
    "block",
    "energy",
    "max_energy",
    "round",
    "amount",
    "display_amount",
    "counter",
    "upgrades",
    "cost",
    "damage",
    "repeat",
    "total_damage",
    "gold",
    "index",
    "target_index",
    "stacks",
    "star_cost",
    "max_upgrades",
)
FIELDS = SKETCH + len(NUMERIC_KEYS)
VOCAB = 4096
# role, identity, numeric sketch, ordinal, historical decision, removal flag
RECORD = struct.Struct("<HH" + "f" * (FIELDS + 3))
HISTORY_BLOCK = 32 * RECORD.size
DTYPE = np.dtype([("ids", "<u2", 2), ("features", "<f4", FIELDS + 3)])


@lru_cache(65536)
def code(text):
    return zlib.crc32(text.encode())


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


@lru_cache(32768)
def attributes(role, raw):
    obj = json.loads(raw)
    features = [0.0] * FIELDS

    def visit(path, v):
        if isinstance(v, dict) and v:
            for k, item in v.items():
                visit(path + "/" + k, item)
        elif isinstance(v, list) and v:
            for i, item in enumerate(v):
                visit(path + "/" + str(i), item)
        else:
            if type(v) in (float, int):
                # Presence and magnitude are separate, so zero also contributes.
                key = code(path + "/number")
                amount = math.asinh(v)
                features[key % SKETCH] += (-1 if key & 256 else 1) * amount
                key = code(path + "/present")
            else:
                key = code(path + "=" + canonical(v))
            features[key % SKETCH] += -1 if key & 256 else 1

    visit("", obj)
    ident = obj.get("id", obj.get("type", role)) if isinstance(obj, dict) else obj
    # Carry an independent full-record signature alongside the numeric fields.
    sig = zlib.crc32(raw.encode())
    features[SKETCH - 2] += (sig & 65535) / 65536
    features[SKETCH - 1] += (sig >> 16) / 65536
    if isinstance(obj, dict):
        for i, k in enumerate(NUMERIC_KEYS):
            value = obj.get(k)
            if type(value) in (float, int):
                features[SKETCH + i] = math.asinh(value)
    return (code(role) % VOCAB, code(canonical(ident)) % VOCAB, *features)


def entities(board, prefix=""):
    for key, value in sorted(board.items()):
        role = prefix + key
        if (
            key in ("player", "combat_state", "bound", "macro_context", "public_odds")
            and isinstance(value, dict)
            and value
        ):
            yield from entities(value, role + "/")
        elif isinstance(value, list) and value:
            for i, entity in enumerate(value):
                yield (role, i), attributes(role, canonical(entity))
                if isinstance(entity, dict):
                    for relation in ("powers", "damage_by_target", "intents"):
                        children = entity.get(relation)
                        if not isinstance(children, list):
                            continue
                        for j, child in enumerate(children):
                            if not isinstance(child, dict):
                                continue
                            child_role = role + "/" + relation
                            linked = dict(
                                child, owner_index=i, owner_id=entity.get("id"), child_index=j
                            )
                            slot = (i + j) * (i + j + 1) // 2 + j
                            yield (child_role, slot), attributes(child_role, canonical(linked))
        else:
            yield (role, 0), attributes(role, canonical(value))


def record(key, attr, step=0, removed=False):
    return RECORD.pack(*attr, math.log1p(key[1]), math.log1p(step), removed)


class EntityHistory:
    """Ordered edit log relative to the preceding public board, with tombstones."""

    def __init__(self, saved=None):
        self.previous = {}
        self.log = bytearray()
        self.steps = 0
        self._complete_blocks = []
        if saved:
            self.previous = {(r, i): tuple(v) for r, i, v in saved["previous"]}
            self.log.extend(bytes.fromhex(saved["log"]))
            self.steps = saved["steps"]

    def observe(self, board, command):
        self.steps += 1
        current = dict(entities(board))
        for key, attr in current.items():
            if self.previous.get(key) != attr:
                self.log.extend(record(key, attr, self.steps))
        for key in sorted(self.previous.keys() - current.keys()):
            self.log.extend(record(key, self.previous[key], self.steps, True))
        self.log.extend(
            record(("command", 0), attributes("command", canonical(command)), self.steps)
        )
        self.previous = current

    def prefix(self):
        """Freeze only the new complete blocks and the current partial block."""
        complete = len(self.log) // HISTORY_BLOCK
        self._complete_blocks.extend(
            bytes(self.log[i * HISTORY_BLOCK : (i + 1) * HISTORY_BLOCK])
            for i in range(len(self._complete_blocks), complete)
        )
        suffix = self.log[complete * HISTORY_BLOCK :]
        blocks = tuple(self._complete_blocks)
        return blocks + (bytes(suffix),) if suffix else blocks

    def export(self):
        return dict(
            previous=[[r, i, v] for (r, i), v in sorted(self.previous.items())],
            log=self.log.hex(),
            steps=self.steps,
        )


def document(board):
    return b"".join(record(key, attr) for key, attr in entities(board))


@lru_cache(8192)
def action_document(raw):
    kind, args, bound = json.loads(raw)
    return document(dict(kind=kind, args=args, bound=bound))


EMPTY_HISTORY = record(("empty_history", 0), attributes("empty_history", "null"))


def layout(rows):
    current, history = [], []
    for row in rows:
        raw = row[0]
        if isinstance(raw, tuple):
            current.append(EMPTY_HISTORY)
            history.append(raw or (EMPTY_HISTORY,))
            continue
        end = 4 + int.from_bytes(raw[:4], "little")
        current.append(raw[end:])
        history.append(raw[4:end] or EMPTY_HISTORY)
    docs = current + history + [d for r in rows for d in r[1]]
    # Many observations in a minibatch share complete history prefixes.
    # Reduce each identical block once, then gather its numerator and mass.
    unique = {}
    links = []
    counts = []
    stride = HISTORY_BLOCK
    for doc in docs:
        if isinstance(doc, tuple):
            counts.append(len(doc))
            links.extend(unique.setdefault(block, len(unique)) for block in doc)
            continue
        count = 0
        for start in range(0, len(doc), stride):
            block = doc[start : start + stride]
            links.append(unique.setdefault(block, len(unique)))
            count += 1
        counts.append(count)
    sizes = np.fromiter((len(block) // RECORD.size for block in unique), np.int64)
    data = np.frombuffer(b"".join(unique), DTYPE)
    prior = np.full((len(rows), max(len(r[1]) for r in rows)), -1e6, np.float32)
    indexes = np.zeros(prior.shape, np.int64)
    offset = 2 * len(rows)
    for i, row in enumerate(rows):
        n = len(row[1])
        indexes[i, :n] = np.arange(offset, offset + n)
        prior[i, :n] = row[2]
        offset += n
    return (
        data["ids"].astype(np.int64),
        data["features"].copy(),
        sizes,
        np.asarray(links),
        np.asarray(counts),
        indexes,
        prior,
    )


def pack_states(states):
    """Factor consecutive identical history prefixes within this actor shard."""
    chunks = []
    previous = b""
    for state in states:
        length = int.from_bytes(state[:4], "little")
        history = state[4 : 4 + length]
        shared = len(previous) if history.startswith(previous) else 0
        chunks.append(struct.pack("<II", shared, length) + state[4 + shared :])
        previous = history
    return np.frombuffer(b"".join(chunks), np.uint8), np.cumsum([0, *map(len, chunks)])


class PackedBoard:
    """Keep immutable full history blocks shared across consecutive shard rows."""

    def __init__(self, blocks, board):
        self.blocks = blocks
        self.board = board

    def raw(self):
        history = b"".join(self.blocks)
        return len(history).to_bytes(4, "little") + history + bytes(self.board)



def _prefix_size(blocks):
    return (len(blocks) - 1) * HISTORY_BLOCK + len(blocks[-1]) if blocks else 0


def _shared_history(blocks, previous):
    if not previous or _prefix_size(previous) > _prefix_size(blocks):
        return 0
    for index in range(len(previous) - 1):
        block, old = blocks[index], previous[index]
        if block is not old and block != old:
            return 0
    tail = blocks[len(previous) - 1]
    if tail is previous[-1] or tail.startswith(previous[-1]):
        return _prefix_size(previous)
    return 0


def pack_board_states(states):
    """Write the same prefix wire format without rebuilding full histories."""
    chunks, offsets = [], [0]
    previous = ()
    for state in states:
        blocks = state.blocks
        length = _prefix_size(blocks)
        shared = _shared_history(blocks, previous)
        complete, partial = divmod(shared, HISTORY_BLOCK)
        chunks.append(struct.pack("<II", shared, length))
        if partial:
            chunks.append(blocks[complete][partial:])
            complete += 1
        chunks.extend(blocks[complete:])
        chunks.append(state.board)
        offsets.append(offsets[-1] + 8 + length - shared + len(state.board))
        previous = blocks
    return np.frombuffer(b"".join(chunks), np.uint8), np.asarray(offsets, dtype=np.int64)


def unpack_board_blocks(data, offsets):
    view = memoryview(data)
    blocks = ()
    previous_length = 0
    stride = HISTORY_BLOCK
    result = []
    for start, end in zip(offsets, offsets[1:]):
        shared, length = struct.unpack_from("<II", view, start)
        tail = start + 8 + length - shared
        if shared > min(length, previous_length) or tail > end:
            raise ValueError("Invalid history prefix in actor shard")
        complete, partial = divmod(shared, stride)
        suffix = bytes(view[start + 8:tail])
        if partial:
            suffix = blocks[complete][:partial] + suffix
        blocks = blocks[:complete] + tuple(
            suffix[i:i + stride] for i in range(0, len(suffix), stride)
        )
        result.append(PackedBoard(blocks, view[tail:end]))
        previous_length = length
    return result


def unpack_states(data, offsets):
    previous = b""
    result = []
    buf = memoryview(data)
    for start, end in zip(offsets, offsets[1:]):
        shared, length = struct.unpack_from("<II", buf, start)
        if shared > min(length, len(previous)) or end - start < 8 + length - shared:
            raise ValueError("Invalid history prefix in actor shard")
        tail = start + 8 + length - shared
        previous = previous[:shared] + bytes(buf[start + 8 : tail])
        result.append(length.to_bytes(4, "little") + previous + bytes(buf[tail:end]))
    return result


def infer(w, rows, *, with_value=False, paired_value=False):
    modern = int(w["schema"]) == 9
    if modern:
        from attention import collate, context
        ids, x, sizes, links, counts, indexes, prior, bi, bf, mask, addr = collate(rows)
        tokens = context(w, bi, bf, mask)
        gate = np.exp(np.tanh(tokens @ w["query"])) * mask
        board = (tokens * gate[..., None]).sum(1) / gate.sum(1, keepdims=True)
    else:
        ids, x, sizes, links, counts, indexes, prior = layout(rows)
    h = np.tanh(w["role"][ids[:, 0]] + w["identity"][ids[:, 1]] + x @ w["fields"])
    gate = np.exp(np.tanh(h @ w["query"]))
    starts = np.cumsum(sizes) - sizes
    blocks = np.add.reduceat(h * gate[:, None], starts, axis=0)
    mass = np.add.reduceat(gate, starts)
    starts = np.cumsum(counts) - counts
    docs = (
        np.add.reduceat(blocks[links], starts, axis=0)
        / np.add.reduceat(mass[links], starts)[:, None]
    )
    if not modern:
        board = docs[:len(rows)]
    ctx = np.tanh(board @ w["state"] + docs[len(rows) : 2 * len(rows)] @ w["past"])
    a = docs[indexes] @ w["action"]
    if modern:
        for j, key in enumerate(("card", "target")):
            idx = addr[..., j]
            a += (tokens[np.arange(len(rows))[:, None], idx] @ w[key]) * (idx >= 0)[..., None]
    logits = (a * ctx[:, None]).sum(-1) + prior
    return (logits, ctx @ w["value"] + w["value_bias"]) if with_value else logits
