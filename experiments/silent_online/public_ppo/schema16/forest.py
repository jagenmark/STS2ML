"""S16 public blocks. One owner order binds the S15 DAG and sparse macro fields.

Workers never import torch. The learner expands only the current microbatch
on CPU, before a coalesced public transfer. No private information is accepted
here, including choices, labels and teacher logits.
"""

from dataclasses import dataclass
from functools import cache
import hashlib
from pathlib import Path
import sys

import numpy as np

from . import native, public_codec
from .base import manifest
from .observation import ACTION_INDEX, CONTEXT_INDEX, contract
from .sparse import Sparse

VERSION = "schema16.public-forest.v1"


def _extension_path():
    path = manifest.HERE / "__pycache__" / (
        f"_s15-{sys.implementation.cache_tag}-{manifest.execution_fingerprint()[:20]}.pyd"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Missing qualified S15 encoder {path}")
    return path.resolve(strict=True)


@cache
def require_extension():
    """Only reuse an existing matching S15 encoder. Never request an implicit build."""
    path = _extension_path()
    if "." in __package__:
        from ..schema15.accelerated import kernels
    else:
        from schema15.accelerated import kernels
    encoder = kernels()
    if Path(encoder.__file__).resolve(strict=True) != path:
        raise ValueError("Wrong S15 encoder loaded")
    return encoder


def encoder_digest():
    """Pin the exact prebuilt producer at qualification and publication boundaries."""
    path = _extension_path()
    if Path(require_extension().__file__).resolve(strict=True) != path:
        raise ValueError("S15 encoder changed after loading")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arrays(digest, obj):
    if isinstance(obj, np.ndarray):
        if not obj.flags.c_contiguous or obj.dtype.hasobject:
            raise ValueError("Noncanonical forest storage")
        digest.update(repr((obj.shape, obj.dtype.str)).encode("ascii"))
        if obj.size:
            digest.update(memoryview(obj).cast("B"))
    elif isinstance(obj, (tuple, list)):
        digest.update(repr((type(obj).__name__, len(obj))).encode("ascii"))
        for part in obj:
            _arrays(digest, part)
    else:
        raise ValueError("Unexpected forest member")


def _digest(key, base, context, actions):
    digest = hashlib.sha256(repr((VERSION, contract(), key)).encode("ascii"))
    for data in (base, context, actions):
        for name, value in sorted(vars(data).items()):
            digest.update(name.encode("ascii"))
            _arrays(digest, value)
    return digest.hexdigest()


@dataclass(frozen=True)
class Columns:
    """One row per macro context, or one per legal macro action."""

    lengths: np.ndarray
    index: np.ndarray
    values: np.ndarray

    def __reduce_ex__(self, protocol):
        # A known zero still has a column index. Compress only the +0.0
        # words in transit and reproduce the original FP32 bytes on receipt.
        if (
            protocol >= 4 and type(self) is Columns
            and tuple(vars(self)) == ("lengths", "index", "values")
            and type(self.values) is np.ndarray and self.values.dtype == np.float32
            and self.values.ndim == 1 and self.values.flags.c_contiguous
            and type(self.index) is np.ndarray and self.index.shape == self.values.shape
            and self.index.dtype == np.uint16 and self.values.size >= 256
        ):
            present = self.values.view(np.uint32) != 0
            extra = (present.size + 7) // 8
            if extra + 4 * np.count_nonzero(present) + 128 < self.values.nbytes:
                bits = np.packbits(present, bitorder="little").tobytes()
                return _restore_values, (self.lengths, self.index, bits, self.values[present])
        return super().__reduce_ex__(protocol)

    @classmethod
    def from_rows(cls, rows, *, context):
        if not rows:
            return cls(np.empty(0, np.int32), np.empty(0, np.uint16), np.empty(0, np.float32))

        def select(a, r):
            n = r.offsets[1]
            return a[:n] if context else a[n:]

        return cls(
            np.asarray([r.offsets[1] for r in rows], dtype=np.int32)
            if context else np.concatenate([np.diff(r.offsets[1:]) for r in rows]),
            np.concatenate([select(r.index, r) for r in rows]),
            np.concatenate([select(r.values, r) for r in rows]),
        )

    def validate(self, rows, width):
        if (
            self.lengths.shape != (rows,) or self.lengths.dtype != np.int32
            or self.index.dtype != np.uint16 or self.values.dtype != np.float32
            or self.index.ndim != 1 or self.index.shape != self.values.shape
            or (self.lengths < 0).any() or (self.lengths > width).any()
            or self.lengths.sum() != len(self.index)
            or (self.index >= width).any() or not (np.abs(self.values) < 23).all()
        ):
            raise ValueError("Invalid S16 public columns")
        # Match the scorer's canonical, duplicate-free row contract.
        if self.index.size:
            unordered = self.index[1:] <= self.index[:-1]
            ends = self.lengths[self.lengths > 0].cumsum()
            unordered[ends[:-1] - 1] = False
            if unordered.any():
                raise ValueError("Duplicate or reordered S16 public field")

    @classmethod
    def gather(cls, columns, ids, expand):
        codec = public_codec.load()
        if codec is not None and type(ids) is np.ndarray and ids.flags.c_contiguous:
            parts = tuple((c.lengths, c.index, c.values) for c in columns)
            if all(a.flags.c_contiguous for group in parts for a in group):
                result = codec.gather_rows(parts, ids)
                if result is not NotImplemented:
                    return cls(*(np.frombuffer(buf, dtype) for buf, dtype in zip(
                        result, (np.int32, np.uint16, np.float32), strict=True
                    )))
        lengths = np.concatenate([c.lengths for c in columns])
        entries, _ = expand(lengths, ids)
        return cls(
            lengths[ids], np.concatenate([c.index for c in columns])[entries],
            np.concatenate([c.values for c in columns])[entries],
        )

    def dense(self, start, end, width, offsets=None):
        import torch

        lengths = self.lengths[start:end]
        if offsets is None:
            first = int(self.lengths[:start].sum())
            sl = slice(first, first + int(lengths.sum()))
        else:
            sl = slice(int(offsets[start]), int(offsets[end]))
        codec = public_codec.load()
        if codec is not None and all(
            a.flags.c_contiguous for a in (lengths, self.index, self.values)
        ):
            data = codec.dense_rows(lengths, self.index[sl], self.values[sl], width)
            if data is not NotImplemented:
                return torch.from_numpy(np.frombuffer(data, np.float32).reshape(end-start, 2*width))
        output = np.zeros((end - start, 2 * width), np.float32)
        row = np.repeat(np.arange(end - start), lengths)
        key = self.index[sl]
        output[row, key] = self.values[sl]
        output[row, key + width] = 1
        return torch.from_numpy(output)


def _restore_values(lengths, index, bits, values):
    # Bound expansion by the already received index vector. Reject noncanonical
    # padding and explicit zero words before the existing block digest check.
    if (
        type(index) is not np.ndarray or index.ndim != 1 or index.dtype != np.uint16
        or type(bits) is not bytes or len(bits) != (index.size + 7) // 8
        or (index.size % 8 and bits[-1] >> (index.size % 8))
        or type(values) is not np.ndarray or values.ndim != 1 or values.dtype != np.float32
    ):
        raise ValueError("Invalid S16 zero bitmap")
    present = np.unpackbits(np.frombuffer(bits, np.uint8), bitorder="little", count=index.size)
    if np.count_nonzero(present) != values.size or not values.view(np.uint32).all():
        raise ValueError("Noncanonical S16 zero bitmap")
    output = np.zeros(index.size, np.float32)
    output[present.view(np.bool_)] = values
    return Columns(lengths, index, output)


@dataclass(frozen=True)
class ForestBlock:
    key: tuple
    base: object
    context: Columns
    actions: Columns
    sha256: str

    def validate(self, key):
        if (
            type(self.key) is not tuple or len(self.key) != 3
            or any(type(i) is not int or i < 0 for i in self.key) or self.key != key
            or self.sha256 != _digest(key, self.base, self.context, self.actions)
        ):
            raise ValueError("Stale, reordered or modified S16 forest block")
        macro = self.base.macro
        if (
            macro.ndim != 1 or macro.dtype != np.bool_ or not len(macro)
            or self.base.menus.shape != macro.shape or (self.base.menus < 1).any()
        ):
            raise ValueError("Invalid S16 forest owners")
        self.context.validate(int(macro.sum()), len(CONTEXT_INDEX))
        self.actions.validate(int(self.base.menus[macro].sum()), len(ACTION_INDEX))
        return self


def _sparse(decision):
    if not decision.macro:
        decision.validate()
        return None
    codec = public_codec.load()
    if codec is not None:
        d = decision.validate()
        data = codec.columns(d.context, d.actions, CONTEXT_INDEX, ACTION_INDEX)
        if data is not NotImplemented:
            offsets, indices, raw, order = data
            values = np.frombuffer(raw, np.float32)
            np.arcsinh(values, out=values)
            values *= 0.25
            return Sparse(
                np.frombuffer(offsets, np.int32), np.frombuffer(indices, np.uint16),
                values[np.frombuffer(order, np.int32)],
            )
    return Sparse.encode(decision)


class StreamBlock:
    """Share one encoding between a queue submission and its public shard."""

    def __init__(self, count, key):
        require_extension()
        if "." in __package__:
            from ..schema15.stream_forest import StreamBlock as Base
        else:
            from schema15.stream_forest import StreamBlock as Base
        if type(count) is not int or count < 1:
            raise ValueError("Expected a positive S16 owner count")
        self.stream, self.count, self.key = Base(count), count, key
        self.rows, self.owners = [], []

    def push(self, decision, cache):
        if self.stream is None or len(self.owners) == self.count:
            raise ValueError("S16 block already full")
        sparse = _sparse(decision)
        base = self.stream.push(decision.base, cache)
        self.owners.append((decision.macro, len(decision.base.menu), decision.base.mode))
        if sparse is not None:
            self.rows.append(sparse)
        return None if base is None else native.Staged._from_stream(base, sparse)

    def finish(self):
        if self.stream is None or len(self.owners) != self.count:
            raise ValueError("Incomplete or consumed S16 block")
        base = self.stream.finish()
        self.stream = None
        if self.owners != list(zip(base.macro, base.menus, base.mode, strict=True)):
            raise ValueError("S16 owner order differs from the native projection")
        context = Columns.from_rows(self.rows, context=True)
        actions = Columns.from_rows(self.rows, context=False)
        self.rows.clear()
        key = self.key
        return ForestBlock(key, base, context, actions, _digest(key, base, context, actions))


def _offsets(lengths):
    result = np.empty(len(lengths) + 1, np.int64)
    result[0] = 0
    np.cumsum(lengths, dtype=np.int64, out=result[1:])
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class Merged:
    base: object
    context: Columns
    actions: Columns

    def __post_init__(self):
        # A validated permutation is consumed in consecutive microbatches.
        # Compile its four ragged boundaries once, including empty ranges.
        active = self.base.macro
        cuts = (
            _offsets(active), _offsets(self.base.menus[active]),
            _offsets(self.context.lengths), _offsets(self.actions.lengths),
        )
        if tuple(c[-1] for c in cuts) != (
            len(self.context.lengths), len(self.actions.lengths),
            len(self.context.index), len(self.actions.index),
        ):
            raise ValueError("S16 ragged boundaries lost alignment")
        object.__setattr__(self, "_cuts", cuts)

    def public(self, start, end):
        import torch
        from .model import PublicBatch, Side

        if not 0 <= start < end <= len(self.base.macro):
            raise ValueError("Invalid S16 microbatch bounds")
        batch = self.base.public(start, end)
        active = self.base.macro
        menus = self.base.menus
        lengths = menus[start:end][active[start:end]]
        contexts, actions, ci, ai = self._cuts
        i, stop = int(contexts[start]), int(contexts[end])
        j, limit = int(actions[i]), int(actions[stop])
        if stop - i != len(lengths) or limit - j != lengths.sum():
            raise ValueError("S16 macro slice lost alignment")
        side = Side(
            self.context.dense(i, stop, len(CONTEXT_INDEX), ci),
            self.actions.dense(j, limit, len(ACTION_INDEX), ai),
            torch.from_numpy(np.repeat(np.arange(len(lengths), dtype=np.int64), lengths)),
        )
        if len(side.context) != len(batch.routes[1]) or len(side.actions) != len(batch.action_routes[1]):
            raise ValueError("S16 macro routes lost alignment")
        return PublicBatch(**vars(batch), side=side)


def merge(blocks, keys, ids):
    """Apply one validated permutation to both the DAG and its ragged macro rows."""
    if "." in __package__:
        from ..schema15 import mix
    else:
        from schema15 import mix

    blocks = tuple(b.validate(k) for b, k in zip(blocks, keys, strict=True))
    ids = np.asarray(ids)
    if not blocks or ids.ndim != 1 or ids.dtype.kind not in "iu" or len(
        {b.key for b in blocks}
    ) != len(blocks):
        raise ValueError("Invalid S16 owner permutation or duplicate block")
    base = mix.merge([b.base for b in blocks], ids)
    active = np.concatenate([b.base.macro for b in blocks])
    menu = np.concatenate([b.base.menus for b in blocks])
    contexts = (np.cumsum(active) - 1)[ids[base.macro]]
    actions, _ = mix.expand(menu[active], contexts)
    return Merged(
        base,
        Columns.gather([b.context for b in blocks], contexts, mix.expand),
        Columns.gather([b.actions for b in blocks], actions, mix.expand),
    )
