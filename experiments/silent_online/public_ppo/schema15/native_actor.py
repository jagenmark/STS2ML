"""CPU-only ABI 1 binding. Stage immutable public inputs apart from timed inference.

Build with the CPU Python and native_build.py. A Prepared batch owns its input
arrays and is shareable across threads. Bind it once per lane for allocation-free
replays. Output views are overwritten by the next run of that binding.
"""

from collections import Counter
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import struct
import threading
import weakref

import numpy as np

from .manifest import HERE, manifest_hash
from .staging import stage

_DLL_KEY = hashlib.sha256(
    b"".join(
        (HERE / name).read_text(encoding="utf8").encode()
        for name in ("schema15_native.cpp", "memo_records.h")
    )
).hexdigest()[:16]
DLL = HERE / "__pycache__" / "native" / f"schema15_native-{_DLL_KEY}.dll"
NODE = np.dtype(
    [(name, "i4") for name in ("end", "tag_end", "prior", "target", "kind")] + [("weight", "f4")]
)
KINDS = {"enemy": 2, "history": 3, "past_enemy": 4}


class _Input(C.Structure):
    _fields_ = [
        (name, C.c_int)
        for name in ("records", "fields", "tags", "priors", "board", "menu", "mode", "macro")
    ] + [
        (name, C.c_void_p)
        for name in (
            "nodes",
            "offset",
            "layout",
            "flags",
            "ordinal",
            "values",
            "ids",
            "frozen",
            "refs",
            "bias",
        )
    ]


@lru_cache(maxsize=2)
def _library(path):
    dll = C.CDLL(str(path))
    if dll.schema15_abi() != 1:
        raise ValueError("Unsupported native ABI")
    dll.schema15_load.argtypes = [C.c_char_p, C.c_size_t, C.POINTER(C.c_void_p)]
    dll.schema15_load.restype = C.c_char_p
    dll.schema15_free.argtypes = [C.c_void_p]
    dll.schema15_free.restype = None
    dll.schema15_scatter.argtypes = [C.c_void_p, C.POINTER(_Input), C.c_void_p, C.c_size_t]
    dll.schema15_scatter.restype = C.c_char_p
    dll.schema15_run.argtypes = [
        C.c_void_p,
        C.c_int,
        C.POINTER(_Input),
        C.c_int,
        C.POINTER(C.c_size_t),
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
    ]
    dll.schema15_run.restype = C.c_char_p
    dll.schema15_queue.argtypes = [C.c_void_p, C.c_int]
    dll.schema15_queue.restype = C.c_void_p
    dll.schema15_submit.argtypes = [C.c_void_p, C.POINTER(_Input), C.c_void_p, C.c_int]
    dll.schema15_submit.restype = C.c_char_p
    dll.schema15_wait.argtypes = [C.c_void_p]
    dll.schema15_wait.restype = C.c_char_p
    dll.schema15_close.argtypes = [C.c_void_p]
    dll.schema15_close.restype = C.c_longlong
    if hasattr(dll, "schema15_cached_counts"):
        dll.schema15_cached_counts.argtypes = [C.c_void_p, C.POINTER(C.c_uint64)]
        dll.schema15_cached_counts.restype = C.c_int
    return dll


def _check(error):
    if error:
        raise ValueError(error.decode("ascii"))


class NativeActor:
    def __init__(self, data: bytes, *, path=None):
        if not isinstance(data, bytes) or len(data) < 136:
            raise ValueError("Expected complete ABI 1 bytes")
        if data[72:104] != bytes.fromhex(manifest_hash()):
            raise ValueError("Wrong public manifest")
        self.dll = _library(path or DLL)
        if path is None and not self.dll.schema15_cpu():
            self.dll = _library(DLL.parent / "fp32" / DLL.name)
        if not self.dll.schema15_cpu():
            raise RuntimeError("AVX-512 x86-64-v4 required")
        self.handle = C.c_void_p()
        _check(self.dll.schema15_load(data, len(data), C.byref(self.handle)))
        self._release = weakref.finalize(self, self.dll.schema15_free, self.handle)
        fields = struct.unpack_from("<16I", data, 8)
        self.shape = fields[4], fields[3], fields[7]
        self.bf16 = bool(fields[14])
        self._local = threading.local()

    def bind(self, batch):
        return Bound(self, batch)

    def predict(self, decisions):
        return self.bind(Prepared(decisions)).run()

    def scatter(self, row):
        """Inspect the same native CSR expansion used by inference."""
        out = np.empty((len(row.nodes), 128), np.float32)
        _check(
            self.dll.schema15_scatter(self.handle, C.byref(row.input), out.ctypes.data, out.size)
        )
        return out


class ScoreQueue:
    """Keep the caller's buffers alive until a checked result or a drained close."""

    def __init__(self, actor, profile=False):
        self.actor = actor
        self.keep = [actor, None]
        self.handle = actor.dll.schema15_queue(actor.handle, profile)
        if not self.handle:
            raise RuntimeError("Cannot create native scorer")
        self.release = weakref.finalize(self, self._close, self.handle, self.keep)

    @staticmethod
    def _close(handle, keep):
        return keep[0].dll.schema15_close(handle)

    @property
    def pending(self):
        return self.keep[1]

    def wait(self):
        if self.pending is not None:
            error = self.actor.dll.schema15_wait(self.handle)
            self.keep[1] = None
            _check(error)

    def submit(self, staged):
        if not self.handle:
            raise RuntimeError("Closed native scorer")
        self.wait()
        logits = np.empty(staged.input.menu, np.float32)
        self.keep[1] = (staged, logits)
        _check(
            self.actor.dll.schema15_submit(
                self.handle, staged.input, logits.ctypes.data, len(logits)
            )
        )
        return logits

    def close(self):
        elapsed = self.release()
        self.handle = self.keep[1] = None
        return elapsed


class Staged:
    """One validated owner. Optional FastRows supplies the existing Phase 1 CSR."""

    @classmethod
    def accelerated(cls, d, packer):
        from .accelerated import SPECS, REFERENCES, VOCAB

        packed = packer.native.prepare_actor(d, REFERENCES, len(VOCAB), SPECS, packer.payloads)
        return cls.from_native(d, packed)

    @classmethod
    def from_native(cls, d, packed):
        nodes, csr, ids, frozen, refs, board, addresses = packed
        self = cls.__new__(cls)
        self.nodes = np.frombuffer(nodes, NODE)
        self.arrays = (
            self.nodes,
            *(np.frombuffer(v, np.uint8) for v in (*csr, ids, frozen, refs)),
            np.asarray(d.event_bias, np.float32),
        )
        self.input = _Input(
            len(self.nodes),
            len(csr[-1]) // 4,
            len(ids) // 4,
            len(frozen) // 512,
            board,
            len(d.menu),
            d.mode,
            d.macro,
            *addresses,
            self.arrays[-1].ctypes.data,
        )
        return self

    def __init__(self, decision, *, packer=None):
        d = decision.validate()
        nodes, ids, priors, rows = [], [], {}, []
        roots, positions = {}, {}
        histories = Counter(row.role for row in d.board if row.role in ("history", "past_enemy"))

        def visit(row, kind, weight):
            index = len(nodes)
            nodes.append(None)
            rows.append(row)
            ids.extend(row.tags)
            tag_end = len(ids)
            counts = Counter((c.role, c.relation) for c in row.children if not c.extra)
            for c in row.children:
                visit(c, 0, 1.0 if c.extra else counts[c.role, c.relation] ** -0.5)
            prior = -1 if row.prior is None else priors.setdefault(row.prior, len(priors))
            nodes[index] = (len(nodes), tag_end, prior, -1, kind, weight)

        for i, row in enumerate(d.board):
            roots[i] = len(nodes)
            weight = 1.0
            if row.role in histories:
                age = abs(row.fields["age"])
                if not age:
                    raise ValueError("Invalid history age")
                weight = 1.0 / math.sqrt(age * histories[row.role])
            else:
                positions[i] = len(positions) + 1
            visit(row, KINDS.get(row.role, 1), weight)
        for row in d.menu:
            visit(row, 5, 1.0)
        self.nodes = np.array(nodes, NODE)
        for i, row in enumerate(rows):
            if row.target is not None:
                self.nodes["target"][i] = roots[row.target]
        csr = packer.pack_decision(d) if packer else stage(r.live for r in rows)
        if packer:
            csr.validate()
        if len(csr.layouts) != len(rows) or csr.width != 128:
            raise ValueError("Misaligned CSR")
        self.csr = csr
        frozen = np.array([p.row for p in priors], np.float32)
        if frozen.size != 128 * len(priors):
            raise ValueError("Invalid StaticPrior")
        self.arrays = (
            self.nodes,
            *(
                np.asarray(x)
                for x in (csr.offsets, csr.layouts, csr.masks, csr.ordinals, csr.values)
            ),
            np.array(ids, np.int32),
            frozen,
            np.array([[positions[j] if j >= 0 else 0 for j in pair] for pair in d.refs], np.int32),
            np.array(d.event_bias, np.float32),
        )
        self.input = _Input(
            len(rows),
            len(csr.values),
            len(ids),
            len(priors),
            1 + len(positions) + len(histories),
            len(d.menu),
            d.mode,
            d.macro,
            *(x.ctypes.data for x in self.arrays),
        )


class Prepared:
    def __init__(self, decisions):
        self.rows = tuple(r if isinstance(r, Staged) else Staged(r) for r in decisions)
        if not self.rows:
            raise ValueError("Empty native batch")
        self.width = max(r.input.menu for r in self.rows)
        self.inputs = (_Input * len(self.rows))(*(r.input for r in self.rows))


@dataclass(frozen=True)
class Result:
    logits: np.ndarray
    probabilities: np.ndarray
    legal: np.ndarray


class Bound:
    """One caller's outputs. The largest arena is reused across calls on this thread."""

    def __init__(self, actor, batch):
        self.actor = actor
        self.batch = batch
        self.thread = threading.current_thread()
        shape = (len(batch.rows), batch.width)
        capacity = C.c_size_t()
        args = (actor.handle, shape[0], batch.inputs, shape[1], C.pointer(capacity))
        self._run = actor.dll.schema15_run
        _check(self._run(*args, None, None, None, None))
        self.scratch_bytes = capacity.value
        self.output = Result(
            np.empty(shape, np.float32), np.empty(shape, np.float32), np.empty(shape, bool)
        )
        self._args = args
        self._out = tuple(x.ctypes.data for x in vars(self.output).values())
        arena = getattr(actor._local, "arena", None)
        if arena is None or arena.nbytes < capacity.value:
            actor._local.arena = np.empty(max(capacity.value // 4, 1), dtype=np.float32)

    def run(self):
        if threading.current_thread() is not self.thread:
            raise RuntimeError("Bind the batch on the calling thread")
        _check(self._run(*self._args, self.actor._local.arena.ctypes.data, *self._out))
        return self.output
