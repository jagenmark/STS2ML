"""Torch-free S16 ABI 2 owner, immutable actor and asynchronous collection queue."""

import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import struct
import threading
from types import SimpleNamespace
import weakref

import numpy as np

from .base import manifest
from .observation import ACTION_INDEX, CONTEXT_INDEX, contract
from .sparse import Sparse

if "." in __package__:
    from ..schema15 import native_actor as legacy
else:
    from schema15 import native_actor as legacy

ABI = 2
MAGIC = b"S16ACTR\0"
HEADER = struct.Struct("<8s4IQ32s")


def header(size):
    return HEADER.pack(
        MAGIC, ABI, 0x01020304, len(CONTEXT_INDEX), len(ACTION_INDEX), size,
        bytes.fromhex(contract()),
    )


@lru_cache(maxsize=1)
def filename():
    here = Path(__file__).parent
    files = [
        here / "schema16_native.cpp", here / "native_build.py", here / "native.py",
        here / "sparse.py", manifest.HERE / "schema15_native.cpp", manifest.HERE / "memo_records.h",
    ]
    content = [p.read_text(encoding="utf-8").encode() for p in files]
    key = hashlib.sha256(b"\0".join([header(0), *content])).hexdigest()[:20]
    return f"schema16_native-{key}.dll"


@dataclass(frozen=True)
class Library:
    path: Path
    sha256: str

    def verify(self):
        path = Path(self.path).resolve(strict=True)
        if path.name != filename() or hashlib.sha256(path.read_bytes()).hexdigest() != self.sha256:
            raise ValueError("Unpinned or stale S16 native library")
        return path


class _Input(C.Structure):
    _fields_ = [
        ("base", legacy._Input),
        ("rows", C.c_int),
        ("fields", C.c_int),
        ("offset", C.c_void_p),
        ("index", C.c_void_p),
        ("values", C.c_void_p),
    ]


@lru_cache(maxsize=2)
def _load(library):
    path = library.verify()
    dll = C.CDLL(str(path))
    if dll.schema16_abi() != ABI or C.sizeof(_Input) != 144 or hasattr(dll, "schema15_load"):
        raise ValueError("Wrong S16 ABI")
    if dll.schema16_cpu() != 3:
        raise RuntimeError("S16 native requires AVX-512 BF16")
    ptr, integer, size, error = C.c_void_p, C.c_int, C.c_size_t, C.c_char_p
    row = C.POINTER(_Input)
    signatures = {
        "load": (error, [C.c_char_p, size, C.POINTER(ptr)]),
        "free": (None, [ptr]),
        "run": (error, [ptr, integer, row, integer, C.POINTER(size), ptr, ptr, ptr, ptr]),
        "queue": (ptr, [ptr, integer]),
        "submit": (error, [ptr, row, ptr, integer]),
        "wait": (error, [ptr]),
        "close": (C.c_longlong, [ptr]),
        "cached_counts": (integer, [ptr, C.POINTER(C.c_uint64)]),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(dll, "schema16_" + name)
        fn.argtypes, fn.restype = args, result
    library.verify()
    return dll


class Staged:
    """Keep the original S15 buffers alive alongside the sparse owner."""

    def __init__(self, decision):
        self._attach(legacy.Staged(decision.base), Sparse.encode(decision))

    @classmethod
    def _from_stream(cls, base, sparse):
        result = cls.__new__(cls)
        result._attach(base, sparse)
        return result

    def _attach(self, base, sparse):
        self.base, self.sparse = base, sparse
        self.input = _Input(base.input)
        if sparse is not None:
            self.input = _Input(
                base.input,
                len(sparse.offsets) - 1, len(sparse.index),
                sparse.offsets.ctypes.data, sparse.index.ctypes.data, sparse.values.ctypes.data,
            )


class Prepared:
    def __init__(self, decisions):
        self.rows = tuple(d if isinstance(d, Staged) else Staged(d) for d in decisions)
        if not self.rows:
            raise ValueError("Empty S16 native batch")
        self.width = max(row.input.base.menu for row in self.rows)
        self.inputs = (_Input * len(self.rows))(*(row.input for row in self.rows))

    @classmethod
    def accelerated(cls, decisions):
        """One short-lived S15 validation cache per call. Never build an encoder."""
        from .forest import require_extension

        try:
            ext = require_extension()
        except FileNotFoundError:
            # The standalone ABI also supports the checked Python CSR producer.
            return cls(decisions)
        cache = SimpleNamespace(native=ext, payloads=ext.new_cache())

        def stage(d):
            if isinstance(d, Staged):
                return d
            sparse = Sparse.encode(d)
            return Staged._from_stream(legacy.Staged.accelerated(d.base, cache), sparse)

        return cls(stage(d) for d in decisions)


class NativeActor:
    def __init__(self, data, library):
        if not isinstance(data, bytes) or len(data) < HEADER.size + 136:
            raise ValueError("Expected complete S16 actor bytes")
        if not isinstance(library, Library):
            raise TypeError("Expected a pinned S16 library")
        self.dll = _load(library)
        self.handle = C.c_void_p()
        legacy._check(self.dll.schema16_load(data, len(data), C.byref(self.handle)))
        self.release = weakref.finalize(self, self.dll.schema16_free, self.handle)
        fields = struct.unpack_from("<16I", data, HEADER.size + 8)
        self.shape = fields[4], fields[3], fields[7]
        self.bf16 = bool(fields[14])
        self._local = threading.local()

    def bind(self, batch):
        return Bound(self, batch)

    def predict(self, decisions):
        return self.bind(Prepared.accelerated(decisions)).run()


class Bound:
    """Reuse the arena per calling thread and retain immutable owners across runs."""

    def __init__(self, actor, batch):
        self.actor, self.batch = actor, batch
        self.thread = threading.current_thread()
        shape = len(batch.rows), batch.width
        capacity = C.c_size_t()
        self.args = actor.handle, shape[0], batch.inputs, shape[1], C.pointer(capacity)
        self.run_native = actor.dll.schema16_run
        legacy._check(self.run_native(*self.args, None, None, None, None))
        self.output = legacy.Result(
            np.empty(shape, np.float32), np.empty(shape, np.float32), np.empty(shape, bool)
        )
        self.buffers = tuple(x.ctypes.data for x in vars(self.output).values())
        arena = getattr(actor._local, "arena", None)
        if arena is None or arena.nbytes < capacity.value:
            actor._local.arena = np.empty(capacity.value // 4, dtype=np.float32)

    def run(self):
        if self.thread is not threading.current_thread():
            raise RuntimeError("Bind the S16 batch on the calling thread")
        legacy._check(self.run_native(*self.args, self.actor._local.arena.ctypes.data, *self.buffers))
        return self.output


class ScoreQueue:
    """One submission per full menu. Hold all arrays until completion or drained close."""

    def __init__(self, actor, profile=False):
        if not isinstance(actor, NativeActor):
            raise TypeError("Expected an S16 native actor")
        self.actor = actor
        self.keep = [actor, None]
        self.handle = actor.dll.schema16_queue(actor.handle, profile)
        if not self.handle:
            raise RuntimeError("Cannot create S16 scorer")
        self.release = weakref.finalize(self, self._drain, self.handle, self.keep)

    @staticmethod
    def _drain(handle, keep):
        return keep[0].dll.schema16_close(handle)

    @property
    def pending(self):
        return self.keep[1]

    def wait(self):
        if self.pending is not None:
            error = self.actor.dll.schema16_wait(self.handle)
            self.keep[1] = None
            legacy._check(error)

    def submit(self, staged):
        if not self.handle:
            raise RuntimeError("Closed S16 scorer")
        if not isinstance(staged, Staged):
            raise TypeError("Expected a staged S16 owner")
        self.wait()
        logits = np.empty(staged.input.base.menu, np.float32)
        legacy._check(self.actor.dll.schema16_submit(
            self.handle, staged.input, logits.ctypes.data, len(logits)
        ))
        self.keep[1] = (staged, logits)
        return logits

    def close(self):
        try:
            self.wait()
        finally:
            elapsed = self.release()
            self.handle = self.keep[1] = None
        return elapsed
