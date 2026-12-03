"""ctypes binding for the packed schema 10 actor. Each actor thread owns its workspace."""

import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
from threading import local
from weakref import finalize

import numpy as np

from schema10_features import FIELDS
from schema10_model import DEFAULT_LAYERS, checkpoint_configuration, shapes

BASE = (
    "role", "identity", "fields", "query", "state", "past", "policy_in", "policy_bias",
    "policy_out", "policy_offset", "value", "value_bias", "final_scale", "final_bias",
)
LAYER = ("qkv", "out", "up", "down", "attention_scale", "attention_bias", "mlp_scale", "mlp_bias")
_local = local()


class Row(C.Structure):
    _fields_ = [
        ("board", C.c_char_p), ("board_bytes", C.c_size_t),
        ("choices", C.POINTER(C.c_char_p)), ("choice_bytes", C.POINTER(C.c_size_t)),
        ("prior", C.c_void_p), ("choice_count", C.c_int),
    ]


@lru_cache(maxsize=1)
def library():
    return open_library(10)


def open_library(schema, path=None):
    mode = os.getenv(f"PUBLIC_SCHEMA{schema}_INFERENCE", "auto")
    if mode == "numpy":
        return None
    if mode not in ("auto", "native"):
        raise ValueError(f"Unknown schema {schema} inference backend {mode!r}")
    path = Path(path).resolve() if path is not None else Path(__file__).with_name(f"schema{schema}_actor.dll")
    if not path.is_file() and mode == "auto":
        return None
    dll = C.CDLL(str(path))
    signatures = {
        "init": ([], None), "blas_config": ([], C.c_char_p),
        "create": ([C.c_int] * 6, C.c_void_p), "destroy": ([C.c_void_p], None),
        "reset_embeddings": ([C.c_void_p], None),
        "forward": ([C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(Row), C.c_int,
                     C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_int], C.c_int),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(dll, f"schema{schema}_{name}")
        function.argtypes, function.restype = arguments, result
    getattr(dll, f"schema{schema}_init")()
    return dll


class NativeForward:
    schema = 10
    max_batch = 2
    fields = FIELDS
    base = BASE

    def __init__(self, dll, configuration, expected):
        width, heads, layers = configuration
        prefix = f"schema{self.schema}_"
        self.forward = getattr(dll, prefix + "forward")
        self.reset_embeddings = getattr(dll, prefix + "reset_embeddings")
        self.handle = getattr(dll, prefix + "create")(
            width, heads, layers, self.fields, expected["role"][0], expected["identity"][0])
        if not self.handle:
            raise MemoryError(f"Could not allocate schema {self.schema} actor workspace")
        finalize(self, getattr(dll, prefix + "destroy"), self.handle)
        self.configuration = configuration
        self.weights = None
        self.names = self.base + tuple(f"{name}{i}" for i in range(layers) for name in LAYER)
        self.pointers = (C.c_void_p * len(self.names))()
        self.rows = (Row * self.max_batch)()
        self.row_views = tuple(self.rows)
        self.value = np.empty(self.max_batch, np.float32)
        self.macro = np.empty(self.max_batch, np.float32)
        self.value_address = self.value.ctypes.data
        self.macro_address = self.macro.ctypes.data
        self.reserve(64)

    def reserve(self, capacity):
        self.capacity = capacity
        self.logits = np.empty((self.max_batch, capacity), np.float32)
        self.logits_address = self.logits.ctypes.data
        self.docs = [(C.c_char_p * capacity)() for _ in self.row_views]
        self.lengths = [(C.c_size_t * capacity)() for _ in self.row_views]
        for row, docs, lengths in zip(self.row_views, self.docs, self.lengths, strict=True):
            row.choices = docs
            row.choice_bytes = lengths

    def bind(self, weights, expected):
        # Also retain any contiguous arrays created for this weight generation.
        self.arrays = tuple(np.asarray(weights[name], dtype=np.float32, order="C") for name in self.names)
        for i, (name, tensor) in enumerate(zip(self.names, self.arrays, strict=True)):
            if tensor.shape != expected[name]:
                raise ValueError(f"Invalid schema {self.schema} actor tensor {name}")
            self.pointers[i] = tensor.ctypes.data
        self.reset_embeddings(self.handle)
        self.weights = weights

    def __call__(self, rows, *, with_value, all_values, borrow):
        count = max(len(row[1]) for row in rows)
        if count > self.capacity:
            self.reserve(2 * count)
        for i, (board, choices, prior, *_) in enumerate(rows):
            if not (isinstance(prior, np.ndarray) and prior.dtype == np.float32
                    and prior.shape == (len(choices),) and prior.flags.c_contiguous):
                raise ValueError(f"Invalid packed schema {self.schema} prior")
            row, docs, lengths = self.row_views[i], self.docs[i], self.lengths[i]
            row.board = board
            row.board_bytes = len(board)
            row.choice_count = len(choices)
            row.prior = prior.ctypes.data
            for j, doc in enumerate(choices):
                docs[j] = doc
                lengths[j] = len(doc)
        batch = len(rows)
        error = self.forward(
            self.handle, self.pointers, self.rows, batch, self.logits_address,
            self.capacity, self.value_address, self.macro_address, borrow,
        )
        if error == 1:
            raise ValueError(f"Invalid packed schema {self.schema} actor row")
        if error:
            raise MemoryError(f"Could not grow schema {self.schema} actor workspace")
        logits = self.logits[:batch, :count]
        if not borrow:
            logits = logits.copy()
        if not (with_value or all_values):
            return logits
        values, macro = self.value[:batch], self.macro[:batch]
        if not borrow:
            values, macro = values.copy(), macro.copy() if all_values else None
        return (logits, values, macro) if all_values else (logits, values)


def infer_native(dll, weights, rows, *, with_value, all_values, borrow):
    workspace = getattr(_local, "workspace", None)
    if workspace is None or workspace.weights is not weights:
        width, heads = checkpoint_configuration(weights)
        layers = int(weights.get("layers", DEFAULT_LAYERS))
        config = width, heads, layers
        expected = shapes(width, layers)
        if workspace is None or workspace.configuration != config:
            workspace = _local.workspace = NativeForward(dll, config, expected)
        workspace.bind(weights, expected)
    return workspace(rows, with_value=with_value, all_values=all_values, borrow=borrow)
