"""Thread-local workspaces for the Schema 11 OpenBLAS actor."""

import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
from threading import local

from schema10_native import BASE, NativeForward as NativeForward10, open_library
from schema11_features import ATTENTION_ROLES, FIELDS, ROLE_IDS
from schema11_model import checkpoint_configuration, compatible_fields, layer_count, shapes


_local = local()


@lru_cache(maxsize=1)
def library(runtime=None):
    mode = os.getenv("PUBLIC_SCHEMA11_INFERENCE", "auto")
    if mode == "numpy":
        return None
    override = os.getenv("PUBLIC_SCHEMA11_DLL")
    runtime = runtime or os.getenv("PUBLIC_PATCH_RUNTIME")
    local = Path(__file__).with_name("schema11_actor.dll")
    candidates = [Path(override)] if override else [local]
    if not override and runtime:
        candidates.insert(0, Path(runtime) / local.name)
    if mode not in ("auto", "native"):
        raise ValueError(f"Unknown schema 11 inference backend {mode!r}")
    errors = []
    for path in candidates:
        try:
            dll = open_library(11, path)
            if dll is None:
                continue
            dll.schema11_pool_roles.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
            dll.schema11_pool_roles.restype = None
            capacity = getattr(dll, "schema11_max_batch", None)
            if capacity is not None:
                capacity.argtypes, capacity.restype = [], C.c_int
            dll.max_batch = capacity() if capacity is not None else 2
            return dll
        except (OSError, AttributeError) as exc:
            errors.append(f"{path}: {exc}")
    if mode == "native":
        raise RuntimeError(f"Could not load the native Schema 11 actor DLL: {'; '.join(errors)}")
    return None


class NativeForward(NativeForward10):
    schema = 11
    fields = FIELDS
    base = (*BASE, "pool_query")

    def __init__(self, dll, configuration, expected):
        self.max_batch = dll.max_batch
        super().__init__(dll, configuration, expected)
        self.pack_weights = getattr(dll, "schema11_pack_weights", None)
        if self.pack_weights is not None:
            self.pack_weights.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
            self.pack_weights.restype = C.c_int
        names = (*ATTENTION_ROLES, "pile_attention", "enemy", "equipment", "macro",
                 "intent", "relic", "hallway_odds", "elite_odds", "event_odds")
        roles = (C.c_int * len(names))(*(ROLE_IDS[name] for name in names))
        dll.schema11_pool_roles(self.handle, roles)

    def bind(self, weights, expected):
        fields = compatible_fields(weights["fields"])
        bound = weights if fields is weights["fields"] else dict(weights, fields=fields)
        super().bind(bound, expected)
        if self.pack_weights is not None and not self.pack_weights(self.handle, self.pointers):
            self.weights = None
            raise MemoryError("Could not prepack Schema 11 actor weights")
        self.weights = weights


def infer_native(dll, weights, rows, *, with_value, all_values, borrow):
    workspace = getattr(_local, "workspace", None)
    if workspace is None or workspace.weights is not weights:
        width, heads = checkpoint_configuration(weights)
        layers = layer_count(weights["layers"])
        config = width, heads, layers
        expected = shapes(width, layers)
        if workspace is None or workspace.configuration != config:
            workspace = _local.workspace = NativeForward(dll, config, expected)
        workspace.bind(weights, expected)
    return workspace(rows, with_value=with_value, all_values=all_values, borrow=borrow)
