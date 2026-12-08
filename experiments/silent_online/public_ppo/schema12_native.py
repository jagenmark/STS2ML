"""Schema 12 OpenBLAS actor and thread-local inference workspace."""

import ctypes as C
import os
from functools import lru_cache
from pathlib import Path
from threading import local

from schema10_native import BASE, NativeForward as NativeForward10, open_library
from schema12_features import ATTENTION_ROLES, ROLE_IDS, WIRE_FIELDS
from schema12_model import VALUE_BINS, VALUE_MAX, actor_shapes, checkpoint_configuration, layer_count, projected_fields
from settings import REPO


DLL = REPO / "artifacts/public-ppo-schema12-fp32/schema12_actor.dll"
_local = local()


@lru_cache(maxsize=1)
def library(runtime=None):
    mode = os.getenv("PUBLIC_SCHEMA12_INFERENCE", "auto")
    if mode == "numpy":
        return None
    if mode not in ("auto", "native"):
        raise ValueError(f"Unknown Schema 12 inference backend {mode!r}")
    override = os.getenv("PUBLIC_SCHEMA12_DLL")
    runtime = runtime or os.getenv("PUBLIC_PATCH_RUNTIME")
    candidates = [Path(override)] if override else [DLL]
    if not override and runtime:
        candidates.insert(0, Path(runtime) / DLL.name)
    errors = []
    for path in candidates:
        try:
            dll = open_library(12, path)
            if dll is None:
                continue
            dll.schema12_pool_roles.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
            dll.schema12_pool_roles.restype = None
            dll.schema12_max_batch.argtypes, dll.schema12_max_batch.restype = [], C.c_int
            dll.schema12_pack_weights.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
            dll.schema12_pack_weights.restype = C.c_int
            dll.schema12_value_bins.argtypes, dll.schema12_value_bins.restype = [], C.c_int
            dll.schema12_value_max.argtypes, dll.schema12_value_max.restype = [], C.c_float
            if dll.schema12_value_bins() != VALUE_BINS or dll.schema12_value_max() != VALUE_MAX:
                raise OSError("Incompatible Schema 12 critic ABI")
            dll.max_batch = dll.schema12_max_batch()
            return dll
        except (OSError, AttributeError) as exc:
            errors.append(f"{path}: {exc}")
    if mode == "native":
        raise RuntimeError(f"Could not load the native Schema 12 actor DLL: {'; '.join(errors)}")
    return None


class NativeForward(NativeForward10):
    schema = 12
    fields = WIRE_FIELDS
    base = (*BASE, "pool_query")

    def __init__(self, dll, configuration, expected):
        self.dll = dll
        self.max_batch = dll.max_batch
        super().__init__(dll, configuration, expected)
        names = (*ATTENTION_ROLES, "pile_attention", "enemy", "equipment", "macro",
                 "intent", "relic", "hallway_odds", "elite_odds", "event_odds")
        roles = (C.c_int * len(names))(*(ROLE_IDS[name] for name in names))
        dll.schema12_pool_roles(self.handle, roles)

    def bind(self, weights, expected):
        super().bind(dict(weights, fields=projected_fields(weights)),
                     dict(expected, fields=(WIRE_FIELDS, self.configuration[0])))
        if not self.dll.schema12_pack_weights(self.handle, self.pointers):
            self.weights = None
            raise MemoryError("Could not prepack Schema 12 actor weights")
        self.weights = weights


def infer_native(dll, weights, rows, *, with_value=False, all_values=False, borrow=False):
    workspace = getattr(_local, "workspace", None)
    if workspace is None or workspace.dll is not dll or workspace.weights is not weights:
        width, heads = checkpoint_configuration(weights)
        layers = layer_count(weights["layers"])
        config = width, heads, layers
        expected = actor_shapes(width, layers)
        if workspace is None or workspace.dll is not dll or workspace.configuration != config:
            workspace = _local.workspace = NativeForward(dll, config, expected)
        workspace.bind(weights, expected)
    return workspace(rows, with_value=with_value, all_values=all_values, borrow=borrow)
