"""Schema 13 OpenBLAS actor and thread-local inference workspace."""

import ctypes as C
import os
from functools import lru_cache
from pathlib import Path
from threading import local

from schema10_native import BASE, NativeForward as NativeForward10, open_library
from schema12_features import ATTENTION_ROLES, WIRE_FIELDS
from schema13_features import DECK_ROLES, ROLE_IDS
from schema13_model import VALUE_BINS, VALUE_MAX, actor_shapes, checkpoint_configuration, layer_count, RESIDUALS
from settings import REPO


DLL = REPO / "artifacts/public-ppo-schema13-fp32/schema13_actor.dll"
_local = local()


def library(runtime=None):
    mode = os.getenv("PUBLIC_SCHEMA13_INFERENCE", "auto")
    if mode == "numpy":
        return None
    if mode not in ("auto", "native"):
        raise ValueError(f"Unknown Schema 13 inference backend {mode!r}")
    override = os.getenv("PUBLIC_SCHEMA13_DLL")
    # The live actors pin an absolute DLL. Cache on that string directly;
    # open_library constructs and resolves its Path only on a cache miss.
    if override and os.path.isabs(override):
        return _library(mode, (override,))
    runtime = runtime or os.getenv("PUBLIC_PATCH_RUNTIME")
    candidates = [Path(override)] if override else [DLL]
    if not override and runtime:
        candidates.insert(0, Path(runtime) / DLL.name)
    # open_library resolves the DLL once on a cache miss. On Windows,
    # resolving it here would open the file for every inference batch.
    return _library(mode, tuple(path.absolute() for path in candidates))


@lru_cache(maxsize=1)
def _library(mode, candidates):
    errors = []
    for path in candidates:
        try:
            dll = open_library(13, Path(path))
            if dll is None:
                continue
            dll.schema13_abi_version.argtypes, dll.schema13_abi_version.restype = [], C.c_int
            if dll.schema13_abi_version() != 0x000D0001:
                raise OSError("Incompatible Schema 13 actor ABI")
            dll.schema13_deck_roles.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.c_int]
            dll.schema13_deck_roles.restype = C.c_int
            dll.schema13_pool_roles.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
            dll.schema13_pool_roles.restype = None
            dll.schema13_max_batch.argtypes, dll.schema13_max_batch.restype = [], C.c_int
            dll.schema13_pack_weights.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
            dll.schema13_pack_weights.restype = C.c_int
            if hasattr(dll, "schema13_panel_status"):
                dll.schema13_panel_status.argtypes = [C.c_void_p]
                dll.schema13_panel_status.restype = C.c_int
            if hasattr(dll, "schema13_memo_hits"):
                for counter in (dll.schema13_memo_hits, dll.schema13_memo_probes):
                    counter.argtypes, counter.restype = [C.c_void_p], C.c_uint64
            dll.schema13_value_bins.argtypes, dll.schema13_value_bins.restype = [], C.c_int
            dll.schema13_value_max.argtypes, dll.schema13_value_max.restype = [], C.c_float
            if dll.schema13_value_bins() != VALUE_BINS or dll.schema13_value_max() != VALUE_MAX:
                raise OSError("Incompatible Schema 13 critic ABI")
            dll.max_batch = dll.schema13_max_batch()
            if dll.max_batch != 4:
                raise OSError("Incompatible Schema 13 batch ABI")
            return dll
        except (OSError, AttributeError) as exc:
            errors.append(f"{path}: {exc}")
    if mode == "native":
        raise RuntimeError(f"Could not load the native Schema 13 actor DLL: {'; '.join(errors)}")
    return None


class NativeForward(NativeForward10):
    schema = 13
    fields = WIRE_FIELDS
    base = (*BASE, "pool_query")

    def __init__(self, dll, configuration, expected):
        self.dll = dll
        self.max_batch = dll.max_batch
        super().__init__(dll, configuration, expected)
        self.names += RESIDUALS
        self.pointers = (C.c_void_p * len(self.names))()
        names = (*ATTENTION_ROLES, "pile_attention", "enemy", "equipment", "macro",
                 "intent", "relic", "hallway_odds", "elite_odds", "event_odds")
        roles = (C.c_int * len(names))(*(ROLE_IDS[name] for name in names))
        dll.schema13_pool_roles(self.handle, roles)

    def bind(self, weights, expected):
        # A failed bind must force a complete rebind before the next inference.
        self.weights = None
        ids = (C.c_int * len(DECK_ROLES))(*(ROLE_IDS[name] for name in DECK_ROLES))
        if not self.dll.schema13_deck_roles(self.handle, ids, len(ids)):
            raise ValueError("Invalid native Schema 13 deck roles")
        super().bind(weights, expected)
        if not self.dll.schema13_pack_weights(self.handle, self.pointers):
            self.weights = None
            raise MemoryError("Could not prepack Schema 13 actor weights")
        status = getattr(self.dll, "schema13_panel_status", None)
        self.panel_status = ("private", "publisher", "reader")[status(self.handle)] if status else "private"
        self.weights = weights


def panel_status():
    """Report the latest successful binding on the current inference thread."""
    workspace = getattr(_local, "workspace", None)
    if workspace is None or workspace.weights is None:
        return "inactive"
    return workspace.panel_status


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
