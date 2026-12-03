"""Thread-local workspaces for the Schema 11 OpenBLAS actor."""

import ctypes as C
from functools import lru_cache
import os
from threading import local

from schema10_native import BASE, NativeForward as NativeForward10, open_library
from schema11_features import ATTENTION_ROLES, FIELDS, ROLE_IDS
from schema11_model import checkpoint_configuration, layer_count, shapes


_local = local()


@lru_cache(maxsize=1)
def library():
    dll = open_library(11, os.getenv("PUBLIC_SCHEMA11_DLL"))
    if dll is not None:
        dll.schema11_pool_roles.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
        dll.schema11_pool_roles.restype = None
    return dll


class NativeForward(NativeForward10):
    schema = 11
    fields = FIELDS
    base = (*BASE, "pool_query")

    def __init__(self, dll, configuration, expected):
        super().__init__(dll, configuration, expected)
        names = (*ATTENTION_ROLES, "pile_attention", "enemy", "equipment", "macro",
                 "intent", "relic", "hallway_odds", "elite_odds", "event_odds")
        roles = (C.c_int * len(names))(*(ROLE_IDS[name] for name in names))
        dll.schema11_pool_roles(self.handle, roles)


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
