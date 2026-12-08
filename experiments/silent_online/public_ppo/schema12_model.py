"""Schema 12 FP32 checkpoint loading and NumPy inference."""

import os

import numpy as np

import schema11_model as previous
from schema10_model import forward_numpy
from schema12_features import FIELDS, ID_VERSION, collate


DEFAULT_LAYERS = previous.DEFAULT_LAYERS
DEFAULT_WIDTH = 256
metadata = previous.metadata
layer_count = previous.layer_count


def configuration(width=None, heads=None):
    width = os.getenv("PUBLIC_MODEL_WIDTH", DEFAULT_WIDTH) if width is None else width
    return previous.configuration(width, heads)


def checkpoint_configuration(weights):
    if int(weights["schema"]) != 12 or int(weights["id_version"]) != ID_VERSION:
        raise ValueError("Incompatible Schema 12 checkpoint or ID version")
    return configuration(weights["width"], weights["heads"])


def shapes(width, layers=DEFAULT_LAYERS):
    return {**previous.shapes(width, layers), "fields": (FIELDS, width)}


def initialize(seed, width=None, heads=None, layers=None):
    width, heads = configuration(width, heads)
    layers = layer_count(layers)
    weights = previous.initialize(seed, width, heads, layers)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(12,)))
    fields = rng.standard_normal((FIELDS - previous.FIELDS, width), dtype=np.float32) * np.float32(0.08)
    return dict(weights, schema=np.array(12), fields=np.concatenate((weights["fields"], fields)))


def load_weights(checkpoint, *, ema=False):
    width, heads = checkpoint_configuration(checkpoint)
    layers = layer_count(checkpoint["layers"])
    result = dict(schema=np.array(12), **metadata(width, heads, layers))
    for name, shape in shapes(width, layers).items():
        array = checkpoint[f"ema__{name}" if ema else name]
        if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid Schema 12 tensor {name}")
        result[name] = array
    return result


def ema_warm_start(checkpoint, width, heads, layers, *, seed):
    weights = load_weights(checkpoint, ema=True)
    if (int(weights["width"]), int(weights["heads"]), int(weights["layers"])) != (width, heads, layers):
        raise ValueError("Incompatible Schema 12 warm-start architecture")
    return weights


def infer_numpy(w, rows, *, with_value=False, all_values=False):
    width, heads = checkpoint_configuration(w)
    return forward_numpy(w, collate(rows), width, heads, layer_count(w["layers"]),
                         with_value=with_value, all_values=all_values, board_pool=previous.board_pool)


def infer(w, rows, *, with_value=False, all_values=False, borrow=False):
    from schema12_native import infer_native, library

    dll = library()
    if dll is not None and isinstance(rows, (list, tuple)) and 1 <= len(rows) <= dll.max_batch:
        return infer_native(dll, w, rows, with_value=with_value, all_values=all_values, borrow=borrow)
    return infer_numpy(w, rows, with_value=with_value, all_values=all_values)
