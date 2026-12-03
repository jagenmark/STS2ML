"""Schema 11 configuration, checkpoint loading and NumPy inference."""

import os

import numpy as np

import schema10_model as base
from schema11_features import ATTENTION_ROLES, FIELDS, ID_VERSION, MODEL_IDS, ROLE_IDS, collate


DEFAULT_LAYERS = 4
WIDTHS = (128, 192, 256)


def configuration(width=None, heads=None):
    width = int(os.getenv("PUBLIC_MODEL_WIDTH", "128") if width is None else width)
    heads = int(os.getenv("PUBLIC_MODEL_HEADS", width // 32) if heads is None else heads)
    if width not in WIDTHS or heads != width // 32:
        raise ValueError(f"Schema 11 requires width in {WIDTHS} and one head per 32 channels")
    return width, heads


def layer_count(layers=None):
    count = int(os.getenv("PUBLIC_MODEL_LAYERS", DEFAULT_LAYERS) if layers is None else layers)
    if count < 1:
        raise ValueError("Schema 11 requires at least one layer")
    return count


def metadata(width, heads, layers=DEFAULT_LAYERS):
    return dict(id_version=np.array(ID_VERSION), width=np.array(width),
                heads=np.array(heads), layers=np.array(layers))


def checkpoint_configuration(weights):
    if int(weights["schema"]) != 11 or int(weights["id_version"]) != ID_VERSION:
        raise ValueError("Incompatible schema 11 checkpoint or ID version")
    return configuration(weights["width"], weights["heads"])


def shapes(width, layers=DEFAULT_LAYERS):
    return {**base.shapes(width, layers), "role": (len(ROLE_IDS) + 1, width),
            "identity": (len(MODEL_IDS) + 1, width), "fields": (FIELDS, width),
            "pool_query": (len(ATTENTION_ROLES), width)}


def initialize(seed, width=None, heads=None, layers=None):
    width, heads = configuration(width, heads)
    layers = layer_count(layers)
    rng = np.random.default_rng(seed)
    weights = dict(schema=np.array(11), **metadata(width, heads, layers))
    for key, shape in shapes(width, layers).items():
        if "_scale" in key:
            weights[key] = np.ones(shape, np.float32)
        elif "bias" in key or key == "policy_offset":
            weights[key] = np.zeros(shape, np.float32)
        else:
            weights[key] = rng.standard_normal(shape, dtype=np.float32) * np.float32(0.08)
    return weights


def compatible_fields(array):
    """Older Schema 11 checkpoints have no weight for the appended delta_cards field."""
    if array.ndim == 2 and array.shape[0] == FIELDS - 1:
        return np.pad(array, ((0, 1), (0, 0)))
    return array


def load_weights(checkpoint, *, ema=False):
    width, heads = checkpoint_configuration(checkpoint)
    layers = layer_count(checkpoint["layers"])
    result = dict(schema=np.array(11), **metadata(width, heads, layers))
    for name, shape in shapes(width, layers).items():
        array = checkpoint[f"ema__{name}" if ema else name]
        if name == "fields":
            array = compatible_fields(array)
        if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid schema 11 tensor {name}")
        result[name] = array
    return result


def ema_warm_start(checkpoint, width, heads, layers, *, seed):
    weights = load_weights(checkpoint, ema=True)
    if (int(weights["width"]), int(weights["heads"]), int(weights["layers"])) != (width, heads, layers):
        raise ValueError("Incompatible schema 11 warm-start architecture")
    return weights


def board_pool(w, embedded, roots, root_mask, rows, offsets, owners, heads, pools):
    children = embedded[rows]
    queries = np.concatenate((np.zeros_like(w["pool_query"][:1]), w["pool_query"]))
    scores = np.sum(children * queries[heads], axis=1) * np.float32(embedded.shape[1] ** -0.5)
    starts = offsets[:-1]
    gates = np.exp(scores - np.maximum.reduceat(scores, starts)[owners])
    means = np.add.reduceat(children * gates[:, None], starts, axis=0)
    means /= np.add.reduceat(gates, starts)[:, None]
    means[0] = 0
    return embedded[roots] * root_mask[:, None] + means[pools[:, 0]] + means[pools[:, 1]]


def infer_numpy(w, rows, *, with_value=False, all_values=False):
    width, heads = checkpoint_configuration(w)
    if w["fields"].shape[0] != FIELDS:
        w = dict(w, fields=compatible_fields(w["fields"]))
    return base.forward_numpy(w, collate(rows), width, heads, layer_count(w["layers"]),
                              with_value=with_value, all_values=all_values, board_pool=board_pool)


def infer(w, rows, *, with_value=False, all_values=False, borrow=False):
    from schema11_native import infer_native, library

    dll = library()
    if isinstance(rows, (list, tuple)) and 1 <= len(rows) <= 2:
        if dll is not None:
            return infer_native(dll, w, rows, with_value=with_value, all_values=all_values, borrow=borrow)
    return infer_numpy(w, rows, with_value=with_value, all_values=all_values)
