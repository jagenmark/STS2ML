"""FP32 Schema 13 policy, distributional critics, and paired checkpoint import."""

import hashlib
import json

import numpy as np

import schema12_model as s12
from schema13_features import FIELDS, ID_VERSION, collate
from schema12_model import (
    DEFAULT_LAYERS, DEFAULT_WIDTH, VALUE_BINS, VALUE_CENTERS, VALUE_EDGES, VALUE_MAX,
    VALUE_MIN, VALUE_SIGMA, configuration, layer_count, metadata,
)


RANK = 32
RESIDUALS = ("ctx_skip", "deck_q", "deck_kv", "deck_out")
STAGED_SHA256 = "c779b5d571537e885b595e628ce7277b4b397756932e5c72f825487e8298d1f4"


def checkpoint_configuration(weights):
    if int(weights["schema"]) != 13 or int(weights["id_version"]) != ID_VERSION:
        raise ValueError("Incompatible Schema 13 checkpoint or ID version")
    return configuration(weights["width"], weights["heads"])


def actor_shapes(width, layers=DEFAULT_LAYERS):
    result = s12.actor_shapes(width, layers)
    del result["preview_mix"]
    return dict(result, fields=(FIELDS, width), ctx_skip=(width, width), deck_q=(width, RANK),
                deck_kv=(width, 2 * RANK), deck_out=(RANK,))


def shapes(width, layers=DEFAULT_LAYERS):
    return dict(actor_shapes(width, layers), aux_weight=(s12.AUX_OUTPUTS, width), aux_bias=(s12.AUX_OUTPUTS,))


def residuals(seed, width):
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(13,)))
    scale = np.float32(width ** -0.5)
    return dict(ctx_skip=np.zeros((width, width), np.float32),
                deck_q=rng.standard_normal((width, RANK), dtype=np.float32) * scale,
                deck_kv=rng.standard_normal((width, 2 * RANK), dtype=np.float32) * scale,
                deck_out=np.zeros(RANK, np.float32))


def initialize(seed, width=None, heads=None, layers=None):
    width, heads = configuration(width, heads)
    layers = layer_count(layers)
    weights = dict(schema=np.array(13), **metadata(width, heads, layers), **residuals(seed, width))
    rng = np.random.default_rng(seed)
    for key, shape in shapes(width, layers).items():
        if key in weights:
            continue
        if "_scale" in key:
            weights[key] = np.ones(shape, np.float32)
        elif "bias" in key or key in ("policy_offset", "aux_weight"):
            weights[key] = np.zeros(shape, np.float32)
        else:
            weights[key] = rng.standard_normal(shape, dtype=np.float32) * np.float32(0.08)
    return weights


def load_weights(checkpoint, *, ema=False):
    width, heads = checkpoint_configuration(checkpoint)
    layers = layer_count(checkpoint["layers"])
    result = dict(schema=np.array(13), **metadata(width, heads, layers))
    for name, shape in shapes(width, layers).items():
        array = checkpoint[f"ema__{name}" if ema else name]
        if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid Schema 13 tensor {name}")
        result[name] = array
    return result


def ema_warm_start(checkpoint, width, heads, layers, *, seed):
    weights = load_weights(checkpoint, ema=True)
    if (int(weights["width"]), int(weights["heads"]), int(weights["layers"])) != (width, heads, layers):
        raise ValueError("Incompatible Schema 13 warm-start architecture")
    return weights


def warm_start_s13_from_s12(source, *, expected_sha256, generation, runtime_identity, seed=1129):
    """Import both policies from the same hashed file handle. Provenance travels with the pair."""
    if generation < 0:
        raise ValueError("Source generation must be nonnegative")
    with open(source, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256.lower():
            raise ValueError("Schema 12 source SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            for key in ("schema", "id_version", "width", "heads", "layers", "ema_steps"):
                scalar = archive[key]
                if scalar.shape != () or scalar.dtype.kind not in "iu" or int(scalar) < 0:
                    raise ValueError(f"Invalid Schema 12 metadata {key}")
            if int(archive["id_version"]) != 3:
                raise ValueError("Schema 13 migration requires the parity4 ID version 3 catalog")
            width, heads = s12.checkpoint_configuration(archive)
            layers = layer_count(archive["layers"])
            if (width, heads, layers) != (256, 8, 4):
                raise ValueError("Expected the 256-wide, eight-head, four-layer source")
            provenance = dict(source_sha256=digest, source_generation=generation,
                              source_ema_steps=int(archive["ema_steps"]), seed=seed, runtime=runtime_identity)
            new = residuals(seed, width)
            pair = dict(schema=np.array(13), **metadata(width, heads, layers), ema_steps=np.array(0))
            for ema in (False, True):
                prefix = "ema__" if ema else ""
                old = s12.load_weights(archive, ema=ema)
                bias_scale = float(np.abs(old["value_bias"]).max())
                weight_norm = float(np.linalg.norm(old["value"]))
                if bias_scale >= 100 or weight_norm >= 100:
                    raise ValueError("Schema 13 requires ordinary-scale distilled HL-Gauss critics")
                mix = old["preview_mix"]
                provenance["ema" if ema else "raw"] = dict(preview_mix=float(mix[0]),
                    critic_bias_abs_max=bias_scale, critic_weight_l2=weight_norm)
                fields = np.concatenate((old["fields"], mix * old["fields"][list(s12.CORRECTION_INDICES)]))
                if not np.isfinite(fields).all():
                    raise ValueError("Nonfinite folded preview fields")
                np.testing.assert_array_equal(fields, s12.projected_fields(old))
                tensors = dict(old, fields=fields, **{k: v.copy() for k, v in new.items()})
                pair.update({prefix + name: tensors[name] for name in shapes(width, layers)})
    pair["schema13_provenance"] = np.array(json.dumps(provenance, sort_keys=True))
    return pair


def normalize(x):
    centered = x - x.mean(-1, keepdims=True)
    return centered / np.sqrt((centered * centered).mean(-1, keepdims=True) + np.float32(1e-5))


def infer_numpy(w, rows, *, with_value=False, all_values=False):
    width, heads = checkpoint_configuration(w)
    arrays = collate(rows)
    deck_rows, deck_map, owners, tiles, index = arrays[23:]

    def deck_score(embedded, candidate):
        result = np.zeros(len(candidate), np.float32)
        active = np.flatnonzero(index)
        groups = owners[(index[active] - 1) // tiles.shape[1]]
        for group, deck in enumerate(deck_map):
            choices = active[groups == group]
            q = normalize(candidate[choices]) @ w["deck_q"]
            kv = normalize(embedded[deck_rows[deck[deck > 0] - 1]]) @ w["deck_kv"]
            k, v = np.split(kv, 2, axis=1)
            scores = (q @ k.T) * np.float32(RANK ** -0.5)
            gates = np.exp(scores - scores.max(1, keepdims=True))
            m = (gates / gates.sum(1, keepdims=True)) @ v
            result[choices] = ((q * m) @ w["deck_out"]) * np.float32(RANK ** -0.5)
        return result

    return s12._infer_arrays(w, width, heads, layer_count(w["layers"]), arrays[:23], w["fields"],
                             with_value=with_value, all_values=all_values, deck_score=deck_score,
                             context=lambda z: np.tanh(z) + normalize(z) @ w["ctx_skip"])


def infer(w, rows, *, with_value=False, all_values=False, borrow=False):
    from schema13_native import infer_native, library

    dll = library()
    if dll is not None and isinstance(rows, (list, tuple)) and 1 <= len(rows) <= dll.max_batch:
        return infer_native(dll, w, rows, with_value=with_value, all_values=all_values, borrow=borrow)
    return infer_numpy(w, rows, with_value=with_value, all_values=all_values)
