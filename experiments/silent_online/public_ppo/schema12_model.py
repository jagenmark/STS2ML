"""Schema 12 FP32 checkpoint loading and NumPy inference."""

import os

import numpy as np

import schema11_model as previous
from schema10_model import norm
from schema12_aux import AUX_OUTPUTS
from schema12_features import CORRECTION_INDICES, FIELDS, ID_VERSION, collate


DEFAULT_LAYERS = previous.DEFAULT_LAYERS
DEFAULT_WIDTH = 256
metadata = previous.metadata
layer_count = previous.layer_count

# Preserve the calibrated HL-Gauss bandwidth and approximately the old bin
# width while adding headroom for late-game bootstrap targets.
VALUE_BINS = 59
VALUE_MIN, VALUE_MAX = -2.0, 14.0
VALUE_STEP = (VALUE_MAX - VALUE_MIN) / VALUE_BINS
VALUE_SIGMA = 0.9 * 14 / 51
VALUE_EDGES = np.linspace(VALUE_MIN, VALUE_MAX, VALUE_BINS + 1, dtype=np.float32)
VALUE_CENTERS = (VALUE_MIN + (np.arange(VALUE_BINS, dtype=np.float32) + 0.5) * np.float32(VALUE_STEP))


def configuration(width=None, heads=None):
    width = os.getenv("PUBLIC_MODEL_WIDTH", DEFAULT_WIDTH) if width is None else width
    return previous.configuration(width, heads)


def checkpoint_configuration(weights):
    if int(weights["schema"]) != 12 or int(weights["id_version"]) != ID_VERSION:
        raise ValueError("Incompatible Schema 12 checkpoint or ID version")
    return configuration(weights["width"], weights["heads"])


def actor_shapes(width, layers=DEFAULT_LAYERS):
    return {**previous.shapes(width, layers), "fields": (FIELDS, width),
            "preview_mix": (1,),
            "value": (2 * VALUE_BINS, width), "value_bias": (2 * VALUE_BINS,)}


def shapes(width, layers=DEFAULT_LAYERS):
    return {**actor_shapes(width, layers), "aux_weight": (AUX_OUTPUTS, width), "aux_bias": (AUX_OUTPUTS,)}


def lift_values(weight, bias):
    # Expanding -(center - v)^2 / (2*sigma^2) drops the shared v^2 term.
    # This samples a Gaussian centered at the old scalar prediction with
    # a single affine layer, preserving its mean away from the support edges.
    slopes = VALUE_CENTERS / np.float32(VALUE_SIGMA**2)
    offsets = -0.5 * VALUE_CENTERS * slopes
    return ((weight[:, None, :] * slopes[None, :, None]).reshape(2 * VALUE_BINS, -1),
            (bias[:, None] * slopes + offsets).reshape(-1))


def initialize(seed, width=None, heads=None, layers=None):
    width, heads = configuration(width, heads)
    layers = layer_count(layers)
    weights = previous.initialize(seed, width, heads, layers)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(12,)))
    fields = rng.standard_normal((FIELDS - previous.FIELDS, width), dtype=np.float32) * np.float32(0.08)
    weight, bias = lift_values(weights["value"], weights["value_bias"])
    return dict(weights, schema=np.array(12), fields=np.concatenate((weights["fields"], fields)),
                preview_mix=np.ones(1, np.float32),
                value=weight, value_bias=bias, aux_weight=np.zeros((AUX_OUTPUTS, width), np.float32),
                aux_bias=np.zeros(AUX_OUTPUTS, np.float32))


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
    layers = layer_count(w["layers"])
    return _infer_arrays(w, width, heads, layers, collate(rows), projected_fields(w),
                        with_value=with_value, all_values=all_values)


def _infer_arrays(w, width, heads, layers, arrays, fields, *, with_value, all_values,
                 context=np.tanh, deck_score=None):
    (bi, bf, bg, b_index, b_mask, hi, hf, h_mask, ci, cf, cg, refs, c_index,
     valid, combat, prior, *board_plan) = arrays

    def embed(ids, x):
        return np.tanh(w["role"][ids[..., 0]] + w["identity"][ids[..., 1]] + x @ fields)

    def pool(h, segments):
        start = segments[:-1]
        root = h[start]
        children = np.add.reduceat(h, start, axis=0) - root
        scale = np.maximum(1, np.diff(segments) - 1).astype(np.float32)
        return root + children / scale[:, None]

    embedded = embed(bi, bf)
    tokens = previous.board_pool(w, embedded, *board_plan)[b_index]
    head_size = width // heads
    batch, length, _ = tokens.shape
    for i in range(layers):
        x = norm(tokens, w[f"attention_scale{i}"], w[f"attention_bias{i}"])
        qkv = (x @ w[f"qkv{i}"]).reshape(batch, length, 3, heads, head_size)
        q, k, v = qkv.transpose(2, 0, 3, 1, 4)
        score = (q @ k.swapaxes(-1, -2)) * (head_size ** -0.5)
        score = np.where(b_mask[:, None, None, :], score, -np.inf)
        attention = np.exp(score - score.max(-1, keepdims=True))
        attention /= attention.sum(-1, keepdims=True)
        tokens = tokens + (attention @ v).transpose(0, 2, 1, 3).reshape(tokens.shape) @ w[f"out{i}"]
        x = norm(tokens, w[f"mlp_scale{i}"], w[f"mlp_bias{i}"])
        tokens = tokens + np.maximum(x @ w[f"up{i}"], 0) @ w[f"down{i}"]
    tokens = norm(tokens, w["final_scale"], w["final_bias"])
    gate = np.exp(np.tanh(tokens @ w["query"])) * b_mask
    board = (tokens * gate[..., None]).sum(1) / gate.sum(1, keepdims=True)
    h = embed(hi, hf) * h_mask[..., None]
    history = h.sum(1) / np.maximum(1, h_mask.sum(1, keepdims=True)).astype(np.float32)
    ctx = context(board @ w["state"] + history @ w["past"])
    owner, card, target = refs.T
    candidate = pool(embed(ci, cf), cg)
    x = np.concatenate((candidate, tokens[owner, np.maximum(card, 0)] * (card >= 0)[:, None],
                        tokens[owner, np.maximum(target, 0)] * (target >= 0)[:, None], ctx[owner]), 1)
    scores = np.empty(len(owner), np.float32)
    for domain in (False, True):
        take = combat[owner] == domain
        h = np.maximum(x[take] @ w["policy_in"][int(domain)] + w["policy_bias"][int(domain)], 0)
        scores[take] = h @ w["policy_out"][int(domain)] + w["policy_offset"][int(domain)]
    if deck_score is not None:
        scores += deck_score(embedded, candidate)
    logits = np.where(valid, scores[c_index] + prior, prior)
    if not (with_value or all_values):
        return logits
    distributions = (ctx @ w["value"].T + w["value_bias"]).reshape(batch, 2, VALUE_BINS)
    probabilities = np.exp(distributions - distributions.max(axis=-1, keepdims=True))
    values = (probabilities * VALUE_CENTERS).sum(-1) / probabilities.sum(-1)
    value = np.where(combat, values[:, 1], values[:, 0])
    return (logits, value, values[:, 0]) if all_values else (logits, value)


def projected_fields(weights):
    fields = weights["fields"]
    return np.concatenate((fields, weights["preview_mix"] * fields[list(CORRECTION_INDICES)]))


def infer(w, rows, *, with_value=False, all_values=False, borrow=False):
    from schema12_native import infer_native, library

    dll = library()
    if dll is not None and isinstance(rows, (list, tuple)) and 1 <= len(rows) <= dll.max_batch:
        return infer_native(dll, w, rows, with_value=with_value, all_values=all_values, borrow=borrow)
    return infer_numpy(w, rows, with_value=with_value, all_values=all_values)
