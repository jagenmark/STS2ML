"""Schema 10 model configuration and the NumPy actor forward pass."""

import os

import numpy as np

from schema10_features import (
    BASE_ROLE_NAMES, BASE_VOCAB, FIELDS, ID_VERSION, MODEL_IDS, ROLE_IDS, collate,
)

DEFAULT_LAYERS = 3


def configuration(width=None, heads=None):
    width = int(os.getenv("PUBLIC_MODEL_WIDTH", "64")) if width is None else int(width)
    heads = int(os.getenv("PUBLIC_MODEL_HEADS", "4")) if heads is None else int(heads)
    if width < 2 or heads < 1 or width % heads:
        raise ValueError(f"Width {width} must be divisible by {heads} heads")
    return width, heads


def metadata(width, heads, layers=DEFAULT_LAYERS):
    return dict(id_version=np.array(ID_VERSION), width=np.array(width), heads=np.array(heads),
                layers=np.array(layers))


def checkpoint_configuration(weights):
    if int(weights["id_version"]) != ID_VERSION:
        raise ValueError("Incompatible schema 10 ID version")
    return configuration(weights["width"], weights["heads"])


def shapes(width, layers=DEFAULT_LAYERS):
    policy = width // 2
    result = dict(
        role=(len(ROLE_IDS) + 1, width), identity=(len(MODEL_IDS) + 1, width),
        fields=(FIELDS, width), query=(width,), state=(width, width), past=(width, width),
        policy_in=(2, 4 * width, policy), policy_bias=(2, policy),
        policy_out=(2, policy), policy_offset=(2,), value=(2, width), value_bias=(2,),
    )
    for i in range(layers):
        result.update({
            f"qkv{i}": (width, 3 * width), f"out{i}": (width, width),
            f"up{i}": (width, 2 * width), f"down{i}": (2 * width, width),
            f"attention_scale{i}": (width,), f"attention_bias{i}": (width,),
            f"mlp_scale{i}": (width,), f"mlp_bias{i}": (width,),
        })
    result.update(final_scale=(width,), final_bias=(width,))
    return result


def ema_warm_start(checkpoint, width, heads, layers, *, seed):
    """Load EMA parameters for a fresh run, retaining the original embedding prefix."""
    if (int(checkpoint["schema"]) != 10 or int(checkpoint["ema_steps"]) <= 0
            or tuple(int(checkpoint[k]) for k in ("width", "heads", "layers")) != (width, heads, layers)):
        raise ValueError("EMA warm start requires a compatible trained schema 10 checkpoint")
    expected = shapes(width, layers)
    version = int(checkpoint["id_version"])
    source_shapes = expected.copy()
    if version != ID_VERSION:
        if version != BASE_VOCAB["version"] or ID_VERSION <= version:
            raise ValueError("Unsupported schema 10 warm-start ID version")
        for key, prefix, registry in (("role", BASE_ROLE_NAMES, ROLE_IDS),
                                      ("identity", BASE_VOCAB["models"], MODEL_IDS)):
            if any(registry.get(name) != i for i, name in enumerate(prefix, 1)):
                raise ValueError(f"Schema 10 {key} rows are not append-only")
            source_shapes[key] = (len(prefix) + 1, width)

    weights = dict(schema=np.array(10), **metadata(width, heads, layers))
    rng = np.random.default_rng(seed)
    for key, shape in expected.items():
        value = checkpoint[f"ema__{key}"]
        if value.shape != source_shapes[key] or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid EMA warm-start tensor {key}")
        if value.shape != shape:
            appended = rng.normal(0.0, 0.02, (shape[0] - value.shape[0], width)).astype(np.float32)
            value = np.concatenate((value, appended), axis=0)
        weights[key] = value
    return weights


def norm(x, scale, bias):
    centered = x - x.mean(-1, keepdims=True)
    return (centered / np.sqrt((centered * centered).mean(-1, keepdims=True) + 1e-5)) * scale + bias


def infer(w, rows, *, with_value=False, all_values=False, borrow=False):
    if isinstance(rows, (list, tuple)) and 1 <= len(rows) <= 2:
        from schema10_native import infer_native, library

        if dll := library():
            return infer_native(dll, w, rows, with_value=with_value, all_values=all_values, borrow=borrow)
    return infer_numpy(w, rows, with_value=with_value, all_values=all_values)


def infer_numpy(w, rows, *, with_value=False, all_values=False):
    width, heads = checkpoint_configuration(w)
    return forward_numpy(w, collate(rows), width, heads, int(w.get("layers", DEFAULT_LAYERS)),
                         with_value=with_value, all_values=all_values)


def forward_numpy(w, arrays, width, heads, layers, *, with_value, all_values, board_pool=None):
    (bi, bf, bg, b_index, b_mask, hi, hf, h_mask, ci, cf, cg, refs, c_index,
     valid, combat, prior, *board_plan) = arrays

    def embed(ids, x):
        return np.tanh(w["role"][ids[..., 0]] + w["identity"][ids[..., 1]] + x @ w["fields"])

    def pool(h, segments):
        start = segments[:-1]
        root = h[start]
        children = np.add.reduceat(h, start, axis=0) - root
        scale = np.maximum(1, np.diff(segments) - 1).astype(np.float32)
        return root + children / scale[:, None]

    embedded = embed(bi, bf)
    tokens = (pool(embedded, bg) if board_pool is None else board_pool(w, embedded, *board_plan))[b_index]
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
    ctx = np.tanh(board @ w["state"] + history @ w["past"])
    owner, card, target = refs.T
    candidate = pool(embed(ci, cf), cg)
    x = np.concatenate((candidate, tokens[owner, np.maximum(card, 0)] * (card >= 0)[:, None],
                        tokens[owner, np.maximum(target, 0)] * (target >= 0)[:, None], ctx[owner]), 1)
    scores = np.empty(len(owner), np.float32)
    for domain in (False, True):
        take = combat[owner] == domain
        h = np.maximum(x[take] @ w["policy_in"][int(domain)] + w["policy_bias"][int(domain)], 0)
        scores[take] = h @ w["policy_out"][int(domain)] + w["policy_offset"][int(domain)]
    logits = np.where(valid, scores[c_index] + prior, prior)
    if not (with_value or all_values):
        return logits
    values = ctx @ w["value"].T + w["value_bias"]
    value = np.where(combat, values[:, 1], values[:, 0])
    return (logits, value, values[:, 0]) if all_values else (logits, value)
