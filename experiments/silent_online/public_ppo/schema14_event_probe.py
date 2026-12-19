"""Offline only. Reuse actual item IDs in dense CPU or native actor inputs."""
import json

import numpy as np


def aliases(vocab):
    mapping = np.arange(len(vocab))
    for term, index in vocab.items():
        if not term.startswith('["str", "event.'):
            continue
        _, field, item = json.loads(term)
        if field.startswith("event.item.") or field == "event.gain.relic":
            family = field.split(".")[-1].upper()
            mapping[index] = vocab[json.dumps(["str", "id", family + "." + item])]
    return mapping


def share(batch, mapping, offer, gain):
    """Replace identity terms only on offers. Inventory already has the trained ID."""
    if not 0 <= gain <= 1:
        raise ValueError("Invalid transfer gain")
    if gain == 0:
        return batch
    ids, weights = batch["public_ids"], batch["public_weights"]
    native = isinstance(ids, np.ndarray)
    if not native:
        import torch
        mapping = torch.as_tensor(mapping, device=ids.device)
    mapped = mapping[ids]
    mask = (ids == offer).any(-1, keepdims=True) if native else (ids == offer).any(-1, keepdim=True)
    mask = mask & (mapped != ids)
    new_ids = ids.copy() if native else ids.clone()
    new_weights = weights.copy() if native else weights.clone()
    new_ids[mask] = mapped[mask]
    new_weights[mask] *= gain
    return dict(batch, public_ids=new_ids, public_weights=new_weights)


def explore(probabilities, threshold=0.99, mass=0.10):
    """Offline proposal for a first multi-option menu. Input contains legal buttons only."""
    p = np.asarray(probabilities, dtype=float)
    if (p.ndim != 1 or (p < 0).any() or not np.isclose(p.sum(), 1)
            or not 0 < threshold <= 1 or not 0 <= mass <= 1):
        raise ValueError("Invalid exploration proposal")
    if len(p) < 2 or p.max() < threshold:
        return p.copy()
    alternate = np.ones_like(p)
    alternate[p.argmax()] = 0
    return (1 - mass) * p + mass * alternate / alternate.sum()
