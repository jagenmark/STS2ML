"""Frozen CPU policy for offline replay and evaluation.

Supply a pinned S16 library for native learned adapters. ABI 1 remains usable
for step zero and combat, with a packed reference path for learned macros.
"""

from copy import deepcopy
from dataclasses import dataclass
import hashlib

import numpy as np
import torch

from . import model, native as abi
from .offline import evaluate

if "." in __package__:
    from ..schema15 import export, native_actor
else:
    from schema15 import export, native_actor


def _check(actor):
    if not isinstance(actor, model.Actor):
        raise TypeError("Expected an S16 actor")
    state = actor.state_dict()
    if any(
        t.device.type != "cpu" or t.dtype != torch.float32 or not torch.isfinite(t).all()
        for t in state.values()
    ):
        raise ValueError("Expected a complete finite FP32 CPU actor")
    return not any(torch.count_nonzero(state[name]) for name in model.NEW)


def _base_bytes(actor):
    shape = len(actor.blocks), actor.cls.size(1), actor.blocks[0].fc1.out_features
    with torch.device("meta"):
        base = model.reference.Actor(shape, bf16=actor.query.bf16)
    state = {k: v for k, v in actor.state_dict().items() if k not in model.NEW}
    base.load_state_dict(state, strict=True, assign=True)
    return export.export_actor(base, bf16=actor.query.bf16)


def export_zero(actor):
    """Emit the original actor ABI only when the two projections are exactly zero."""
    if not _check(actor):
        raise ValueError("ABI 1 cannot encode S16 macro weights")
    return _base_bytes(actor)


@torch.no_grad()
def export_actor(actor):
    """Canonical ABI 2 envelope. Only public actor weights cross this boundary."""
    _check(actor)
    base = _base_bytes(actor)
    width = actor.cls.size(1)
    ctx, actions = actor.s16.context, actor.s16.action
    if ctx.shape != (width, 2 * len(abi.CONTEXT_INDEX)) or actions.shape != (
        2 * len(abi.ACTION_INDEX), width + 1
    ):
        raise ValueError("Invalid S16 adapter dimensions")
    data = b"".join((abi.header(len(base)), base, export._bytes(ctx.t()), export._bytes(actions)))
    return data + hashlib.sha256(data).digest()


@dataclass(frozen=True)
class Pick:
    index: int
    command: object
    receipt: object | None
    logits: tuple


class Frozen:
    """Independent actor snapshot. No score cache or mutable learner references."""

    def __init__(self, actor, *, native=False, library=None):
        self._zero = _check(actor)
        self._actor = deepcopy(actor).requires_grad_(False).eval()
        self._extended = library is not None
        if self._extended:
            if not native:
                raise ValueError("An S16 library requires native inference")
            self._native = abi.NativeActor(export_actor(self._actor), library)
        else:
            self._native = native_actor.NativeActor(_base_bytes(self._actor)) if native else None

    @torch.no_grad()
    def predict(self, decisions):
        decisions = tuple(d.validate() for d in decisions)
        if not decisions:
            raise ValueError("Empty policy slice")
        width = max(len(d.base.menu) for d in decisions)
        shape = len(decisions), width
        logits = np.full(shape, -np.inf, np.float32)
        probabilities = np.zeros(shape, np.float32)
        legal = np.zeros(shape, bool)
        groups = [[], []]
        for i, d in enumerate(decisions):
            enabled = self._native is not None and (self._extended or self._zero or not d.macro)
            groups[int(enabled)].append(i)
        for native, indices in enumerate(groups):
            if not indices:
                continue
            subset = [decisions[i] for i in indices]
            if native:
                result = self._native.predict(subset if self._extended else [d.base for d in subset])
                scores, probs, mask = result.logits, result.probabilities, result.legal
            else:
                public = model.collate(subset).public
                policy = model.packed_policy(self._actor, public)
                scores, probs, mask = (
                    policy.logits.numpy(),
                    policy.probabilities.numpy(),
                    public.legal.numpy(),
                )
            sizes = np.asarray([len(d.base.menu) for d in subset])
            count = int(sizes.max())
            expected = (len(subset), count)
            if (
                scores.shape != expected
                or probs.shape != expected
                or mask.dtype != np.bool_
                or not np.array_equal(mask, np.arange(count)[None, :] < sizes[:, None])
            ):
                raise ValueError("Actor changed the legal menu")
            if not np.all(np.isfinite(scores[mask])) or not np.all(np.isfinite(probs[mask])):
                raise ValueError("Nonfinite actor output")
            if np.any(probs[mask] < 0) or not np.allclose(
                np.where(mask, probs, 0).sum(axis=1), 1, atol=1e-6, rtol=1e-5
            ):
                raise ValueError("Actor probabilities are not normalized over legal actions")
            logits[indices, :count] = scores
            probabilities[indices, :count] = probs
            legal[indices, :count] = mask
        return native_actor.Result(logits, probabilities, legal)

    def choose(self, frames, decisions, *, grouped=False):
        """Return the original command objects and legal post-bias scores in order."""
        decisions = tuple(decisions)
        result = self.predict(decisions)
        picks = []
        for i, (frame, decision) in enumerate(zip(frames, decisions, strict=True)):
            scores = tuple(map(float, result.logits[i, result.legal[i]]))
            index, receipt = evaluate(frame, decision, scores, grouped=grouped)
            picks.append(Pick(index, decision.base.bindings[index], receipt, scores))
        return tuple(picks)
