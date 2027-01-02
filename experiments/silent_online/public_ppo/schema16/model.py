"""An isolated zero-initialized S16 adapter, shared by both CPU policy paths."""

from dataclasses import dataclass, fields, replace
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .observation import ACTION_INDEX, CONTEXT_INDEX

if "." in __package__:
    from ..schema15 import model as reference, packed_batch as staging, packed_model as packed
else:
    from schema15 import model as reference, packed_batch as staging, packed_model as packed

NEW = ("s16.context", "s16.action")
MODEL_NEW = tuple("actor." + name for name in NEW)


def _encode(rows, index):
    """Only materialize macro rows. Absent and known zero are distinct."""
    width = len(index)
    array = np.zeros((len(rows), width * 2), dtype=np.float32)
    for i, row in enumerate(rows):
        if row:
            offsets = np.fromiter(map(index.__getitem__, row), np.intp, len(row))
            array[i, offsets] = np.arcsinh(np.fromiter(row.values(), np.float32, len(row))) / 4
            array[i, offsets + width] = 1
    return torch.from_numpy(array)


@dataclass(frozen=True)
class Side:
    context: torch.Tensor
    actions: torch.Tensor
    owner: torch.Tensor

    @classmethod
    def from_decisions(cls, decisions):
        macro = [d for d in decisions if d.base.macro]
        lengths = [len(d.actions) for d in macro]
        return cls(
            _encode([d.context for d in macro], CONTEXT_INDEX),
            _encode([a for d in macro for a in d.actions], ACTION_INDEX),
            torch.from_numpy(np.repeat(np.arange(len(macro), dtype=np.int64), lengths)),
        )


@dataclass(frozen=True)
class PublicBatch(staging.PublicBatch):
    # S15's coalesced transfer reconstructs dataclasses with positional fields.
    # The inherited fields end in defaults. Refuse missing data at policy entry.
    side: Side | None = None


def _attach(batch, decisions):
    """Called only with the same ordered decisions used to build the S15 slice."""
    decisions = tuple(d.validate() for d in decisions)
    b = batch.public
    if isinstance(b, PublicBatch) or len(decisions) != len(b.macro):
        raise ValueError("Mismatched or already extended public batch")
    if (
        b.macro.tolist() != [d.base.macro for d in decisions]
        or b.menu.offsets.diff().tolist() != [len(d.base.menu) for d in decisions]
        or b.mode.tolist() != [d.base.mode for d in decisions]
    ):
        raise ValueError("S16 domain, mode or action lengths disagree")
    side = Side.from_decisions(decisions)
    columns = {f.name: getattr(b, f.name) for f in fields(staging.PublicBatch)}
    public = PublicBatch(**columns, side=side)
    return replace(batch, public=public)


def collate(decisions, **kwargs):
    decisions = tuple(decisions)
    return _attach(staging.collate([d.base for d in decisions], **kwargs), decisions)


class Forest:
    """Pair a prepared S15 forest with its exact S16 owners before slicing.

    An arbitrary prepacked slice cannot prove identity among same-size menus.
    Bind the original decisions at the root and apply a single permutation.
    """

    def __init__(self, base_forest, decisions):
        self.decisions = tuple(decisions)
        if len(base_forest.decisions) != len(self.decisions) or any(
            d.base is not base
            for d, base in zip(self.decisions, base_forest.decisions, strict=True)
        ):
            raise ValueError("Forest and S16 owners disagree")
        self._forest = base_forest

    def slice(self, indices, **sidecars):
        indices = tuple(indices)
        if any(
            isinstance(i, (bool, np.bool_))
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < len(self.decisions)
            for i in indices
        ):
            raise ValueError("Invalid forest owner")
        owners = tuple(self.decisions[i] for i in indices)
        return _attach(self._forest.slice(indices, **sidecars), owners)


class Adapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        # torch.zeros consumes no random draws and leaves all base initializers intact.
        self.context = nn.Parameter(torch.zeros(width, 2 * len(CONTEXT_INDEX)))
        self.action = nn.Parameter(torch.zeros(2 * len(ACTION_INDEX), width + 1))

    def inject(self, token, side, count, owners):
        rows = F.linear(side.context, self.context) / math.sqrt(len(CONTEXT_INDEX))
        return token.expand(count, -1).index_add(0, owners, rows)

    def correction(self, context, side):
        # One vector of feature weights per decision. Its intercept still
        # multiplies an action feature, so it can distinguish legal siblings.
        query = F.pad(context / math.sqrt(context.size(1)), (0, 1), value=1)
        coeff = F.linear(query, self.action).index_select(0, side.owner)
        return (side.actions * coeff).sum(1) / math.sqrt(len(ACTION_INDEX))


class _ActorView:
    """Supply a per-owner CLS token to the unchanged S15 attention and scorers."""

    def __init__(self, actor, cls):
        self.actor, self.cls = actor, cls

    def __getattr__(self, name):
        return getattr(self.actor, name)


class Actor(reference.Actor):
    def __init__(self, shape=reference.SHAPES[0], *, bf16=False):
        super().__init__(shape, bf16=bf16)
        self.s16 = Adapter(shape[1])

    def _forward(self, decision):
        decision.validate()
        if not decision.base.macro:
            return super()._forward(decision.base)
        side = Side.from_decisions([decision])
        token = self.s16.inject(self.cls, side, 1, torch.tensor([0]))
        result = reference.Actor._forward(_ActorView(self, token), decision.base)
        delta = self.s16.correction(result.context[None], side)
        return replace(result, logits=result.logits + delta)


def _initialize(model, shape, bf16):
    nn.Module.__init__(model)
    model.actor = Actor(shape, bf16=bf16)
    model.critic = reference.Critic()
    model.aux_heads = reference.AuxHeads(shape[1])


class Model(reference.Model):
    def __init__(self, shape=reference.SHAPES[0], *, bf16=False):
        _initialize(self, shape, bf16)


class PackedModel(packed.PackedSchema15Model):
    def __init__(self, shape=reference.SHAPES[0], *, bf16=False):
        _initialize(self, shape, bf16)

    def policy(self, b, dense=None):
        return packed_policy(self.actor, b, dense)


def packed_policy(actor, b, dense=None):
    if not isinstance(b, PublicBatch) or not isinstance(b.side, Side):
        raise TypeError("S16 requires aligned public sidecars")
    ids, actions = b.routes[1], b.action_routes[1]
    with torch.autocast(b.tags.device.type, enabled=False):
        dense = b.sparse.scatter() if dense is None else dense
        if not len(ids):
            return packed._policy(actor, b, dense)
        adapter = actor.s16
        token = adapter.inject(actor.cls, b.side, len(b.macro), ids)
        policy = packed._policy(_ActorView(actor, token), b, dense)
        delta = adapter.correction(policy.context.index_select(0, ids), b.side)
        # Apply after score_source and event_bias. Distinct actions may
        # share an S15 score but have different public consequences.
        slots = b.menu.slots.index_select(0, actions)
        logits = policy.logits.flatten().index_add(0, slots, delta)
        return replace(policy, logits=logits.view_as(policy.logits))


def lift(module, base):
    """Require the complete matching S15 state. Never use strict=False."""
    target = module.state_dict()
    extra = NEW if isinstance(module, Actor) else MODEL_NEW
    if set(target) - set(extra) != set(base):
        raise ValueError("Not a complete S15 source")
    for key, tensor in base.items():
        if tensor.shape != target[key].shape or tensor.dtype != target[key].dtype:
            raise ValueError(f"S15 shape or dtype mismatch for {key}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite S15 source {key}")
    state = {k: torch.zeros_like(t) if k in extra else base[k] for k, t in target.items()}
    module.load_state_dict(state, strict=True)
    return module
