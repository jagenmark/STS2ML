"""Validated slice-local public gather plans and isolated training sidecars."""

import math
from collections import Counter
from dataclasses import dataclass, fields, replace
from functools import lru_cache

import torch
from torch import Tensor

from .manifest import LAYOUTS
from .staging import stage


@lru_cache(maxsize=4)
def scale_table(device="cpu"):
    return torch.tensor(
        [tuple(row.scales) + (0,) * (40 - len(row.scales)) for row in LAYOUTS],
        dtype=torch.float32,
        device=device,
    )


def _move(obj, device):
    def transfer(x):
        if isinstance(x, Tensor):
            return x.to(device, non_blocking=True)
        if isinstance(x, tuple):
            return tuple(map(transfer, x))
        if hasattr(x, "__dataclass_fields__"):
            return _move(x, device)
        return x

    return replace(obj, **{f.name: transfer(getattr(obj, f.name)) for f in fields(obj)})


@dataclass(frozen=True)
class SparseSlice:
    offsets: Tensor
    layout_id: Tensor
    flags: Tensor
    ordinals: Tensor
    values: Tensor
    rows: Tensor | None = None

    @classmethod
    def from_csr(cls, csr):
        csr.validate()
        if csr.width != 128:
            raise ValueError("Expected the frozen 128-slot layout")
        return cls(
            *(
                torch.frombuffer(a, dtype=t).clone() if a else torch.empty(0, dtype=t)
                for a, t in zip(
                    (csr.offsets, csr.layouts, csr.masks, csr.ordinals, csr.values),
                    (torch.int32, torch.uint16, torch.uint8, torch.uint8, torch.float32),
                    strict=True,
                )
            )
        )

    def scatter(self):
        x = self.values
        dense = x.new_zeros((len(self.flags), 128))
        rows = (
            self.rows.long()
            if self.rows is not None
            else torch.repeat_interleave(self.offsets.diff(), output_size=x.numel()).long()
        )
        j = self.ordinals.long()
        s = scale_table(x.device)[self.layout_id.long()[rows], j]
        triples = torch.stack(
            (torch.ones_like(x), (x / s).clamp(-4, 4), x.abs().log1p().copysign(x) * 0.125), dim=1
        )
        dense[:, :120].view(-1, 40, 3)[rows, j] = triples
        bits = torch.arange(5, device=x.device, dtype=torch.uint8)
        dense[:, 120:125] = (self.flags[:, None] >> bits) & 1
        return dense


@dataclass(frozen=True)
class Spans:
    offsets: Tensor
    slots: Tensor
    valid: Tensor
    total: int

    @classmethod
    def build(cls, lengths):
        sizes = torch.tensor(lengths)
        valid = torch.arange(max(lengths)) < sizes[:, None]
        return cls(
            torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32),
            valid.flatten().nonzero().flatten(),
            valid,
            sum(lengths),
        )

    @classmethod
    def from_lengths(cls, lengths):
        """One CPU NumPy pass. Keep the exact rectangular mask and sorted slots."""
        import numpy as np

        sizes = np.asarray(lengths)
        if (
            sizes.dtype != np.int64
            or sizes.ndim != 1
            or not len(sizes)
            or np.any(sizes < 0)
            or sizes.max() > np.iinfo(np.int32).max
            or sizes.sum() > np.iinfo(np.int32).max
        ):
            raise ValueError("Invalid span lengths")
        offsets = np.empty(len(sizes) + 1, np.int32)
        offsets[0] = 0
        np.cumsum(sizes, out=offsets[1:])
        valid = np.arange(sizes.max()) < sizes[:, None]
        return cls(
            torch.from_numpy(offsets),
            torch.from_numpy(np.flatnonzero(valid)),
            torch.from_numpy(valid),
            int(offsets[-1]),
        )

    def rectangle(self, x):
        out = x.new_zeros((self.valid.numel(), x.size(-1)))
        return out.index_copy_(0, self.slots, x).view(*self.valid.shape, -1)


@dataclass(frozen=True)
class Level:
    records: Tensor
    parents: Tensor
    weights: Tensor
    target_rows: Tensor
    target_link: Tensor
    children: Tensor | None = None


@dataclass(frozen=True)
class PublicBatch:
    sparse: SparseSlice
    tags: Tensor
    prior: Tensor
    prior_dst: Tensor
    prior_index: Tensor
    levels: tuple[Level, ...]
    board: Spans
    menu: Spans
    memory: Spans
    live: Tensor
    history: Tensor
    history_group: Tensor
    history_scale: Tensor
    board_order: Tensor
    actions: Tensor
    owner: Tensor
    refs: Tensor
    event_bias: Tensor
    mode: Tensor
    macro: Tensor
    action_routes: tuple[Tensor, Tensor]
    routes: tuple[Tensor, Tensor]
    tag_index: Tensor | None = None
    score_source: Tensor | None = None
    non_cls: Tensor | None = None

    @property
    def legal(self):
        return self.menu.valid


@dataclass(frozen=True)
class PackedBatch:
    public: PublicBatch
    choices: Tensor
    private: tuple[Tensor, Tensor] | None
    aux: Tensor | None
    targets: Tensor | None
    anchor: Tensor | None = None

    def to(self, device):
        return _move(self, device)


def _long(values):
    return torch.tensor(values, dtype=torch.long)


def _routes(domain):
    return (~domain).nonzero().flatten(), domain.nonzero().flatten()


def collate(
    decisions,
    *,
    choices=None,
    private=None,
    aux=None,
    targets=None,
    validate=True,
    _forest=None,
    _roots=None,
):
    """Pack in binding order. Targets are [behavior_logp, advantage, return, continuation]."""
    decisions = tuple(decisions)
    n = len(decisions)
    if not n:
        raise ValueError("Empty slice")
    rows, live, actions, owner, refs, bias = [], [], [], [], [], []
    history, groups, ratios, lengths, order = [], [], [], [], []
    # Each level is a list of (record, parent within next level, weight, target).
    levels = [[] for _ in range(6)]
    enemy_map = {}
    root_map = {}

    def visit(row, level, parent=-1, weight=1.0):
        index = len(rows)
        rows.append(row)
        local = len(levels[level])
        levels[level].append((index, parent, weight, row.target))
        if level in (2, 5):
            root_map[index] = (level, local)
        counts = Counter((c.role, c.relation) for c in row.children if not c.extra)
        for c in row.children:
            visit(c, level - 1, local, 1.0 if c.extra else counts[c.role, c.relation] ** -0.5)
        return index

    score_source = []
    base = 0
    histories = 0
    for i, d in enumerate(decisions):
        if _forest is not None:
            roots = _roots[i]
            # Attention has no positional terms. Identical action records with
            # identical ordered referents in this owner must have identical
            # pre-bias scores. Preserve all occurrences in both attentions.
            seen = {}
            for action, (a, b) in zip(roots[len(d.board) :], d.refs, strict=True):
                key = (action, roots[a] if a >= 0 else -1, roots[b] if b >= 0 else -1)
                score_source.append(seen.setdefault(key, len(actions)))
                actions.append(action)
        else:
            if validate:
                d.validate()
            start = len(rows)
            roots = [visit(r, 2 if r.role == "enemy" else 5) for r in d.board]
            actions.extend(visit(r, 5) for r in d.menu)
            for j in range(start, len(rows)):
                if rows[j].target is not None:
                    enemy_map[j] = root_map[roots[rows[j].target]][1]
        normal = {}
        order.append(("cls", i))
        for j, r in enumerate(d.board):
            if r.role not in ("history", "past_enemy"):
                normal[j] = len(order)
                order.append(("live", len(live)))
                live.append(roots[j])
        history_spans = (
            _forest.history[id(d.board)]
            if _forest is not None
            else (
                [(j, abs(r.fields["age"])) for j, r in enumerate(d.board) if r.role == role]
                for role in ("history", "past_enemy")
            )
        )
        for ids in history_spans:
            if ids:
                order.append(("history", histories))
                for j, age in ids:
                    if not age:
                        raise ValueError("Invalid history age")
                    history.append(roots[j])
                    groups.append(histories)
                    ratios.append(1 / math.sqrt(age * len(ids)))
                histories += 1
        lengths.append(len(order) - base)
        base = len(order)
        owner.extend([i] * len(d.menu))
        refs.extend(tuple(normal[j] if j >= 0 else -1 for j in pair) for pair in d.refs)
        bias.extend(d.event_bias)

    if _forest is not None:
        sparse, tags, prior, dst, gather, plans, tag_index, live, history, actions = _forest.plan(
            live, history, actions
        )
    else:
        plans = []
        for level in levels:
            targets_here = [
                (k, enemy_map[j]) for k, (j, _, _, t) in enumerate(level) if t is not None
            ]
            plans.append(
                Level(
                    _long([r[0] for r in level]),
                    _long([r[1] for r in level]),
                    torch.tensor([r[2] for r in level], dtype=torch.float32),
                    _long([k for k, _ in targets_here]),
                    _long([t for _, t in targets_here]),
                )
            )

        def root_ids(indices):
            return _long(
                [
                    j + (len(levels[2]) if level_id == 5 else 0)
                    for level_id, j in map(root_map.__getitem__, indices)
                ]
            )

        unique = {}
        dst, gather = [], []
        for i, row in enumerate(rows):
            if row.prior is not None:
                dst.append(i)
                gather.append(unique.setdefault(row.prior, len(unique)))
        width = max(len(row.tags) for row in rows)
        tags = _long([r.tags + (0,) * (width - len(r.tags)) for r in rows])
        sparse = SparseSlice.from_csr(stage(r.live for r in rows))
        prior = torch.tensor([p.row for p in unique], dtype=torch.float32).reshape(-1, 128)
        dst, gather, tag_index = _long(dst), _long(gather), None
        live, history, actions = map(root_ids, (live, history, actions))
    shifts = dict(cls=0, live=n, history=n + len(live))
    menu_lengths = [len(d.menu) for d in decisions]
    macro = torch.tensor([d.macro for d in decisions])
    owner = _long(owner)
    event_bias = torch.tensor(bias, dtype=torch.float32)
    if not torch.isfinite(event_bias).all():
        raise ValueError("Event bias outside FP32")
    public = PublicBatch(
        sparse,
        tags,
        prior,
        dst,
        gather,
        tuple(plans),
        Spans.build(lengths),
        Spans.build(menu_lengths),
        Spans.build([x - 1 for x in lengths]),
        live,
        history,
        _long(groups),
        torch.tensor(ratios, dtype=torch.float32),
        _long([shifts[k] + j for k, j in order]),
        actions,
        owner,
        _long(refs),
        event_bias,
        _long([d.mode for d in decisions]),
        macro,
        _routes(macro[owner]),
        _routes(macro),
        tag_index,
        _long(score_source) if _forest is not None else None,
    )
    choices = torch.zeros(n, dtype=torch.long) if choices is None else torch.as_tensor(choices)
    if (
        choices.dtype != torch.long
        or choices.shape != (n,)
        or (choices < 0).any()
        or (choices >= _long(menu_lengths)).any()
    ):
        raise ValueError("Invalid local choices")
    if private is not None:
        ids, slots = private
        if (
            ids.ndim != 2
            or len(ids) != n
            or slots.shape != ids.shape
            or any(
                t.dtype != torch.long or (t < 0).any() or (t >= limit).any()
                for t, limit in ((ids, 168), (slots, 1152))
            )
        ):
            raise ValueError("Invalid private inputs")
    for labels, size in ((targets, 4), (aux, 12)):
        if labels is not None and (
            labels.shape != (n, size)
            or labels.requires_grad
            or labels.dtype != torch.float32
            or not torch.isfinite(labels).all()
        ):
            raise ValueError("Invalid training labels")
    return PackedBatch(public, choices, private, aux, targets)
