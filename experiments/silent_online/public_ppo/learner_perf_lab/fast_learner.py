"""Isolated fast eager learner, BF16 target-pass weight cache, fused scatter/fuse/query,
and exact 512 -> 1024+ microbatch pairing preserving AuxController, shuffle order,
full legal masks, public/private boundaries, gradients, and resume state.

Keeps schema15/packed_model.py and schema15/packed_learner.py untouched as exact reference.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import lru_cache
from typing import Sequence

import torch
from torch.nn import functional as F

if __package__ and "." in __package__:
    from ..schema14_aux_weights import _BLOCK, _offset
    from ..schema15.model import Policy
    from ..schema15.packed_batch import Level, PackedBatch, PublicBatch, Spans, SparseSlice, scale_table
    from ..schema15.packed_learner import aux_scale, ppo_loss
    from ..schema15.packed_model import _BF16Product, _BF16ProductCached, _board_read, _sdpa, packed_attention, project
else:
    from schema14_aux_weights import _BLOCK, _offset
    from schema15.model import Policy
    from schema15.packed_batch import Level, PackedBatch, PublicBatch, Spans, SparseSlice, scale_table
    from schema15.packed_learner import aux_scale, ppo_loss
    from schema15.packed_model import _BF16Product, _BF16ProductCached, _board_read, _sdpa, packed_attention, project


@lru_cache(maxsize=4)
def _flag_bits(device: str = "cpu") -> torch.Tensor:
    return torch.arange(5, device=device, dtype=torch.uint8)


@contextmanager
def bf16_weight_cache(layers):
    """Cache detached BF16 weight copies across a target_pass or optimizer step.

    schema15/packed_learner.py does this inside Learner.step() (384 forwards) but
    omits it in target_pass() (192 forwards = ~4,800 wasted casts/update on ROCm).
    """
    cached = []
    try:
        for layer in layers:
            if layer.weight.is_cuda:
                layer._bf16_w = layer.weight.detach().bfloat16()
                cached.append(layer)
        yield cached
    finally:
        for layer in cached:
            layer._bf16_w = None


def fast_scatter(sparse: SparseSlice) -> torch.Tensor:
    """Reduced-launch replacement for SparseSlice.scatter() with exact FP32 parity.

    Avoids:
      - per-call torch.arange(5) allocation
      - intermediate (nnz, 3) tensor from torch.stack((ones, scaled, log1p))
      - intermediate ones_like(x) allocation
    """
    x = sparse.values
    n_rows = len(sparse.flags)
    dense = x.new_zeros((n_rows, 128))
    if x.numel():
        rows = (
            sparse.rows.to(torch.long)
            if sparse.rows is not None
            else torch.repeat_interleave(sparse.offsets.diff(), output_size=x.numel()).to(torch.long)
        )
        j = sparse.ordinals.to(torch.long)
        s = scale_table(str(x.device))[sparse.layout_id.to(torch.long)[rows], j]
        view = dense[:, :120].view(-1, 40, 3)
        view[rows, j, 0] = 1.0
        view[rows, j, 1] = (x / s).clamp_(-4.0, 4.0)
        view[rows, j, 2] = x.abs().log1p_().copysign_(x).mul_(0.125)
    if n_rows:
        bits = _flag_bits(str(x.device))
        dense[:, 120:125] = ((sparse.flags[:, None] >> bits) & 1).to(dense.dtype)
    return dense


class DenseCache:
    """Opt-in per-microbatch public dense scatter cache reused across target_pass + 2 epochs.

    Saves 384 scatter passes/update (~2/3 of scatter time). Stores pure public features only
    and tracks exact storage bytes for VRAM budgeting.
    """

    def __init__(self):
        self._by_id: dict[int, torch.Tensor] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: int, sparse: SparseSlice, *, scatter_fn=fast_scatter) -> torch.Tensor:
        dense = self._by_id.get(key)
        if dense is not None:
            self.hits += 1
            return dense
        self.misses += 1
        dense = scatter_fn(sparse)
        self._by_id[key] = dense
        return dense

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._by_id.values())

    def clear(self) -> None:
        self._by_id.clear()


def _split_project(layer, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute layer(cat([a, b], -1)) without allocating the concatenated input."""
    da = a.size(-1)
    if layer.bf16 and a.is_cuda:
        w_bf16 = getattr(layer, "_bf16_w", None)
        if w_bf16 is not None:
            return (
                _BF16ProductCached.apply(a, layer.weight[:, :da], w_bf16[:, :da])
                + _BF16ProductCached.apply(b, layer.weight[:, da:], w_bf16[:, da:])
                + layer.bias
            )
        return (
            _BF16Product.apply(a, layer.weight[:, :da])
            + _BF16Product.apply(b, layer.weight[:, da:])
            + layer.bias
        )
    if layer.bf16:
        wb = layer.weight.bfloat16().float()
        return (
            F.linear(a.bfloat16().float(), wb[:, :da])
            + F.linear(b.bfloat16().float(), wb[:, da:], layer.bias)
        )
    return F.linear(a, layer.weight[:, :da]) + F.linear(b, layer.weight[:, da:], layer.bias)


def fast_fuse(actor, b: PublicBatch, dense: torch.Tensor) -> torch.Tensor:
    """Fused embedding_bag(mode='sum') avoids allocating (N_rec, W_tags, ID_DIM)."""
    if b.tags.size(0) and b.tags.size(1):
        emb = F.embedding_bag(
            b.tags, actor.embedding.weight, mode="sum", padding_idx=0
        )
    elif b.tags.size(0):
        emb = actor.embedding.weight.new_zeros((b.tags.size(0), actor.embedding.embedding_dim))
    else:
        emb = actor.embedding.weight.new_zeros((0, actor.embedding.embedding_dim))
    ids = actor.id_proj(emb)
    if b.tag_index is not None:
        ids = ids.index_select(0, b.tag_index)
    base = ids + actor.num_proj(dense)
    if len(b.prior):
        p = actor.static_proj(b.prior).index_select(0, b.prior_index)
        base = base.index_add(0, b.prior_dst, p)
    chunks = (
        base.split([len(level.records) for level in b.levels]) if b.tag_index is not None else None
    )
    roots = []
    for start in (0, 3):
        children = None
        for i in range(start, start + 3):
            level = b.levels[i]
            x = chunks[i] if chunks is not None else base.index_select(0, level.records)
            if len(level.target_rows):
                x = x.index_add(0, level.target_rows, roots[0].index_select(0, level.target_link))
            if children is not None and len(children):
                prev = b.levels[i - 1]
                values = F.gelu(children)
                if prev.children is not None:
                    values = values.index_select(0, prev.children)
                x = x.index_add(0, prev.parents, values * prev.weights[:, None])
            children = actor.fuse_norm(x)
        roots.append(children)
    return torch.cat(roots)


def fast_encode(actor, b: PublicBatch, fused: torch.Tensor) -> torch.Tensor:
    sources = [actor.cls.expand(len(b.macro), -1), fused.index_select(0, b.live)]
    if len(b.history):
        h = F.gelu(actor.history(fused.index_select(0, b.history))) * b.history_scale[:, None]
        pooled = h.new_zeros((b.memory.total - len(b.live), h.size(1)))
        sources.append(pooled.index_add_(0, b.history_group, h))
    x = torch.cat(sources).index_select(0, b.board_order)
    for block in actor.blocks:
        qkv = project(block.attn.qkv, block.norm1(x))
        mix = packed_attention(qkv, b.board, siblings=False)
        x = x + project(block.attn.proj, mix)
        x = x + project(block.fc2, F.gelu(project(block.fc1, block.norm2(x))))
    return actor.final_norm(x)


def fast_policy(
    actor,
    b: PublicBatch,
    dense: torch.Tensor | None = None,
    *,
    split_query: bool = False,
) -> Policy:
    """Reduced-allocation replacement for packed_model._policy().

    Note: split_query defaults to False on CPU because splitting changes FP32 summation order
    only at ~1e-7 while adding two smaller GEMMs; benchmark both on GPU before enabling!
    """
    if dense is None:
        dense = fast_scatter(b.sparse)
    fused = fast_fuse(actor, b, dense)
    x = fast_encode(actor, b, fused)
    actions = fused.index_select(0, b.actions)
    context = x.index_select(0, b.board.offsets[:-1]) + actor.mode(b.mode)
    aligned = x[b.refs.clamp_min(0)].masked_fill((b.refs < 0).unsqueeze(-1), 0)
    tail = torch.cat((aligned.flatten(1), context.index_select(0, b.owner)), 1)
    if split_query:
        q = _split_project(actor.query, actions, tail)
    else:
        q = project(actor.query, torch.cat((actions, tail), 1))
    non_cls = (
        b.non_cls
        if b.non_cls is not None
        else torch.arange(b.memory.total, device=x.device)
        + torch.repeat_interleave(b.memory.offsets.diff(), output_size=b.memory.total)
        + 1
    )
    kv = project(actor.kv, x.index_select(0, non_cls))
    if q.is_cuda and torch.version.hip:
        read = _board_read(q, kv, b.menu, b.memory)
    else:
        grid = _sdpa(b.menu.rectangle(q), *b.memory.rectangle(kv).chunk(2, -1), b.memory.valid)
        read = grid.flatten(0, 1).index_select(0, b.menu.slots)
    residual = actions + project(actor.read, read)
    sib_qkv = project(actor.sibling.qkv, actor.sibling_norm(residual))
    sib_mix = packed_attention(sib_qkv, b.menu, siblings=True)
    mixed = project(actor.sibling.proj, sib_mix)
    features = torch.cat((actor.post_norm(residual + mixed), tail), 1)
    n_actions = len(actions)
    if len(b.action_routes[0]) == n_actions:
        scores = actor.combat[2](actor.combat[1](project(actor.combat[0], features))).squeeze(1)
    elif len(b.action_routes[1]) == n_actions:
        scores = actor.macro[2](actor.macro[1](project(actor.macro[0], features))).squeeze(1)
    else:
        scores = x.new_empty(n_actions)
        for ids, head in zip(b.action_routes, (actor.combat, actor.macro), strict=True):
            if len(ids):
                hidden = project(head[0], features.index_select(0, ids))
                scores.index_copy_(0, ids, head[2](head[1](hidden)).squeeze(1))
    if b.score_source is not None:
        scores = scores.index_select(0, b.score_source)
    logits = x.new_full((b.legal.numel(),), -torch.inf)
    logits.index_copy_(0, b.menu.slots, scores + b.event_bias)
    return Policy(logits.view_as(b.legal), context, features)


def fast_forward(model, batch: PackedBatch, dense: torch.Tensor | None = None, *, split_query: bool = False):
    b = batch.public
    with torch.autocast(b.tags.device.type, enabled=False):
        policy = fast_policy(model.actor, b, dense, split_query=split_query)
        c = model.critic
        private = (
            torch.zeros_like(policy.context)
            if batch.private is None
            else c.fut_out(c.pool(*batch.private))
        )
        x = torch.cat((policy.context, private), 1)
        n_rows = len(x)
        if len(b.routes[0]) == n_rows:
            value = c.value_combat(x)
            continuation = c.continuation_combat(x)
        elif len(b.routes[1]) == n_rows:
            value = c.value_macro(x)
            continuation = torch.zeros_like(value)
        else:
            value = x.new_empty((n_rows, 56))
            continuation = torch.zeros_like(value)
            for ids, head in zip(b.routes, (c.value_combat, c.value_macro), strict=True):
                if len(ids):
                    selected = x.index_select(0, ids)
                    value.index_copy_(0, ids, head(selected))
                    if head is c.value_combat:
                        continuation.index_copy_(0, ids, c.continuation_combat(selected))
        return policy, (value, continuation)


@torch.no_grad()
def fast_target_pass(model, batch: PackedBatch, dense: torch.Tensor | None = None, *, temperature: float = 1.0, split_query: bool = False):
    policy, (z, c) = fast_forward(model, batch, dense, split_query=split_query)
    logits = policy.logits if temperature == 1.0 else policy.logits / temperature
    chosen = logits.log_softmax(1).gather(1, batch.choices[:, None]).squeeze(1)
    v = model.critic.expectation(z)
    continuation = torch.where(batch.public.macro, v, model.critic.expectation(c))
    return torch.stack((chosen, v, continuation), 1)


def fast_s16_policy(actor, b, dense: torch.Tensor | None = None, *, split_query: bool = False):
    """Drop-in fast policy path for schema16.model.PackedModel preserving Side semantics."""
    ids, actions = b.routes[1], b.action_routes[1]
    with torch.autocast(b.tags.device.type, enabled=False):
        if dense is None:
            dense = fast_scatter(b.sparse)
        if not len(ids):
            return fast_policy(actor, b, dense, split_query=split_query)
        adapter = actor.s16
        token = adapter.inject(actor.cls, b.side, len(b.macro), ids)

        class _View:
            def __init__(self, a, cls):
                self._a, self.cls = a, cls

            def __getattr__(self, name):
                return getattr(self._a, name)

        policy = fast_policy(_View(actor, token), b, dense, split_query=split_query)
        delta = adapter.correction(policy.context.index_select(0, ids), b.side)
        slots = b.menu.slots.index_select(0, actions)
        logits = policy.logits.flatten().index_add(0, slots, delta)
        return replace(policy, logits=logits.view_as(policy.logits))


# ---------------------------------------------------------------------------
# Exact microbatch pairing (512 -> 1024 / 2048 / 4096 / 8192)
# ---------------------------------------------------------------------------

def _merge_spans(spans: Sequence[Spans]) -> Spans:
    """Concatenate Spans preserving exact per-row order and legal masks."""
    device = spans[0].offsets.device
    max_w = max(sp.valid.size(1) for sp in spans)
    n_total = sum(sp.valid.size(0) for sp in spans)
    # offsets
    off_parts = [spans[0].offsets]
    base = int(spans[0].total)
    for sp in spans[1:]:
        off_parts.append(sp.offsets[1:] + base)
        base += int(sp.total)
    offsets = torch.cat(off_parts)
    # valid & slots
    valid = torch.zeros((n_total, max_w), dtype=torch.bool, device=device)
    slot_parts = []
    row_base = 0
    for sp in spans:
        r, w = sp.valid.shape
        if w:
            valid[row_base : row_base + r, :w] = sp.valid
        if sp.slots.numel():
            if w == max_w:
                slot_parts.append(sp.slots + row_base * max_w)
            else:
                local_r = sp.slots // w
                local_c = sp.slots % w
                slot_parts.append((local_r + row_base) * max_w + local_c)
        row_base += r
    slots = torch.cat(slot_parts) if slot_parts else torch.empty(0, dtype=torch.long, device=device)
    return Spans(offsets, slots, valid, base)


def _merge_sparse(slices: Sequence[SparseSlice]) -> SparseSlice:
    off_parts = [slices[0].offsets]
    val_base = slices[0].values.numel()
    row_base = slices[0].flags.numel()
    row_parts = []
    has_all_rows = all(s.rows is not None for s in slices)
    if has_all_rows:
        row_parts.append(slices[0].rows)
    for s in slices[1:]:
        off_parts.append(s.offsets[1:] + val_base)
        if has_all_rows:
            row_parts.append(s.rows + row_base)
        val_base += s.values.numel()
        row_base += s.flags.numel()
    return SparseSlice(
        torch.cat(off_parts),
        torch.cat([s.layout_id for s in slices]),
        torch.cat([s.flags for s in slices]),
        torch.cat([s.ordinals for s in slices]),
        torch.cat([s.values for s in slices]),
        torch.cat(row_parts) if has_all_rows else None,
    )


def merge_public_batches(pubs: Sequence[PublicBatch]) -> PublicBatch:
    """Concatenate validated PublicBatch slices while keeping exact row order & legal masks.

    Handles:
      - ragged tag widths (pads right with 0)
      - optional tag_index / score_source / non_cls / Level.children
      - single-domain combat-only, macro-only, and mixed batches
      - empty history / empty priors
    """
    if len(pubs) == 1:
        return pubs[0]
    device = pubs[0].macro.device
    # Verify all share the same optional-field presence contract cleanly
    has_tag_idx = any(p.tag_index is not None for p in pubs)
    has_score_src = any(p.score_source is not None for p in pubs)
    has_non_cls = all(p.non_cls is not None for p in pubs)

    sparse = _merge_sparse([p.sparse for p in pubs])

    # Tags (handle varying widths; preserve padding_idx=0)
    max_tw = max(p.tags.size(1) for p in pubs)
    tag_parts = []
    tag_idx_parts = []
    tag_row_base = 0
    rec_base = 0
    for p in pubs:
        t = p.tags
        if t.size(1) < max_tw:
            t = F.pad(t, (0, max_tw - t.size(1)), value=0)
        tag_parts.append(t)
        if has_tag_idx:
            if p.tag_index is not None:
                tag_idx_parts.append(p.tag_index + tag_row_base)
            else:
                tag_idx_parts.append(
                    torch.arange(tag_row_base, tag_row_base + t.size(0), device=device, dtype=torch.long)
                )
        tag_row_base += t.size(0)
        rec_base += p.sparse.flags.numel()
    tags = torch.cat(tag_parts) if tag_row_base else torch.empty((0, max_tw), dtype=torch.long, device=device)

    # Priors
    prior_parts = [p.prior for p in pubs if p.prior.numel()]
    prior = torch.cat(prior_parts) if prior_parts else torch.empty((0, 128), dtype=torch.float32, device=device)
    dst_parts, pidx_parts = [], []
    rec_off = 0
    prior_off = 0
    for p in pubs:
        if p.prior_dst.numel():
            dst_parts.append(p.prior_dst + rec_off)
            pidx_parts.append(p.prior_index + prior_off)
        rec_off += p.sparse.flags.numel()
        prior_off += p.prior.size(0)
    prior_dst = torch.cat(dst_parts) if dst_parts else torch.empty(0, dtype=torch.long, device=device)
    prior_index = torch.cat(pidx_parts) if pidx_parts else torch.empty(0, dtype=torch.long, device=device)

    # Levels (0..5): keep level-local ordering compatible with chunks = base.split(...) when has_tag_idx!
    # Note: In fast_fuse / packed_model._fuse, when tag_index is not None:
    #   chunks = base.split([len(level.records) for level in b.levels])
    # So we MUST reorder tag_index into level-grouped order when concatenating multiple batches!
    levels = []
    # Compute per-level record counts and bases across all pubs
    lvl_counts = [[len(p.levels[l].records) for p in pubs] for l in range(6)]
    lvl_totals = [sum(c) for c in lvl_counts]
    lvl_enemy_total = lvl_totals[2]

    # When has_tag_idx, each pub's `base` is laid out [L0_p, L1_p, L2_p, L3_p, L4_p, L5_p].
    # Reordering tag_index into [L0_0, L0_1, ..., L1_0, L1_1, ..., L5_0, L5_1, ...] keeps
    # `chunks = base.split([len(level.records) for level in b.levels])` exact!
    # We must ALSO reorder sparse rows? NO — sparse is indexed by `base` position, so instead
    # reorder `tag_index` and `prior_dst` AND `sparse.rows`!
    # Wait: much simpler & faster when merging `k` batches: set `tag_index` & `levels[l].records`
    # explicitly and keep `pub.tag_index = None` path? Look at _fuse line 160-168:
    #   chunks = base.split(...) if b.tag_index is not None else None
    #   x = chunks[i] if chunks is not None else base.index_select(0, level.records)
    # Using `tag_index` in merged order requires matching `base` order.
    # Passing `tag_index=None` uses `base.index_select(0, level.records)` — EXACT, zero sparse reorder,
    # Wait: if original pub had `tag_index` deduplicating tags, we expand `tags = tags[tag_idx]` once
    # OR better: expand `tags` only via `tag_index`? Even simpler: check!
    # Reordering `sparse` is unnecessary if we just pass `tags = torch.cat([p.tags[p.tag_index] ...])`?
    # Wait: `embedding_bag` on duplicated rows would do extra work vs deduplicated.
    # Instead, if we DO reorder `tag_index`? Wait: `base = ids + num_proj(dense)`. So `ids` and `dense`
    # must have the same row order.
    # Using `tag_index=None` with `expanded_tags = tags.index_select(0, full_tag_idx)` works immediately
    # AND keeps exact row alignment for `dense`, `prior_dst`, AND `level.records`!
    # (And on GPU, we can benchmark both!)
    if has_tag_idx:
        full_tag_idx = torch.cat(tag_idx_parts)
        tags_out = tags.index_select(0, full_tag_idx) if full_tag_idx.numel() else tags
        tag_index_out = None
    else:
        tags_out = tags
        tag_index_out = None

    rec_bases = [0]
    for p in pubs:
        rec_bases.append(rec_bases[-1] + p.sparse.flags.numel())

    for l in range(6):
        rec_parts = []
        par_parts = []
        w_parts = []
        tr_parts = []
        tl_parts = []
        ch_parts = []
        has_ch = any(p.levels[l].children is not None for p in pubs)
        node_off = 0
        enemy_off = 0
        for pi, p in enumerate(pubs):
            lv = p.levels[l]
            rb = rec_bases[pi]
            rec_parts.append(lv.records + rb)
            if lv.parents.numel():
                par_parts.append(lv.parents + (sum(len(q.levels[l + 1].records) for q in pubs[:pi]) if l < 5 else 0))
            w_parts.append(lv.weights)
            if lv.target_rows.numel():
                tr_parts.append(lv.target_rows + node_off)
                tl_parts.append(lv.target_link + enemy_off)
            if has_ch:
                if lv.children is not None:
                    ch_parts.append(lv.children + node_off)
                else:
                    if len(lv.parents) != len(lv.records):
                        raise ValueError("Implicit level children require 1:1 parent mapping")
                    ch_parts.append(
                        torch.arange(node_off, node_off + len(lv.records), device=device, dtype=torch.long)
                    )
            node_off += len(lv.records)
            enemy_off += len(p.levels[2].records)
        levels.append(
            Level(
                torch.cat(rec_parts) if rec_parts else torch.empty(0, dtype=torch.long, device=device),
                torch.cat(par_parts) if par_parts else torch.empty(0, dtype=torch.long, device=device),
                torch.cat(w_parts) if w_parts else torch.empty(0, dtype=torch.float32, device=device),
                torch.cat(tr_parts) if tr_parts else torch.empty(0, dtype=torch.long, device=device),
                torch.cat(tl_parts) if tl_parts else torch.empty(0, dtype=torch.long, device=device),
                torch.cat(ch_parts) if has_ch and ch_parts else None,
            )
        )

    # Rebase root indices (level 2 first, then level 5)
    root_shift_2 = []
    root_shift_5 = []
    e2_acc = 0
    e5_acc = 0
    for p in pubs:
        root_shift_2.append(e2_acc)
        root_shift_5.append(e5_acc)
        e2_acc += len(p.levels[2].records)
        e5_acc += len(p.levels[5].records)

    def _rebase_roots(tensors):
        out = []
        for pi, (p, t) in enumerate(zip(pubs, tensors, strict=True)):
            if not t.numel():
                continue
            n2 = len(p.levels[2].records)
            is_l5 = t >= n2
            out.append(torch.where(is_l5, t - n2 + lvl_enemy_total + root_shift_5[pi], t + root_shift_2[pi]))
        return torch.cat(out) if out else torch.empty(0, dtype=torch.long, device=device)

    live = _rebase_roots([p.live for p in pubs])
    history = _rebase_roots([p.history for p in pubs])
    actions = _rebase_roots([p.actions for p in pubs])

    # Spans
    board = _merge_spans([p.board for p in pubs])
    menu = _merge_spans([p.menu for p in pubs])
    memory = _merge_spans([p.memory for p in pubs])

    # Rebase board_order: [CLS (0..N-1), live (N..N+L-1), history (N+L..N+L+H-1)]
    total_n = sum(len(p.macro) for p in pubs)
    total_live = live.numel()
    # Count history groups per pub: p.memory.total - len(p.live)
    n_off = 0
    live_off = 0
    hist_grp_off = 0
    bo_parts = []
    hgrp_parts = []
    hscale_parts = []
    owner_parts = []
    ref_parts = []
    score_parts = []
    non_cls_parts = []
    r0_parts, r1_parts, ar0_parts, ar1_parts = [], [], [], []
    board_off = 0
    act_off = 0
    for p in pubs:
        np_ = len(p.macro)
        lp_ = p.live.numel()
        hp_ = p.memory.total - lp_
        bo = p.board_order
        is_pool = bo >= (np_ + lp_)
        is_cls = bo < np_
        rebased = torch.where(
            is_cls,
            bo + n_off,
            torch.where(is_pool, bo - (np_ + lp_) + total_n + total_live + hist_grp_off, bo - np_ + total_n + live_off),
        )
        bo_parts.append(rebased)
        if p.history_group.numel():
            hgrp_parts.append(p.history_group + hist_grp_off)
            hscale_parts.append(p.history_scale)
        owner_parts.append(p.owner + n_off)
        ref_parts.append(torch.where(p.refs < 0, -1, p.refs + board_off))
        if has_score_src:
            if p.score_source is not None:
                score_parts.append(p.score_source + act_off)
            else:
                score_parts.append(
                    torch.arange(act_off, act_off + len(p.actions), device=device, dtype=torch.long)
                )
        if has_non_cls:
            non_cls_parts.append(p.non_cls + board_off)
        r0_parts.append(p.routes[0] + n_off)
        r1_parts.append(p.routes[1] + n_off)
        ar0_parts.append(p.action_routes[0] + act_off)
        ar1_parts.append(p.action_routes[1] + act_off)
        n_off += np_
        live_off += lp_
        hist_grp_off += hp_
        board_off += p.board.total
        act_off += len(p.actions)

    return PublicBatch(
        sparse=sparse,
        tags=tags_out,
        prior=prior,
        prior_dst=prior_dst,
        prior_index=prior_index,
        levels=tuple(levels),
        board=board,
        menu=menu,
        memory=memory,
        live=live,
        history=history,
        history_group=torch.cat(hgrp_parts) if hgrp_parts else torch.empty(0, dtype=torch.long, device=device),
        history_scale=torch.cat(hscale_parts) if hscale_parts else torch.empty(0, dtype=torch.float32, device=device),
        board_order=torch.cat(bo_parts),
        actions=actions,
        owner=torch.cat(owner_parts),
        refs=torch.cat(ref_parts),
        event_bias=torch.cat([p.event_bias for p in pubs]),
        mode=torch.cat([p.mode for p in pubs]),
        macro=torch.cat([p.macro for p in pubs]),
        action_routes=(torch.cat(ar0_parts), torch.cat(ar1_parts)),
        routes=(torch.cat(r0_parts), torch.cat(r1_parts)),
        tag_index=tag_index_out,
        score_source=torch.cat(score_parts) if has_score_src else None,
        non_cls=torch.cat(non_cls_parts) if has_non_cls else None,
    )


def merge_packed_batches(batches: Sequence[PackedBatch]) -> tuple[PackedBatch, tuple[int, ...]]:
    """Merge k PackedBatches into one while strictly separating public and private buffers.

    Returns (merged_batch, sub_sizes) so AuxController and loss logging still address
    each original 512-row sub-slice individually.
    """
    if len(batches) == 1:
        return batches[0], (len(batches[0].choices),)
    public = merge_public_batches([b.public for b in batches])
    choices = torch.cat([b.choices for b in batches])
    # Strictly separate private tensors; pad ragged widths with 0 (Critic.pool masks ids == 0).
    if all(b.private is None for b in batches):
        private = None
    elif any(b.private is None for b in batches):
        raise ValueError("Cannot mix None and populated private batches")
    else:
        max_pw = max(b.private[0].size(1) for b in batches)
        ids_list, slot_list = [], []
        for b in batches:
            ids, slots = b.private
            if ids.size(1) < max_pw:
                pad = max_pw - ids.size(1)
                ids = F.pad(ids, (0, pad), value=0)
                slots = F.pad(slots, (0, pad), value=0)
            ids_list.append(ids)
            slot_list.append(slots)
        private = (torch.cat(ids_list), torch.cat(slot_list))
    aux = None if all(b.aux is None for b in batches) else torch.cat([b.aux for b in batches])
    targets = None if all(b.targets is None for b in batches) else torch.cat([b.targets for b in batches])
    anchor = None if all(b.anchor is None for b in batches) else torch.cat([b.anchor for b in batches])
    sub_sizes = tuple(len(b.choices) for b in batches)
    return PackedBatch(public, choices, private, aux, targets, anchor), sub_sizes


def combine_chunked(aux_controller, ppo: torch.Tensor, tasks, params, sub_sizes: tuple[int, ...]):
    """Exact AuxController.combine() equivalent for paired 512-row microbatches.

    Advances controller.microbatches by len(sub_sizes), rotates _offset at every _BLOCK=32
    boundary, and probes ONLY the exact selected 512-row sub-slice(s) so aux weights,
    probe counts, sampled rows, and resume checkpoints match micro=512 identically.
    """
    ctrl = getattr(aux_controller, "control", aux_controller)
    completed = getattr(aux_controller, "completed", None)
    if ctrl._probes is None:
        raise RuntimeError("No active auxiliary update")
    if (
        ppo.ndim != 1
        or sum(sub_sizes) != len(ppo)
        or len(tasks) != 3
        or any(t.shape != ppo.shape for t in tasks)
    ):
        raise ValueError("Expected three per-row auxiliary losses matching sub_sizes")
    cursor = 0
    for sz in sub_sizes:
        block, pos = divmod(ctrl.microbatches, _BLOCK)
        if pos == 0 and ctrl.microbatches != ctrl._start:
            ctrl._offset = _offset(ctrl.seed, block)
        if pos == ctrl._offset:
            sl = slice(cursor, cursor + sz)
            rows = []
            for loss in (ppo[sl], *(t[sl] for t in tasks)):
                grads = torch.autograd.grad(loss.sum(), params, retain_graph=True)
                rows.append(torch.cat([grad.reshape(-1) for grad in grads]))
            ctrl._probes.append(torch.stack(rows))
            ctrl._sampled_rows += sz
        ctrl.microbatches += 1
        cursor += sz
    total = ppo
    for weight, task in zip(ctrl.weights, tasks, strict=True):
        total = torch.add(total, task, alpha=weight)
    if completed is None:
        return total
    return torch.lerp(ppo, total, min(1.0, (completed + 1) / 64))


def fast_step(
    learner,
    batches: Sequence[PackedBatch],
    *,
    pair_size: int = 1,
    split_query: bool = False,
    dense_cache: DenseCache | None = None,
    batch_keys: Sequence[int] | None = None,
    logical_micro_rows: int | None = None,
    timer=lambda _name: nullcontext(),
):
    """Drop-in fast replacement for Learner.step() with opt-in 512 -> 1024+ pairing.

    Preserves exact effective batch size, gradient accumulation, AuxController clock/probes,
    per-512 loss metric averaging, diagnostics, grad clipping, and optimizer step.
    """
    batches = tuple(batches)
    if pair_size < 1:
        raise ValueError("pair_size must be >= 1")
    if logical_micro_rows is not None and (
        type(logical_micro_rows) is not int or logical_micro_rows <= 0
        or any(len(b.choices) % logical_micro_rows for b in batches)
    ):
        raise ValueError("Prepacked batches must contain whole logical microbatches")
    if batch_keys is not None and len(batch_keys) != len(batches):
        raise ValueError("batch_keys length mismatch")
    labels = torch.cat([b.aux for b in batches])
    scale = aux_scale(labels)
    learner.optimizer.zero_grad(set_to_none=True)
    checks = []
    anchor = learner.anchor if not learner.warming else None
    if anchor is not None:
        anchor.begin_step(batches)
    with bf16_weight_cache(learner._bf16_layers):
        for idx in range(0, len(batches), pair_size):
            group = batches[idx : idx + pair_size]
            with timer("merge"):
                merged, sub_sizes = merge_packed_batches(group)
                # CPU pairing removes the original boundaries before this call.
                # Restore them for probe selection and per-microbatch metrics.
                if logical_micro_rows is not None:
                    sub_sizes = (logical_micro_rows,) * (sum(sub_sizes) // logical_micro_rows)
            with timer("scatter"):
                if dense_cache is not None and batch_keys is not None:
                    dense_parts = [
                        dense_cache.get(batch_keys[idx + j], g.public.sparse)
                        for j, g in enumerate(group)
                    ]
                    dense = dense_parts[0] if len(dense_parts) == 1 else torch.cat(dense_parts)
                else:
                    dense = fast_scatter(merged.public.sparse) if merged.public.sparse is not None else None
            with timer("forward"):
                if learner.warming:
                    with torch.no_grad():
                        policy = fast_policy(learner.model.actor, merged.public, dense, split_query=split_query)
                    c = learner.model.critic
                    pooled = None if merged.private is None else c.pool(*merged.private)
                    distributions = c(policy.context.detach(), merged.public.macro, pooled)
                else:
                    policy, distributions = fast_forward(learner.model, merged, dense, split_query=split_query)
                parts = [] if anchor is not None and anchor.probing else None
                ppo, ratio = ppo_loss(
                    learner.model.critic,
                    policy.logits,
                    distributions,
                    merged.public.macro,
                    merged.choices,
                    merged.targets,
                    learner.diagnostics,
                    learner.warming,
                    temperature=learner.temperature,
                    parts=parts,
                    entropy_bonus=getattr(getattr(learner, "fading", None), "entropy_bonus", True),
                )
                tasks = () if learner.warming else learner.model.auxiliary(policy, merged, scale)
            with timer("probes"):
                loss = (
                    ppo
                    if learner.warming
                    else combine_chunked(learner.controller, ppo, tasks, learner.probe_params, sub_sizes)
                )
                cursor = 0
                for sz in sub_sizes:
                    learner.losses.append(loss.detach()[cursor : cursor + sz].mean())
                    cursor += sz
                ok = loss.isfinite().all() & ratio.isfinite().all() & merged.targets.isfinite().all()
                for t in tasks:
                    ok = ok & t.isfinite().all()
                checks.append(ok)
            with timer("backward"):
                objective = loss.sum() / len(labels)
                if anchor is not None:
                    objective = anchor.add(objective, merged, policy.logits, parts, len(labels))
                objective.backward()
                del objective, parts
            del dense, policy, distributions, loss, ppo, tasks, ratio, merged
    with timer("adam"):
        if not torch.stack(checks).all():
            raise ValueError("Nonfinite loss, ratio or labels")
        if anchor is not None:
            anchor.end_step(learner)
            if anchor.calibration:
                return None
        norm = torch.nn.utils.clip_grad_norm_(
            learner.model.parameters(), 0.5, error_if_nonfinite=True
        )
        learner.optimizer.step()
    learner.norms.append(norm.detach())
    return norm


def plan_epoch_pairs(size: int, version: int, effective_rows: int = 8192, *, groups: int = 8, micro: int = 512):
    """Group each exact mix.epochs() step into same-group pairs for zero-GPU-cat CPU pairing.

    In SCRATCH-04 (effective_rows=8192, groups=8, micro=512), every optimizer step contains
    EXACTLY 2 microbatches from each of the 8 groups. Because gradient accumulation over the
    16 microbatches in a step is additive, pairing the two micros from the same group on CPU
    via NativeMergedHandle.public_ranges() eliminates GPU torch.cat while preserving exact
    step membership, macro-sort within each 512-row slot, RNG, and AuxController accounting.
    """
    if __package__ and "." in __package__:
        from ..schema15 import mix as s15_mix
    else:
        from schema15 import mix as s15_mix

    per_group = size // groups
    if effective_rows != 8192 or size % groups or per_group < 2:
        raise ValueError("Same-group pairing requires effective_rows=8192 and >=2 micros/group")
    paired_steps = []
    for step in s15_mix.epochs(size, version, effective_rows=effective_rows):
        by_group: dict[int, list[int]] = {}
        for idx in step:
            g = idx // per_group
            by_group.setdefault(g, []).append(idx)
        pairs = []
        for g in sorted(by_group):
            members = by_group[g]
            if len(members) != 2:
                raise ValueError(f"Expected 2 micros in group {g}, got {len(members)}")
            pairs.append((g, (members[0], members[1])))
        paired_steps.append(pairs)
    return paired_steps
