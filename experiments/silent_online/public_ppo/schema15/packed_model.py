"""Packed public actor with FP32 attention and the reference parameter names."""

import torch
from torch.nn import functional as F

from .model import Model, Policy, _OnlineAttention
from .packed_batch import PackedBatch, PublicBatch


def _mark(stage, *outputs):
    """Optional stage boundary for the isolated ROCm profiler."""


class _BF16Product(torch.autograd.Function):
    """Keep FP32 master gradients even when mm uses two BF16 inputs."""

    @staticmethod
    def forward(ctx, x, w):
        x, w = x.bfloat16(), w.bfloat16()
        ctx.save_for_backward(x, w)
        return torch.mm(x, w.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        g = grad.bfloat16()
        return (
            torch.mm(g, w, out_dtype=torch.float32),
            torch.mm(g.t(), x, out_dtype=torch.float32),
        )


class _BF16ProductCached(torch.autograd.Function):
    """Reuse step-scoped BF16 weight cast across microbatches with exact FP32 gradients."""

    @staticmethod
    def forward(ctx, x, w, w_bf16):
        x = x.bfloat16()
        ctx.save_for_backward(x, w_bf16)
        return torch.mm(x, w_bf16.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad):
        x, w_bf16 = ctx.saved_tensors
        g = grad.bfloat16()
        return (
            torch.mm(g, w_bf16, out_dtype=torch.float32),
            torch.mm(g.t(), x, out_dtype=torch.float32),
            None,
        )


def project(layer, x):
    if layer.bf16 and x.is_cuda:
        # Keep the accumulator output and the bias FP32. CPU OperandLinear
        # emulates these two input casts on the reference path.
        w_bf16 = getattr(layer, "_bf16_w", None)
        if w_bf16 is not None:
            return _BF16ProductCached.apply(x, layer.weight, w_bf16) + layer.bias
        return _BF16Product.apply(x, layer.weight) + layer.bias
    return layer(x)


def _heads(x):
    return x.unflatten(-1, (-1, 64)).transpose(1, 2)


def _sdpa(q, k, v, mask):
    return (
        F.scaled_dot_product_attention(
            _heads(q), _heads(k), _heads(v), attn_mask=mask[:, None, None, :]
        )
        .transpose(1, 2)
        .flatten(2)
    )


class _BoardRead(torch.autograd.Function):
    """Schema 10 packed kernel with different query and memory spans.

    A single boundary menu must not pad 1023 other owners to 1024 queries.
    """

    @staticmethod
    def forward(ctx, q, k, v, menu, memory):
        ctx.lengths = (menu.valid.size(1), memory.valid.size(1))
        out, lse, seed, offset, _, _ = torch.ops.aten._efficient_attention_forward(
            q, k, v, None, menu.offsets, memory.offsets, *ctx.lengths, 0.0, 0, True
        )
        ctx.save_for_backward(q, k, v, menu.offsets, memory.offsets, out, lse, seed, offset)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, qs, ks, out, lse, seed, offset = ctx.saved_tensors
        dq, dk, dv, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            q,
            k,
            v,
            None,
            out,
            qs,
            ks,
            *ctx.lengths,
            lse,
            0.0,
            seed,
            offset,
            0,
            False,
        )
        return dq, dk, dv, None, None


def packed_attention(qkv, spans, *, siblings=False):
    """No dense sibling fallback. ROCm uses the pinned varlen FP32 kernels."""
    d = qkv.size(1) // 3
    if qkv.is_cuda and torch.version.hip:
        from schema10_torch import PackedAttention

        return PackedAttention.apply(
            qkv.view(1, -1, 3, d // 64, 64), spans.offsets, spans.valid.size(1)
        ).reshape(-1, d)
    if not siblings:
        mix = _sdpa(*spans.rectangle(qkv).chunk(3, -1), spans.valid)
        return mix.flatten(0, 1).index_select(0, spans.slots)

    # Batch equal-length menus as independent heads. OnlineAttention saves
    # only q/k/v, output and one log normalizer per head/query for backward.
    lengths = spans.offsets.diff()
    result = qkv.new_empty((len(qkv), d))
    for m in lengths.unique().tolist():
        starts = spans.offsets[:-1][lengths == m]
        idx = (starts[:, None] + torch.arange(m, device=qkv.device)).flatten()
        grouped = qkv.index_select(0, idx).view(-1, m, 3, d // 64, 64)
        q, k, v = grouped.permute(2, 0, 3, 1, 4).flatten(1, 2).unbind()
        mix = _OnlineAttention.apply(q, k, v).view(-1, d // 64, m, 64)
        result.index_copy_(0, idx, mix.transpose(1, 2).reshape(-1, d))
    return result


def _self_attention(layer, x, spans, *, siblings=False):
    qkv = project(layer.qkv, x)
    mix = packed_attention(qkv, spans, siblings=siblings)
    return project(layer.proj, mix)


def _fuse(actor, b, dense):
    ids = actor.id_proj(actor.embedding(b.tags).sum(1))
    if b.tag_index is not None:
        ids = ids.index_select(0, b.tag_index)
    _mark("id", ids)
    base = ids + actor.num_proj(dense)
    _mark("numeric", base)
    if len(b.prior):
        p = actor.static_proj(b.prior).index_select(0, b.prior_index)
        base = base.index_add(0, b.prior_dst, p)
    _mark("static", base)
    chunks = (
        base.split([len(level.records) for level in b.levels]) if b.tag_index is not None else None
    )
    roots = []
    for start in (0, 3):
        children = None
        for i in range(start, start + 3):
            level = b.levels[i]
            x = chunks[i] if chunks is not None else base.index_select(0, level.records)
            _mark("gather", x)
            if len(level.target_rows):
                x = x.index_add(0, level.target_rows, roots[0].index_select(0, level.target_link))
                _mark("target_links", x)
            if children is not None and len(children):
                prev = b.levels[i - 1]
                values = F.gelu(children)
                if prev.children is not None:
                    values = values.index_select(0, prev.children)
                x = x.index_add(0, prev.parents, values * prev.weights[:, None])
            children = actor.fuse_norm(x)
            _mark("pool_norm", children)
        roots.append(children)
    return torch.cat(roots)


def _encode(a, b, fused):
    sources = [a.cls.expand(len(b.macro), -1), fused.index_select(0, b.live)]
    if len(b.history):
        h = F.gelu(a.history(fused.index_select(0, b.history))) * b.history_scale[:, None]
        pooled = h.new_zeros((b.memory.total - len(b.live), h.size(1)))
        sources.append(pooled.index_add_(0, b.history_group, h))
    x = torch.cat(sources).index_select(0, b.board_order)
    _mark("history_board", x)
    for block in a.blocks:
        x = x + _self_attention(block.attn, block.norm1(x), b.board)
        x = x + project(block.fc2, F.gelu(project(block.fc1, block.norm2(x))))
    return a.final_norm(x)


def _board_read(q, kv, menu, memory):
    heads = q.size(1) // 64
    k, v = kv.view(1, -1, 2, heads, 64).unbind(2)
    return _BoardRead.apply(q.view(1, -1, heads, 64), k, v, menu, memory).reshape_as(q)


def _policy(a, b, dense):
    fused = _fuse(a, b, dense)
    x = _encode(a, b, fused)
    _mark("encoder", x)
    actions = fused.index_select(0, b.actions)
    context = x.index_select(0, b.board.offsets[:-1]) + a.mode(b.mode)
    aligned = x[b.refs.clamp_min(0)].masked_fill((b.refs < 0).unsqueeze(-1), 0)
    tail = torch.cat((aligned.flatten(1), context.index_select(0, b.owner)), 1)
    _mark("binding", tail, actions)
    q = project(a.query, torch.cat((actions, tail), 1))
    non_cls = (
        b.non_cls
        if b.non_cls is not None
        else torch.arange(b.memory.total, device=x.device)
        + torch.repeat_interleave(b.memory.offsets.diff(), output_size=b.memory.total)
        + 1
    )
    kv = project(a.kv, x.index_select(0, non_cls))
    if q.is_cuda and torch.version.hip:
        read = _board_read(q, kv, b.menu, b.memory)
    else:
        grid = _sdpa(b.menu.rectangle(q), *b.memory.rectangle(kv).chunk(2, -1), b.memory.valid)
        read = grid.flatten(0, 1).index_select(0, b.menu.slots)
    residual = actions + project(a.read, read)
    _mark("board_read", residual)
    mixed = _self_attention(a.sibling, a.sibling_norm(residual), b.menu, siblings=True)
    _mark("siblings", mixed)
    features = torch.cat((a.post_norm(residual + mixed), tail), 1)
    n_actions = len(actions)
    if len(b.action_routes[0]) == n_actions:
        scores = a.combat[2](a.combat[1](project(a.combat[0], features))).squeeze(1)
    elif len(b.action_routes[1]) == n_actions:
        scores = a.macro[2](a.macro[1](project(a.macro[0], features))).squeeze(1)
    else:
        scores = x.new_empty(n_actions)
        for ids, head in zip(b.action_routes, (a.combat, a.macro), strict=True):
            if len(ids):
                hidden = project(head[0], features.index_select(0, ids))
                scores.index_copy_(0, ids, head[2](head[1](hidden)).squeeze(1))
    if b.score_source is not None:
        scores = scores.index_select(0, b.score_source)
    logits = x.new_full((b.legal.numel(),), -torch.inf)
    logits.index_copy_(0, b.menu.slots, scores + b.event_bias)
    _mark("scorers", logits)
    return Policy(logits.view_as(b.legal), context, features)


class PackedSchema15Model(Model):
    """Only public tensors can cross the policy boundary."""

    def policy(self, b: PublicBatch, dense=None):
        with torch.autocast(b.tags.device.type, enabled=False):
            return _policy(self.actor, b, b.sparse.scatter() if dense is None else dense)

    def forward(self, batch: PackedBatch, dense=None):
        b = batch.public
        with torch.autocast(b.tags.device.type, enabled=False):
            policy = self.policy(b, dense)
            c = self.critic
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
            _mark("critic", value, continuation)
            return policy, (value, continuation)

    def auxiliary(self, policy, batch, scale):
        chosen = batch.public.menu.offsets[:-1] + batch.choices
        return self.aux_heads(
            policy.context, policy.features.index_select(0, chosen), batch.aux, scale
        )
