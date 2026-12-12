"""Packed FP32 Schema 13 learner paths for the RX 9070 XT.

Only the transfer plan changes. Actor rows, dense CPU batches and checkpoints
keep their existing layout. Both reductions can change FP32 rounding order.
"""

import numpy as np
import torch


def pool_plan(plan):
    """Split constant-zero queries from learned ones while preserving child order."""
    roots, root_mask, rows, offsets, owners, heads, pools = plan
    # A query is constant within each pool. Keep the existing dummy in the learned
    # branch, so an all-uniform batch still yields a zero gradient for pool_query.
    attended = heads != 0
    attended[0] = True
    learned_pool = attended[offsets[:-1]]
    order = np.concatenate((np.flatnonzero(learned_pool), np.flatnonzero(~learned_pool)))
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    counts = np.diff(offsets)
    # The input plan assigns every non-zero pool exactly once in token order.
    # This inverse lets backward gather contributions without updating a dummy.
    parents = (np.flatnonzero(pools) // 2)[order[1:] - 1]
    info = np.stack((roots, root_mask, *remap[pools].T))
    return (info, np.concatenate((rows[attended], rows[~attended])),
            np.r_[0, counts[~learned_pool].cumsum()], np.r_[0, counts[learned_pool].cumsum()],
            remap[owners[attended]], heads[attended], parents)


class _JoinPools(torch.autograd.Function):
    """Every real pool belongs to exactly one token. Only the dummy can repeat."""

    @staticmethod
    def forward(ctx, root, learned, uniform, indices, parents):
        ctx.save_for_backward(parents)
        ctx.n = learned.shape[0]
        means = torch.cat((root.new_zeros((1, root.shape[1])), learned, uniform))
        return root + means.index_select(0, indices[0]) + means.index_select(0, indices[1])

    @staticmethod
    def backward(ctx, grad):
        (parents,) = ctx.saved_tensors
        values = grad.index_select(0, parents)
        return grad, values[:ctx.n], values[ctx.n:], None, None


def board_tokens(embedded, pool_query, plan):
    width = embedded.shape[1]
    info, rows, plain_offsets, offsets, owners, heads, parents = plan
    # A deck row may belong to both branches and the candidate-to-deck head.
    # Gather once so their embedding gradients keep the original grouping.
    all_children = embedded.index_select(0, rows)
    children, plain = all_children.split((heads.numel(), rows.numel() - heads.numel()))
    queries = torch.cat((pool_query.new_zeros((1, width)), pool_query))
    # Thousands of rows refer to just a handful of query vectors. Embedding
    # gathers the same values and groups repeated indices in its dense backward.
    selected = torch.nn.functional.embedding(heads, queries)
    scores = (children * selected).sum(-1) * width ** -0.5
    maximum = torch.segment_reduce(scores.detach(), "max", offsets=offsets)
    gates = (scores - maximum.index_select(0, owners)).exp()[:, None]
    sums = torch.segment_reduce(torch.cat((children * gates, gates), 1), "sum", offsets=offsets)
    learned = sums[1:, :-1] / sums[1:, -1:]
    # For a zero query, exp(score - max) is one for every finite child.
    uniform = torch.segment_reduce(plain, "mean", offsets=plain_offsets) if plain.numel() else plain
    root = embedded.index_select(0, info[0]) * info[1, :, None]
    return _JoinPools.apply(root, learned, uniform, info[2:], parents)


class _SplitWeight(torch.autograd.Function):
    """Preserve mm/addmm forward and activation gradients. Split only dW's long K."""

    @staticmethod
    def forward(ctx, residual, x, weight, parts):
        ctx.save_for_backward(x, weight)
        ctx.parts = parts
        if residual is not None:
            return torch.addmm(residual, x, weight)
        return x @ weight

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx = grad @ weight.T if ctx.needs_input_grad[1] else None
        dw = None
        if ctx.needs_input_grad[2]:
            a = x.reshape(-1, x.size(-1))
            b = grad.reshape(-1, grad.size(-1))
            n = a.size(0)
            parts = ctx.parts
            if n < parts * 16:
                dw = a.T @ b
            else:
                size = n // parts
                stop = size * parts
                # Avoid copying the [tokens, width] matrices just to pad a tail.
                at = a[:stop].view(parts, size, a.shape[1]).transpose(1, 2)
                rhs = b[:stop].view(parts, size, b.shape[1])
                dw = torch.bmm(at, rhs).sum(0)
                if stop < n:
                    dw = torch.addmm(dw, a[stop:].T, b[stop:])
        return grad if ctx.needs_input_grad[0] else None, dx, dw, None


def project(x, weight, residual=None):
    # At width 256 a single work group per output tile leaves most of the
    # device idle on the weight gradient. Sum independent FP32 partials.
    return _SplitWeight.apply(residual, x, weight, 32)
