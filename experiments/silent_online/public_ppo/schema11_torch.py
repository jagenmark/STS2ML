"""Schema 11's board pooling with the shared FP32 PPO transformer."""

import torch

from schema10_torch import Net10
from schema11_model import configuration, layer_count, shapes


class Net11(Net10):
    def __init__(self, width=None, heads=None, *, layers=None):
        self._initialize(*configuration(width, heads), layer_count(layers), shapes)

    def board_tokens(self, embedded, groups, pool, plan):
        roots, root_mask, rows, offsets, owners, heads, pools = plan
        children = embedded.index_select(0, rows)
        queries = torch.cat((self.pool_query.new_zeros((1, self.width)), self.pool_query))
        scores = (children * queries.index_select(0, heads)).sum(-1) * self.width ** -0.5
        maximum = torch.segment_reduce(scores.detach(), "max", offsets=offsets)
        gates = (scores - maximum.index_select(0, owners)).exp()[:, None]
        sums = torch.segment_reduce(torch.cat((children * gates, gates), 1), "sum", offsets=offsets)
        means = torch.cat((torch.zeros_like(sums[:1, :-1]), sums[1:, :-1] / sums[1:, -1:]))
        return (embedded.index_select(0, roots) * root_mask[:, None]
                + means.index_select(0, pools[:, 0]) + means.index_select(0, pools[:, 1]))

    def forward(self, *inputs, all_values=False, bf16=False):
        if bf16:
            raise ValueError("Schema 11 requires FP32")
        base, plan = inputs[:16], inputs[16:23]
        return super().forward(*base, *inputs[23:], all_values=all_values, board_plan=plan)
