"""Schema 12 FP32 transformer with distributional critics and learner heads."""

import torch
import torch.nn.functional as F

from schema10_torch import PackedAttention
from schema11_torch import Net11
from schema12_features import CORRECTION_INDICES
from schema12_model import (
    VALUE_BINS, VALUE_CENTERS, VALUE_EDGES, VALUE_SIGMA,
    configuration, layer_count, lift_values, shapes,
)


def _project(x, weight, residual=None):
    return x @ weight if residual is None else torch.addmm(residual, x, weight)


class Net12(Net11):
    def __init__(self, width=None, heads=None, *, layers=None):
        self._initialize(*configuration(width, heads), layer_count(layers), shapes)
        self.register_buffer("value_centers", torch.from_numpy(VALUE_CENTERS.copy()), persistent=False)
        self.register_buffer("value_edges", torch.from_numpy(VALUE_EDGES[1:-1].copy()), persistent=False)
        self.register_buffer("correction_indices", torch.tensor(CORRECTION_INDICES), persistent=False)
        weight, bias = lift_values((torch.randn(2, self.width) * 0.08).numpy(), torch.zeros(2).numpy())
        with torch.no_grad():
            self.value.copy_(torch.from_numpy(weight))
            self.value_bias.copy_(torch.from_numpy(bias))
            self.aux_weight.zero_()
            self.preview_mix.fill_(1)

    def gauss_labels(self, target):
        # The edge bins absorb both Gaussian tails. This keeps extreme
        # returns normalized, including targets outside the support.
        cdf = torch.special.ndtr((self.value_edges - target[:, None]) / VALUE_SIGMA)
        return torch.diff(cdf, prepend=torch.zeros_like(cdf[:, :1]), append=torch.ones_like(cdf[:, :1]))

    def forward(self, *inputs, all_values=False, bf16=False, training_heads=False):
        if bf16:
            raise ValueError("Schema 12 requires FP32")
        return self._forward(*inputs[:16], *inputs[23:], board_plan=inputs[16:23],
                             all_values=all_values, training_heads=training_heads)

    def field_projection(self):
        return torch.cat((self.fields, self.preview_mix * self.fields.index_select(0, self.correction_indices)))

    def context(self, z, stats=None):
        return z.tanh()

    def packed_attention(self, qkv, offsets, length):
        return PackedAttention.apply(qkv, offsets, length)

    def _forward(self, bi, bf, bg, b_index, b_mask, hi, hf, h_mask, ci, cf, cg, refs, c_index,
                valid, combat, prior, board_offsets=None, *, all_values=False, board_plan=(),
                 training_heads=False, deck_plan=None, context_stats=None, project=_project):
        packed = board_offsets is not None
        fields = self.field_projection()

        def embed(ids, x):
            return (F.embedding(ids[..., 0], self.role) + F.embedding(ids[..., 1], self.identity)
                    + project(x, fields)).tanh()

        def pool(h, segments):
            root = h[segments[:-1]]
            sums = torch.segment_reduce(h, "sum", offsets=segments)
            return root + (sums - root) / (segments.diff() - 1).clamp_min(1)[:, None]

        embedded = embed(bi, bf)
        tokens = self.board_tokens(embedded, bg, pool, board_plan)
        if not packed:
            tokens = tokens[b_index]
        width, heads = self.width, self.heads
        batch, length = b_index.shape
        for i in range(self.layers):
            x = F.layer_norm(tokens, (width,), getattr(self, f"attention_scale{i}"),
                             getattr(self, f"attention_bias{i}"))
            qkv = project(x, getattr(self, f"qkv{i}"))
            if packed:
                attn = self.packed_attention(qkv.view(1, -1, 3, heads, width // heads),
                                             board_offsets, length).view_as(tokens)
            else:
                qkv = qkv.view(batch, length, 3, heads, width // heads)
                q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
                with torch.amp.autocast("cuda", enabled=False):
                    attn = F.scaled_dot_product_attention(q.float(), k.float(), v.float(),
                                                          attn_mask=b_mask[:, None, None, :])
                attn = attn.transpose(1, 2).reshape(tokens.shape)
            out = getattr(self, f"out{i}")
            tokens = project(attn, out, tokens) if packed else tokens + attn @ out
            x = F.layer_norm(tokens, (width,), getattr(self, f"mlp_scale{i}"),
                             getattr(self, f"mlp_bias{i}"))
            hidden = project(x, getattr(self, f"up{i}")).relu()
            down = getattr(self, f"down{i}")
            tokens = project(hidden, down, tokens) if packed else tokens + hidden @ down
        tokens = F.layer_norm(tokens, (width,), self.final_scale, self.final_bias)
        if packed:
            gate = (tokens @ self.query).tanh().exp()[:, None]
            totals = torch.segment_reduce(torch.cat((tokens * gate, gate), 1), "sum", offsets=board_offsets)
            board = totals[:, :-1] / totals[:, -1:]
        else:
            gate = (tokens @ self.query).tanh().exp() * b_mask
            board = (tokens * gate[..., None]).sum(1) / gate.sum(1, keepdim=True)
        history = (embed(hi, hf) * h_mask[..., None]).sum(1) / h_mask.sum(1, keepdim=True).clamp_min(1)
        ctx = self.context(board @ self.state + history @ self.past, context_stats)
        owner, card, target = refs.unbind(1)
        candidate = pool(embed(ci, cf), cg)
        if packed:
            start = board_offsets[owner]
            linked_card = tokens.index_select(0, start + card.clamp_min(0))
            linked_target = tokens.index_select(0, start + target.clamp_min(0))
        else:
            linked_card = tokens[owner, card.clamp_min(0)]
            linked_target = tokens[owner, target.clamp_min(0)]
        x = torch.cat((candidate, linked_card * (card >= 0)[:, None],
                       linked_target * (target >= 0)[:, None], ctx[owner]), 1)
        hidden = (x @ self.policy_in + self.policy_bias[:, None]).relu()
        scores = (hidden * self.policy_out[:, None]).sum(-1) + self.policy_offset[:, None]
        scores = torch.where(combat[owner], scores[1], scores[0])
        if deck_plan is not None and deck_plan[0].numel():
            scores = scores + self.deck_scores(embedded, candidate, *deck_plan)
        logits = torch.where(valid, scores[c_index] + prior, prior)
        distributions = (ctx @ self.value.T + self.value_bias).reshape(batch, 2, VALUE_BINS)
        values = (distributions.softmax(-1) * self.value_centers).sum(-1)
        value = torch.where(combat, values[:, 1], values[:, 0])
        if training_heads:
            aux = ctx @ self.aux_weight.T + self.aux_bias
            if training_heads == "prefight":
                return logits, value, values[:, 0], distributions, aux, ctx
            return logits, value, values[:, 0], distributions, aux
        return (logits, value, values[:, 0]) if all_values else (logits, value)
