"""Schema 13 learner with a shared context skip and tiled candidate-to-deck attention."""

import torch
import torch.nn.functional as F

from schema10_torch import EMA
from schema12_torch import Net12, _project
import schema13_packed
from schema13_model import RANK, VALUE_CENTERS, VALUE_EDGES, configuration, layer_count, shapes


class Net13(Net12):
    def __init__(self, width=None, heads=None, *, layers=None):
        self._initialize(*configuration(width, heads), layer_count(layers), shapes)
        self.register_buffer("value_centers", torch.from_numpy(VALUE_CENTERS.copy()), persistent=False)
        self.register_buffer("value_edges", torch.from_numpy(VALUE_EDGES[1:-1].copy()), persistent=False)
        with torch.no_grad():
            self.aux_weight.zero_()
            self.ctx_skip.zero_()
            self.deck_out.zero_()
            self.deck_q.normal_(std=self.width ** -0.5)
            self.deck_kv.normal_(std=self.width ** -0.5)

    def board_tokens(self, embedded, groups, pool, plan):
        if plan[0].ndim == 2:
            return schema13_packed.board_tokens(embedded, self.pool_query, plan)
        return super().board_tokens(embedded, groups, pool, plan)

    def field_projection(self):
        return self.fields

    def context(self, z, stats=None):
        base = z.tanh()
        skip = F.layer_norm(z, (self.width,)) @ self.ctx_skip
        if stats is not None:
            # Preserve channel identity for longitudinal comparisons on saturated outputs.
            stats["ctx_tanh_saturation_by_channel"] = (base.detach().abs() > 0.99).float().mean(0)
            stats["ctx_skip_rms_by_channel"] = skip.detach().square().mean(0).sqrt()
        return base + skip

    def packed_attention(self, qkv, offsets, length):
        if qkv.device.type != "cpu":
            return super().packed_attention(qkv, offsets, length)
        # CPU SDPA takes dense sequences. Split the compact buffer at the same
        # offsets as the accelerator kernel, preserving packed token ownership.
        parts = []
        for board in qkv.split(offsets.diff().tolist(), dim=1):
            q, k, v = board.permute(2, 0, 3, 1, 4).unbind(0)
            parts.append(F.scaled_dot_product_attention(q, k, v).transpose(1, 2))
        return torch.cat(parts, dim=1)

    def deck_scores(self, embedded, candidate, deck_rows, deck_map, owners, tiles, residual_index):
        kv = F.layer_norm(embedded[deck_rows], (self.width,)) @ self.deck_kv
        kv = F.pad(kv, (0, 0, 1, 0))
        chunks = []
        # Bound intermediate [tiles, deck_size, 64] gathers even on large menus.
        chunk_size = max(1, min(128, 16384 // deck_map.shape[1]))
        for start in range(0, tiles.shape[0], chunk_size):
            take = slice(start, start + chunk_size)
            cards = deck_map[owners[take]]
            k, v = kv[cards].chunk(2, dim=-1)
            q = F.layer_norm(candidate[tiles[take]], (self.width,)) @ self.deck_q
            scores = (q @ k.transpose(1, 2)) * RANK ** -0.5
            m = scores.masked_fill(cards[:, None] == 0, -torch.inf).softmax(-1) @ v
            chunks.append(((q * m) @ self.deck_out).flatten() * RANK ** -0.5)
        return F.pad(torch.cat(chunks), (1, 0))[residual_index]

    def forward(self, *inputs, all_values=False, bf16=False, training_heads=False, context_stats=None):
        if bf16:
            raise ValueError("Schema 13 requires FP32")
        split = inputs[16].ndim == 2 and torch.is_grad_enabled()
        # A packed transfer can append the inverse record plan before the five deck tensors.
        deck = 24 if len(inputs) == 30 else 23
        return self._forward(*inputs[:16], *inputs[deck + 5:], board_plan=inputs[16:deck],
                             deck_plan=inputs[deck:deck + 5], all_values=all_values, training_heads=training_heads,
                             context_stats=context_stats, project=schema13_packed.project if split else _project)
