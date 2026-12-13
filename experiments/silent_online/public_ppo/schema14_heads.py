"""ARCH-11 post-transformer heads. Only PublicPolicy belongs in the actor export."""

import torch
from torch import nn


def _mlp(inputs, width):
    return nn.Sequential(nn.Linear(inputs, 2 * width), nn.GELU(), nn.Linear(2 * width, 1))


def _route(x, macro, combat_head, macro_head):
    if macro.dtype != torch.bool or macro.shape != (len(x),):
        raise ValueError("Expected one boolean domain flag per row")
    # Avoid creating zero gradients for an inactive head with existing Adam moments.
    if not macro.any():
        return combat_head(x).squeeze(-1)
    if macro.all():
        return macro_head(x).squeeze(-1)
    out = x.new_empty(len(x))
    out[macro] = macro_head(x[macro]).squeeze(-1)
    out[~macro] = combat_head(x[~macro]).squeeze(-1)
    return out


class PublicPolicy(nn.Module):
    """Public candidate rows contain two references, action and owner context."""

    def __init__(self, width=256):
        super().__init__()
        self.cand_mlp = _mlp(4 * width, width)
        self.cand_mlp_m = _mlp(4 * width, width)

    def forward(self, public_candidates, candidate_macro):
        return _route(public_candidates, candidate_macro, self.cand_mlp, self.cand_mlp_m)


class TrainingValue(nn.Module):
    """Learner-only scalar baseline on public context and pre-generated content.

    The simulator supplies one list per observation. ID zero denotes padding.
    Slot IDs describe content type and position independently of public tokens.
    No private token or attention mask enters the public transformer.
    """

    def __init__(self, vocab_size, slots, width=256):
        super().__init__()
        self.fut_emb = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.fut_slot = nn.Embedding(slots, 32)
        self.fut_in = nn.Linear(96, width)
        self.fut_out = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.fut_out.weight)
        self.value_mlp = _mlp(2 * width, width)
        self.value_mlp_m = _mlp(2 * width, width)

    def forward(self, public_context, macro, *, future_ids, future_slots):
        if (future_ids.ndim != 2 or future_ids.shape != future_slots.shape
                or len(future_ids) != len(public_context)):
            raise ValueError("Expected aligned [observations, items] future records")
        private = torch.cat((self.fut_emb(future_ids), self.fut_slot(future_slots)), -1)
        encoded = torch.nn.functional.gelu(self.fut_in(private))
        keep = (future_ids != 0).unsqueeze(-1)
        pooled = (encoded * keep).sum(1) / keep.sum(1).clamp_min(1)
        value_input = torch.cat((public_context, self.fut_out(pooled)), -1)
        return _route(value_input, macro, self.value_mlp, self.value_mlp_m)
