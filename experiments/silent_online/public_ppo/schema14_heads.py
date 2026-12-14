"""ARCH-11 post-transformer heads. Only PublicPolicy belongs in the actor export."""

import torch
from torch import nn
from torch.nn import functional as F


class _Head(nn.Sequential):
    bf16 = False

    def forward(self, x):
        if not self.bf16 or not x.is_cuda:
            return super().forward(x)
        layer = self[0]
        bias = layer.bias
        hidden = F.linear(
            x.to(torch.bfloat16), layer.weight.to(torch.bfloat16),
            bias.to(torch.bfloat16) if bias is not None else None).float()
        return self[2](self[1](hidden))


def configure_heads(learner, enabled):
    heads = [m for root in (learner.actor, learner.critic)
             for m in root.modules() if isinstance(m, _Head)]
    if len(heads) != 5:
        raise ValueError("Expected two policy heads and three value heads")
    for head in heads:
        head.bf16 = enabled


def _mlp(inputs, width):
    return _Head(nn.Linear(inputs, 2 * width), nn.GELU(), nn.Linear(2 * width, 1))


def _route(x, macro, combat_head, macro_head, routes=None):
    if macro.dtype != torch.bool or macro.shape != (len(x),):
        raise ValueError("Expected one boolean domain flag per row")
    # Avoid creating zero gradients for an inactive head with existing Adam moments.
    if routes is not None:
        combat, strategic = routes
        if not strategic.numel():
            return combat_head(x).squeeze(-1)
        if not combat.numel():
            return macro_head(x).squeeze(-1)
        out = x.new_empty(len(x))
        out.index_copy_(0, strategic, macro_head(x.index_select(0, strategic)).squeeze(-1))
        out.index_copy_(0, combat, combat_head(x.index_select(0, combat)).squeeze(-1))
        return out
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

    def forward(self, public_candidates, candidate_macro, *, routes=None):
        return _route(public_candidates, candidate_macro, self.cand_mlp, self.cand_mlp_m, routes)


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


class LearnerForward(nn.Module):
    """Run the current public trunk once per pass, with private data confined to value."""

    def __init__(self, trunk, critic):
        super().__init__()
        self.trunk = trunk
        self.critic = critic

    def forward(self, public, macro, *, future_ids, future_slots):
        """PPO minibatch. Reuse this live context for candidate scoring."""
        context = self.trunk(public)
        if not context.requires_grad:
            raise RuntimeError("PPO requires a differentiable learner context")
        values = self.critic(context, macro, future_ids=future_ids, future_slots=future_slots)
        return context, values

    @torch.no_grad()
    def target_values(self, public, macro, *, future_ids, future_slots):
        """Score rollout and nonterminal bootstrap observations before any optimizer step."""
        return self.critic(self.trunk(public), macro, future_ids=future_ids, future_slots=future_slots)
