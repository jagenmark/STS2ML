"""S14-06 learner-only scalar or HL-Gauss values after public attention.

Use both outputs for current-learner bootstrap on nonterminal successors.
At terminal boundaries both bootstrap values are zero. On combat decisions
only, regress continuation against the remaining macro interval target.
Never include this module or its inputs in actor weights or public batches.
"""

import torch
from torch.nn import functional as F

from schema14_heads import TrainingValue, _mlp, _route


BINS = 56
V_MIN, V_MAX = -4., 10.
BIN_WIDTH = (V_MAX - V_MIN) / BINS
SIGMA = .75 * BIN_WIDTH
# Lift a broader prior than the label kernel. At migration the approximate
# gradient through the old scalar is WEIGHT / LIFT_SIGMA**2 times the MSE one.
LIFT_SIGMA = .5
WEIGHT = .25 * LIFT_SIGMA**2
HEADS = ("value_mlp", "value_mlp_m", "continuation_mlp")


def value_spec():
    return dict(kind="hl-gauss-v1", bins=BINS, minimum=V_MIN, maximum=V_MAX,
                sigma=SIGMA, weight=WEIGHT, lift_sigma=LIFT_SIGMA)


def centers():
    return V_MIN + (torch.arange(BINS, dtype=torch.float32) + .5) * BIN_WIDTH


class ValueBranch(TrainingValue):
    """Reuse the two TrainingValue heads and add a combat-only continuation MLP."""

    def __init__(self, vocab_size, slots, width=256, *, hl_gauss=False):
        if any(type(n) is not int or n <= 0 for n in (vocab_size, slots, width)):
            raise ValueError("Expected positive value dimensions including padding ID zero")
        super().__init__(vocab_size, slots, width)
        self.continuation_mlp = _mlp(2 * width, width)
        self.hl_gauss = hl_gauss
        if hl_gauss:
            self.register_buffer("centers", centers(), persistent=False)
            self.register_buffer("edges", self.centers[1:] - BIN_WIDTH / 2, persistent=False)
            # Retain _Head and its BF16 first projection. Final layers stay FP32.
            for name in HEADS:
                getattr(self, name)[2] = torch.nn.Linear(2 * width, BINS)

    def labels(self, targets):
        """Integrate across each bin, assigning the tails to the two outer bins."""
        cdf = torch.special.ndtr((self.edges - targets.float()[:, None]) / SIGMA)
        return torch.diff(cdf, prepend=torch.zeros_like(cdf[:, :1]),
                          append=torch.ones_like(cdf[:, :1]))

    def cross_entropy(self, logits, targets):
        return -(self.labels(targets) * logits.float().log_softmax(-1)).sum(-1)

    def expectation(self, logits):
        return (logits.float().softmax(-1) * self.centers).sum(-1)

    def _distributions(self, x, macro, routes):
        if macro.dtype != torch.bool or macro.shape != (len(x),):
            raise ValueError("Expected one boolean domain flag per row")
        combat, strategic = routes if routes is not None else (
            (~macro).nonzero().flatten(), macro.nonzero().flatten())
        # Match scalar routing, including None gradients for inactive Adam heads.
        if not combat.numel():
            value = self.value_mlp_m(x)
            return value, value
        if not strategic.numel():
            return self.value_mlp(x), self.continuation_mlp(x)
        fight = x.index_select(0, combat)
        value = x.new_empty((len(x), BINS), dtype=torch.float32)
        value.index_copy_(0, strategic, self.value_mlp_m(x.index_select(0, strategic)))
        value.index_copy_(0, combat, self.value_mlp(fight))
        return value, value.index_copy(0, combat, self.continuation_mlp(fight))

    def _values(self, context, macro, private, routes=None, *, with_logits=False):
        if context.ndim != 2 or context.size(1) != self.fut_out.out_features or not len(context):
            raise ValueError("Expected nonempty [observations, width] public context")
        x = torch.cat((context, private), -1)
        if self.hl_gauss:
            with torch.autocast(x.device.type, enabled=False):
                logits = self._distributions(x.float(), macro, routes)
                values = tuple(self.expectation(z) for z in logits)
                return (*values, logits) if with_logits else values
        value = _route(x, macro, self.value_mlp, self.value_mlp_m, routes)
        if routes is not None:
            combat, strategic = routes
            if not combat.numel():
                return value, value
            if not strategic.numel():
                return value, self.continuation_mlp(x).squeeze(-1)
            extra = self.continuation_mlp(x.index_select(0, combat)).squeeze(-1)
            return value, value.index_copy(0, combat, extra)
        if macro.all():
            return value, value
        if not macro.any():
            return value, self.continuation_mlp(x).squeeze(-1)
        continuation = value.clone()
        continuation[~macro] = self.continuation_mlp(x[~macro]).squeeze(-1)
        return value, continuation

    def public_values(self, context, macro):
        """Public fallback for diagnostics without embedding any private records."""
        return self._values(context, macro, torch.zeros_like(context))

    def encode_private(self, future_ids, future_slots):
        """Encode deduplicated private room records once per Adam batch or generation."""
        if future_ids.ndim != 2 or future_ids.shape != future_slots.shape:
            raise ValueError("Expected aligned long [observations, items] future records")
        if future_ids.dtype != torch.long or future_slots.dtype != torch.long:
            raise ValueError("Expected aligned long [observations, items] future records")
        if future_ids.size(1) == 0:
            return self.fut_out.weight.new_zeros((len(future_ids), self.fut_out.out_features))
        items = torch.cat((self.fut_emb(future_ids), self.fut_slot(future_slots)), -1)
        keep = (future_ids != 0).unsqueeze(-1)
        pooled = (F.gelu(self.fut_in(items)) * keep).sum(1) / keep.sum(1).clamp_min(1)
        return self.fut_out(pooled)

    def forward(self, context, macro, *, future_ids=None, future_slots=None, routes=None,
                private_owner=None, private_encoded=None, with_logits=False):
        if private_encoded is not None:
            if private_owner is not None:
                if private_owner.shape != macro.shape or private_owner.dtype != torch.long:
                    raise ValueError("Expected aligned long private_owner indices")
                private = private_encoded.index_select(0, private_owner)
            else:
                if len(private_encoded) != len(context):
                    raise ValueError("Expected aligned private_encoded rows")
                private = private_encoded
            return self._values(context, macro, private, routes, with_logits=with_logits)
        if (future_ids is None or future_slots is None
                or future_ids.ndim != 2 or future_ids.shape != future_slots.shape
                or (private_owner is None and len(future_ids) != len(context))
                or (private_owner is not None and
                    (private_owner.shape != macro.shape or private_owner.dtype != torch.long))
                or future_ids.dtype != torch.long or future_slots.dtype != torch.long):
            raise ValueError("Expected aligned long [observations, items] future records")
        if future_ids.size(1) == 0:
            return self._values(context, macro, torch.zeros_like(context), routes, with_logits=with_logits)

        # TrainingValue.forward returns only the routed scalar. Share its pooled
        # features between both predictions without a second embedding pass.
        private = self.encode_private(future_ids, future_slots)
        if private_owner is not None:
            private = private.index_select(0, private_owner)
        return self._values(context, macro, private, routes, with_logits=with_logits)
