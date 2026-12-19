"""Learner-only forecasts from the public context and the sampled candidate.

Targets contain alternating mask/value pairs. Missing values use zero and
their own mask. Each scale is the effective Adam batch size divided by the
number of valid labels for that component, or zero when absent.
"""

from torch import nn
from torch.nn import functional as F


def _head(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.GELU(), nn.Linear(64, outputs))


class AuxHeads(nn.Module):
    """No private value inputs, action logits or parameters on the actor."""

    def __init__(self, width):
        super().__init__()
        self.fight = _head(width, 2)
        self.short = _head(4 * width, 5)
        self.boss = _head(4 * width, 3)

    def forward(self, context, chosen, targets, scale):
        """Return three per-decision losses, with no microbatch reduction."""
        if (context.ndim != 2 or chosen.shape != (len(context), 4 * context.size(1))
                or targets.shape != (len(context), 12) or scale.shape != (6,)
                or targets.requires_grad or scale.requires_grad):
            raise ValueError("Invalid auxiliary features, labels or denominators")
        fight = self.fight(context)
        short = self.short(chosen)
        boss = self.boss(chosen)
        weights = targets[:, ::2] * scale

        # No regression target for remaining HP loss on a fatal fight.
        survival = F.binary_cross_entropy_with_logits(fight[:, 0], targets[:, 1], reduction="none")
        loss_hp = F.smooth_l1_loss(fight[:, 1], targets[:, 3], reduction="none")
        status = F.cross_entropy(short[:, :3], targets[:, 5].long(), reduction="none")
        own = F.smooth_l1_loss(short[:, 3], targets[:, 7], reduction="none")
        enemy = F.smooth_l1_loss(short[:, 4], targets[:, 9], reduction="none")
        outcome = F.cross_entropy(boss, targets[:, 11].long(), reduction="none")
        return (weights[:, 0] * survival + weights[:, 1] * loss_hp,
                weights[:, 2] * status + weights[:, 3] * own + weights[:, 4] * enemy,
                weights[:, 5] * outcome)
