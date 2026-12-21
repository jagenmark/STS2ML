"""Batched NorMuon for hidden projections, Adam for all other parameters."""

from collections import defaultdict
import math

import torch


BETA = 0.8


def rms_scale(rows, cols):
    """Match Adam's ~0.2 elementwise RMS step size independent of matrix aspect ratio."""
    return 0.2 * math.sqrt(max(rows, cols))


def partition(model):
    a = model.actor
    hidden = {
        a.query.weight: 1,
        a.kv.weight: 2,
        a.read.weight: 1,
        a.sibling.qkv.weight: 3,
        a.sibling.proj.weight: 1,
    }
    for block in a.blocks:
        hidden.update(
            {
                block.attn.qkv.weight: 3,
                block.attn.proj.weight: 1,
                block.fc1.weight: 1,
                block.fc2.weight: 1,
            }
        )
    return [p for p in model.parameters() if p not in hidden], hidden


def orthogonalize(x):
    """Five quintic Newton-Schulz steps per matrix, always form the smaller Gram."""
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    if x.is_cuda:
        x = x.bfloat16()
    for _ in range(5):
        gram = x @ x.mT
        poly = -4.775 * gram + 2.0315 * (gram @ gram)
        x = 3.4445 * x + poly @ x
    return (x.mT if tall else x).float()


def normalize(x, variance):
    """Track row RMS for tall matrices and column RMS for wide ones. Preserve scale."""
    axis = -1 if x.size(-2) >= x.size(-1) else -2
    variance.lerp_(x.square().mean(axis, keepdim=True), 0.05)
    unit = x * variance.clamp_min(1e-12).rsqrt()
    return unit * (
        x.norm(dim=(-2, -1), keepdim=True) / unit.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
    )


class Hybrid(torch.optim.Optimizer):
    """Use one optimizer state dictionary and share the first group with Adam."""

    def __init__(self, model, normuon_lr):
        if not math.isfinite(normuon_lr) or normuon_lr <= 0:
            raise ValueError("Invalid NorMuon learning rate")
        adam, hidden = partition(model)
        self.adam = torch.optim.Adam(adam, lr=1e-5, eps=1e-5)
        self.scale = normuon_lr / 5e-5
        super().__init__(
            [
                self.adam.param_groups[0],
                dict(
                    params=list(hidden),
                    splits=list(hidden.values()),
                    lr_scale=self.scale,
                    lr=self.scale * 1e-5,
                    beta=BETA,
                    rms_matched=True,
                ),
            ],
            {},
        )
        self.adam.state = self.state

    def reset_momentum(self):
        """Clear NorMuon velocity between PPO updates while keeping neuron RMS variance."""
        for p in self.param_groups[1]["params"]:
            state = self.state.get(p)
            if state and "momentum" in state:
                state["momentum"].zero_()

    def load_state_dict(self, state_dict):
        groups = state_dict["param_groups"]
        if (
            len(groups) != 2
            or groups[1]["lr_scale"] != self.scale
            or groups[1]["splits"] != self.param_groups[1]["splits"]
            or groups[1].get("beta") != BETA
            or not groups[1].get("rms_matched")
        ):
            raise ValueError("Incompatible NorMuon groups")
        super().load_state_dict(state_dict)
        self.adam.param_groups = self.param_groups[:1]
        self.adam.state = self.state

    @torch.no_grad()
    def step(self, closure=None):
        loss = self.adam.step(closure)
        group = self.param_groups[1]
        beta = group["beta"]
        buckets = defaultdict(list)
        for p, split in zip(group["params"], group["splits"], strict=True):
            if p.grad is None:
                continue
            rows, cols = p.size(0) // split, p.size(1)
            state = self.state[p]
            if not state:
                shape = (rows, 1) if rows >= cols else (1, cols)
                state.update(
                    step=0, momentum=torch.zeros_like(p), variance=p.new_zeros(split, *shape)
                )
            state["step"] += 1
            buckets[rows, cols, split].append(p)
        for (rows, cols, split), params in buckets.items():
            momentum = [self.state[p]["momentum"] for p in params]
            grads = [p.grad for p in params]
            torch._foreach_lerp_(momentum, grads, 1 - beta)
            directions = torch._foreach_lerp(grads, momentum, beta)
            x = orthogonalize(torch.stack(directions).view(-1, rows, cols))
            buffers = [self.state[p]["variance"] for p in params]
            variance = torch.cat(buffers)
            delta = normalize(x, variance).view(len(params), split * rows, cols)
            torch._foreach_copy_(buffers, variance.split(split))
            torch._foreach_add_(params, delta.unbind(), alpha=-group["lr"] * rms_scale(rows, cols))
        return loss
