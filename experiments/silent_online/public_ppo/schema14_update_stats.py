"""Read-only PPO probes. No tensors survive the collection update."""
from collections import defaultdict
import math

import torch


def _group(name):
    for prefix, group in (
        ("actor.policy.cand_mlp_m.", "policy_macro"),
        ("actor.policy.cand_mlp.", "policy_combat"),
        ("critic.value_mlp_m.", "value_macro"),
        ("critic.value_mlp.", "value_combat"),
        ("critic.continuation_mlp.", "continuation"),
        ("critic.", "critic_other"),
        ("aux_heads.", "aux_heads"),
        ("actor.policy.", "policy_other"),
    ):
        if name.startswith(prefix):
            return group
    return "trunk"


class UpdateStats:
    def __init__(self, learner, sample_weights):
        self.params = dict(learner.named_parameters())
        self.before = {k: p.detach().clone() for k, p in self.params.items()} if sample_weights else {}
        self.steps = []

    @torch.no_grad()
    def before_clip(self):
        # A missing gradient must remain None for Adam. Queue only scalar norms.
        active = {k: p.grad for k, p in self.params.items() if p.grad is not None}
        norms = torch._foreach_norm(list(active.values())) if active else ()
        self.steps.append(dict(zip(active, norms, strict=True)))

    @torch.no_grad()
    def finish(self):
        result = {}
        if self.before:
            old = list(self.before.values())
            base = torch._foreach_norm(old)
            torch._foreach_sub_(old, list(self.params.values()))
            delta = torch._foreach_norm(old)
            pairs = torch.stack((torch.stack(base), torch.stack(delta)), dim=1).tolist()
            result["relative_update"] = {
                k: change / size if size else None
                for k, (size, change) in zip(self.before, pairs, strict=True)}
            self.before.clear()
        # Same order as the global norms, so the exact clipped steps can be identified.
        values = [n for step in self.steps for n in step.values()]
        scalars = iter(torch.stack(values).tolist() if values else [])
        groups = sorted({_group(k) for k in self.params})
        trace = {g: [] for g in groups}
        for step in self.steps:
            squares = defaultdict(float)
            for name in step:
                squares[_group(name)] += next(scalars) ** 2
            for g in groups:
                trace[g].append(math.sqrt(squares[g]))
        result["grad_norm_before_clip"] = trace
        return result
