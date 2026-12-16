"""Optimizer groups for the private Schema 13 accumulation experiment."""

import numpy as np
import torch


def audit_indices(size, budget):
    """Draw one row per equal-width stratum without touching training RNG."""
    if size <= 0 or budget <= 0:
        raise ValueError("Expected positive row count and audit budget")
    bounds = np.arange(min(size, budget) + 1, dtype=np.int64) * size // min(size, budget)
    return np.random.default_rng(21618).integers(bounds[:-1], bounds[1:])


def validate(schema, bf16, expert, rows, minibatch, factor, ema):
    if schema != 13 or bf16 or expert or ema is None:
        raise ValueError("REG-07 requires ordinary FP32 Schema 13 with EMA")
    if factor not in (1, 4, 8) or rows <= 0 or minibatch <= 0 or rows % (minibatch * factor):
        raise ValueError("Require complete optimizer groups within each epoch")
    if ema.decay != 0.999:
        raise ValueError("Unexpected baseline EMA decay")


def add_terms(total, gradients):
    """Accumulate the three diagnostic components before subtracting from total."""
    if total is None:
        return list(gradients)
    for i, g in enumerate(gradients):
        if g is not None:
            total[i] = g if total[i] is None else total[i] + g
    return total


class Group:
    def __init__(self, opt, ema, parameters, factor):
        self.opt, self.ema, self.parameters, self.factor = opt, ema, parameters, factor
        self.head = getattr(opt, "prefight_adam", None)
        self.steps = 0
        self.losses = []
        self.terms = [None] * 3

    def backward(self, loss, diagnostic_losses, gradients):
        if not self.losses:
            self.opt.zero_grad(set_to_none=True)
            if self.head is not None:
                self.head.zero_grad(set_to_none=True)
        if diagnostic_losses is not None:
            for i, component in enumerate(diagnostic_losses):
                contribution = gradients(component / self.factor, self.parameters)
                self.terms[i] = add_terms(self.terms[i], contribution)
        self.losses.append(loss.detach())
        (loss / self.factor).backward()
        return len(self.losses) == self.factor

    def clip(self, gpu):
        if len(self.losses) != self.factor:
            raise ValueError("Incomplete optimizer group")
        # Match the production clip scope. The pre-fight head has its own Adam.
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, 0.5, foreach=True if gpu else None)
        checks = [*self.losses, norm]
        if self.head is not None:
            head = [p.grad for p in self.opt.prefight.parameters() if p.grad is not None]
            if head:
                checks.append(torch.nn.utils.get_total_norm(head))
        if not torch.isfinite(torch.stack(checks)).all().item():
            raise ValueError("Nonfinite group loss or gradient")
        return norm

    def step(self):
        self.opt.step()
        if self.head is not None:
            self.head.step()
        # Match total retention per decision, counting only actual Adam steps.
        old = self.ema.decay
        try:
            self.ema.decay = old ** self.factor
            self.ema.update()
        finally:
            self.ema.decay = old
        self.losses.clear()
        self.steps += 1


def check_resume(saved, factor):
    if saved is not None:
        previous = saved.get("reg07_factor")
        if previous is None and saved.get("generation") != 21618:
            raise ValueError("Start REG-07 only at the unmodified v21618 boundary")
        if previous is not None and previous != factor:
            raise ValueError("Cannot change accumulation across a private restart")


@torch.no_grad()
def snapshot(model, inputs):
    logits, value, _ = model(*inputs, all_values=True, bf16=False)
    return logits.double().log_softmax(-1), value.double()


def movement(actor, start, end, combat, choices):
    """Measure changes on identical menus. Exclude forced decisions."""
    output = {}
    for label, mask in (("combat", combat), ("macro", ~combat)):
        take = mask & choices
        if not take.any():
            continue
        a, b, c = [lp[take] for lp, _ in (actor, start, end)]
        x, y, z = [v[take] for _, v in (actor, start, end)]
        def distance(u, v):
            return (u.exp() - v.exp()).abs().sum(1).mean() / 2
        def kl(u, v):
            return (u.exp() * (u - v).masked_fill(u.isneginf(), 0)).sum(1).mean()
        gap, step, left = distance(a, b), distance(b, c), distance(a, c)
        denom = (x - y).square().sum()
        gap_rms = (x - y).square().mean().sqrt()
        projection = ((z - y) * (x - y)).sum() / denom if denom > 1e-12 else None
        output[label] = dict(rows=int(take.sum()), actor_kl_before=float(kl(a, b)),
                             actor_kl_after=float(kl(a, c)), learner_kl=float(kl(b, c)),
                             start_gap=float(gap), change=float(step), remaining=float(left),
                             retraced=float((gap + step - left) / (2 * gap)) if gap > 1e-12 else None,
                             value_gap_rms=float(gap_rms),
                             value_step_rms=float((z - y).square().mean().sqrt()),
                             value_remaining_rms=float((z - x).square().mean().sqrt()),
                             value_return_rms=float(projection * gap_rms) if projection is not None else None,
                             value_projection=float(projection) if projection is not None else None)
    return output
