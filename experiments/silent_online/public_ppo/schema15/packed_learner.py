"""On-policy split credit, effective-batch PPO, AUX probes and fixed-menu diagnostics."""

import random
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from schema10_credit import standardize
from schema14_credit import split_advantages
from schema14_value import WEIGHT

from .model import AuxController


@torch.no_grad()
def target_pass(model, batch, dense=None):
    """Selected start log probabilities and both current learner bootstraps."""
    policy, (z, c) = model(batch, dense)
    chosen = policy.logits.log_softmax(1).gather(1, batch.choices[:, None]).squeeze(1)
    v = model.critic.expectation(z)
    continuation = torch.where(batch.public.macro, v, model.critic.expectation(c))
    return torch.stack((chosen, v, continuation), 1)


@torch.no_grad()
def targets(predictions, behavior, rewards, terminal, cuts, macro, successor):
    """First n rows are decisions, subsequent rows are concrete cut observations."""
    n = len(rewards)
    terminal, cuts, macro = (np.asarray(a, dtype=bool) for a in (terminal, cuts, macro))
    successor = np.asarray(successor)
    if (
        not n
        or terminal.shape != (n,)
        or cuts.shape != (n,)
        or successor.shape != (n,)
        or successor.dtype.kind not in "iu"
        or not cuts[-1]
        or (terminal & ~cuts).any()
        or macro.shape != (len(predictions),)
        or predictions.shape[1:] != (3,)
        or len(macro) < n
        or (successor < 0).any()
        or (successor >= len(macro)).any()
        or np.any(~cuts & (successor != np.arange(1, n + 1)))
        or np.any(cuts & ~terminal & (successor < n))
        or behavior.shape != (n,)
    ):
        raise ValueError("Invalid trajectory or missing cut bootstrap")
    _, v, c = predictions.cpu().numpy().T
    combat = ~macro
    advantage, remaining = split_advantages(
        rewards,
        v[:n],
        np.where(terminal, 0, v[successor]),
        terminal,
        cuts,
        combat[:n],
        combat[successor],
        c[:n],
        np.where(terminal, 0, c[successor]),
    )
    arrays = np.stack((standardize(advantage, combat[:n]), v[:n] + advantage, remaining), 1)
    result = torch.cat((behavior[:, None], torch.from_numpy(arrays).to(predictions.device)), 1)
    if not (torch.isfinite(predictions).all() & torch.isfinite(result).all()):
        raise ValueError("Nonfinite target pass")
    return result


def ppo_loss(critic, logits, distributions, macro, choices, labels, diagnostics=None, warmup=False):
    behavior, adv, returns, remaining = labels.unbind(1)
    logs = logits.log_softmax(1)
    entropy = -(logs.exp() * logs.masked_fill(logits.isneginf(), 0)).sum(1)
    log_ratio = logs.gather(1, choices[:, None]).squeeze(1) - behavior
    ratio = log_ratio.exp()
    if diagnostics is not None:
        with torch.no_grad():
            kl = ratio - 1 - log_ratio
            clipped = (ratio - 1).abs() > 0.2
            values = torch.stack((torch.ones_like(kl), entropy, kl, clipped), 1)
            total = values.sum(0)
            domain = (values * macro[:, None]).sum(0)
            diagnostics.append(torch.stack((total, total - domain, domain)))
    surrogate = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    y = critic.labels(torch.cat((returns, remaining)))
    main, cont = (-(y * torch.cat(distributions).log_softmax(1)).sum(1)).chunk(2)
    if warmup:
        return WEIGHT * (main + cont.masked_fill(macro, 0)), ratio
    loss = (
        WEIGHT * (main + cont.masked_fill(macro, 0))
        - surrogate
        - torch.where(macro, 0.05, 0.01) * entropy
    )
    return loss, ratio


def aux_scale(labels):
    counts = labels[:, ::2].sum(0)
    return torch.where(counts > 0, len(labels) / counts.clamp_min(1), 0)


def untimed(name):
    return nullcontext()


class Learner:
    """One controller clock per completed update, one clip per effective batch."""

    def __init__(self, model, *, seed=15, optimizer="adam", normuon_lr=5e-5, kickstart=False):
        self.model = model
        self.probe_params = tuple(
            getattr(model.actor, "trunk", model.actor).final_norm.parameters()
        )
        self.controller = AuxController(seed)
        self.kind = optimizer
        self.kickstart = kickstart
        self.warmed = 0
        if optimizer == "normuon":
            from .normuon import Hybrid

            self.optimizer = Hybrid(model, normuon_lr)
        elif optimizer == "adam":
            self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, eps=1e-5)
        else:
            raise ValueError("Unknown optimizer")

    @property
    def version(self):
        return self.controller.completed + self.warmed

    @property
    def warming(self):
        return self.kickstart and self.warmed < 2

    def begin_update(self):
        self.diagnostics, self.losses, self.norms = [], [], []
        if not self.warming:
            self.controller.begin_update()
            if hasattr(self.optimizer, "reset_momentum"):
                self.optimizer.reset_momentum()
        for group in self.optimizer.param_groups:
            group["lr"] = group.get("lr_scale", 1) * (
                1e-5 + 4e-5 * min(1, self.controller.completed / 63)
            )

    def step(self, batches, *, timer=untimed):
        batches = tuple(batches)
        labels = torch.cat([b.aux for b in batches])
        scale = aux_scale(labels)
        self.optimizer.zero_grad(set_to_none=True)
        checks = []
        for batch in batches:
            with timer("scatter"):
                dense = batch.public.sparse.scatter() if batch.public.sparse is not None else None
            with timer("forward"):
                if self.warming:
                    with torch.no_grad():
                        policy = self.model.policy(batch.public, dense)
                    c = self.model.critic
                    pooled = None if batch.private is None else c.pool(*batch.private)
                    distributions = c(policy.context.detach(), batch.public.macro, pooled)
                else:
                    policy, distributions = self.model(batch, dense)
                ppo, ratio = ppo_loss(
                    self.model.critic,
                    policy.logits,
                    distributions,
                    batch.public.macro,
                    batch.choices,
                    batch.targets,
                    self.diagnostics,
                    self.warming,
                )
                tasks = () if self.warming else self.model.auxiliary(policy, batch, scale)
            with timer("probes"):
                loss = (
                    ppo if self.warming else self.controller.combine(ppo, tasks, self.probe_params)
                )
                self.losses.append(loss.detach().mean())
                checks.append(
                    torch.isfinite(torch.cat((loss, ratio, batch.targets.flatten(), *tasks))).all()
                )
            with timer("backward"):
                (loss.sum() / len(labels)).backward()
            del dense, policy, distributions, loss, ppo, tasks, ratio
        with timer("adam"):
            if not torch.stack(checks).all():
                raise ValueError("Nonfinite loss, ratio or labels")
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 0.5, error_if_nonfinite=True
            )
            self.optimizer.step()
        self.norms.append(norm.detach())
        return norm

    def metrics(self):
        result = dict(
            loss=torch.stack(self.losses).mean().item(),
            gradient_norm_max=torch.stack(self.norms).max().item(),
        )
        for prefix, (count, ent, kl, clipped) in zip(
            ("", "combat_", "macro_"), torch.stack(self.diagnostics).sum(0).tolist(), strict=True
        ):
            for key, value in (
                ("entropy", ent),
                ("approximate_kl", kl),
                ("clip_fraction", clipped),
            ):
                result[prefix + key] = value / count if count else None
        return result

    def end_update(self):
        if self.warming:
            self.warmed += 1
            return dict(aux_microbatches=0)
        return self.controller.end_update()


class Reservoir:
    """Uniform per-domain samples of choice rows, retaining actual domain counts."""

    def __init__(self, seed, limit=128):
        self.rng = random.Random(seed)
        self.counts = [0, 0]
        self.samples = [[], []]
        self.limit = limit

    def offer(self, index, macro, size):
        if size < 2:
            return
        self.counts[macro] += 1
        bucket = self.samples[macro]
        if len(bucket) < self.limit:
            bucket.append(index)
        else:
            j = self.rng.randrange(self.counts[macro])
            if j < self.limit:
                bucket[j] = index

    @property
    def indices(self):
        return self.samples[0] + self.samples[1]


@dataclass(frozen=True)
class FixedPanel:
    public: object
    commands: tuple
    versions: tuple[int, int]
    counts: tuple[int, int]
    behavior: torch.Tensor
    start: torch.Tensor

    @classmethod
    @torch.no_grad()
    def freeze(cls, public, commands, versions, counts, behavior, model):
        if (
            len(commands) != len(public.macro)
            or len(versions) != 2
            or len(counts) != 2
            or not torch.equal(public.legal.sum(1).cpu(), torch.tensor(list(map(len, commands))))
            or not (public.legal.sum(1) >= 2).all()
        ):
            raise ValueError("Invalid panel alignment")
        for i, count in enumerate(counts):
            if (public.macro == bool(i)).sum().item() != min(count, 128):
                raise ValueError("Panel domain count mismatch")
        start = model.policy(public).logits.log_softmax(1)
        if (
            behavior.shape != start.shape
            or behavior.dtype != torch.float32
            or not torch.allclose(behavior.logsumexp(1), torch.zeros_like(start[:, 0]), atol=2e-6)
        ):
            raise ValueError("Invalid behavior log probabilities")
        return cls(
            public,
            tuple(commands),
            tuple(versions),
            tuple(counts),
            behavior.detach().clone(),
            start,
        )

    @torch.no_grad()
    def score(self, model, *, at_start=False):
        if not sum(self.counts):
            raise ValueError("Empty fixed panel")
        now = self.start if at_start else model.policy(self.public).logits.log_softmax(1)
        result = {}
        for key, ref in (("behavior", self.behavior), ("start", self.start)):
            for logs in (ref, now):
                if (
                    not torch.equal(logs.isfinite(), self.public.legal)
                    or not logs[~self.public.legal].isneginf().all()
                ):
                    raise ValueError("Changed panel mask or nonfinite scores")
            kl = (ref.exp() * (ref - now).masked_fill(~self.public.legal, 0)).sum(1)
            means = [
                kl[self.public.macro == bool(i)].mean().item() if n else None
                for i, n in enumerate(self.counts)
            ]
            overall = sum((v or 0.0) * n for v, n in zip(means, self.counts, strict=True)) / sum(
                self.counts
            )
            result[key] = dict(combat=means[0], macro=means[1], combined=overall)
        return result
