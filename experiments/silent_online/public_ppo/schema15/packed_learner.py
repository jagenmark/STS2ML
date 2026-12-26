"""On-policy split credit, effective-batch PPO, AUX probes and fixed-menu diagnostics."""

import math
import random
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
from schema10_credit import standardize
from schema14_credit import split_advantages as _reference_advantages
from schema14_value import WEIGHT

from .model import AuxController


def split_advantages(rewards, values, next_values, terminal, cuts, combat, next_combat,
                     macro_values, next_macro_values, **parameters):
    """Keep the shared implementation for overrides and non-packed inputs."""
    args = (rewards, values, next_values, terminal, cuts, combat, next_combat,
            macro_values, next_macro_values)
    floats = (rewards, values, next_values, macro_values, next_macro_values)
    flags = (terminal, cuts, combat, next_combat)
    if (
        parameters
        # The optimized recurrences apply only while the shared defaults agree.
        or _reference_advantages.__kwdefaults__ != dict(
            gamma=1.0, combat_lambda=0.95, macro_lambda=0.95
        )
        or any(type(a) is not np.ndarray or a.ndim != 1 or a.shape != rewards.shape for a in args)
        or len(rewards) < 4096
        or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in floats)
        or any(a.dtype != np.bool_ for a in flags)
        or not cuts[-1]
        or (terminal & ~cuts).any()
        or ((next_combat[:-1] != combat[1:]) & ~cuts[:-1]).any()
    ):
        return _reference_advantages(*args, **parameters)

    # Vector operations can encounter numerical faults in a different order.
    # Let the scalar clocks report them under the caller's original NumPy policy.
    try:
        with np.errstate(all="raise"):
            result = _packed_advantages(*args)
    except FloatingPointError:
        result = None
    if result is None:
        return _reference_advantages(*args)
    return result


def _packed_advantages(rewards, values, next_values, terminal, cuts, combat, next_combat,
                       macro_values, next_macro_values):
    # A trajectory can start in combat. Every macro decision starts a new
    # interval, including consecutive macros with no intervening combat.
    macro = np.flatnonzero(~combat)
    boundaries = ~combat
    boundaries[0] = True
    boundaries[1:] |= cuts[:-1]
    start = np.flatnonzero(boundaries)
    stop = np.r_[start[1:], len(rewards)]
    has_macro = ~combat[start]
    lengths = stop - start - has_macro
    ends = np.searchsorted(macro, np.flatnonzero(cuts), side="right")
    counts = np.diff(ends, prepend=0)
    # Avoid scanning many inactive intervals for one unusually long trace.
    if max(lengths.max(), counts.max()) > min(len(rewards) // 32, 2048):
        return None

    last = stop - 1
    bootstrap = np.where(terminal[last], 0, next_macro_values[last])
    before_macro = ~cuts[last]
    bootstrap[before_macro] = macro_values[stop[before_macro]]

    # Gamma is one. Preserve the reference's float32 operation order, even
    # for the first addition to a zero trace and for the reward accumulator.
    decay = np.float32(0.95)
    advantage = np.zeros_like(rewards)
    remaining = np.zeros_like(rewards)
    trace = np.zeros(len(start), np.float32)
    accumulated = np.zeros_like(trace)
    successor = np.where(terminal, 0, np.where(next_combat, next_values, next_macro_values))
    # Avoid evaluating unused combat arithmetic on macro rows.
    delta = np.add(rewards, successor, out=successor, where=combat)
    np.subtract(delta, values, out=delta, where=combat)
    for distance in range(lengths.max()):
        k = np.flatnonzero(lengths > distance)
        t = stop[k] - 1 - distance
        trace[k] = delta[t] + decay * trace[k]
        advantage[t] = trace[k]
        accumulated[k] += rewards[t]
        remaining[t] = accumulated[k] + bootstrap[k]

    # Macro traces cross combat intervals but reset at every trajectory cut.
    delta = rewards[macro] + accumulated[has_macro] + bootstrap[has_macro] - values[macro]
    trace = np.zeros(len(ends), np.float32)
    for distance in range(counts.max()):
        k = np.flatnonzero(counts > distance)
        i = ends[k] - 1 - distance
        trace[k] = delta[i] + decay * trace[k]
        advantage[macro[i]] = trace[k]
    return advantage, remaining


@torch.no_grad()
def target_pass(model, batch, dense=None, *, temperature=1.0):
    """Selected start log probabilities and both current learner bootstraps."""
    policy, (z, c) = model(batch, dense)
    logits = policy.logits if temperature == 1.0 else policy.logits / temperature
    chosen = logits.log_softmax(1).gather(1, batch.choices[:, None]).squeeze(1)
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
    start_logp, v, c = predictions.cpu().numpy().T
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
    arrays = np.stack(
        (standardize(advantage, combat[:n]), v[:n] + advantage, remaining, start_logp[:n], v[:n]),
        1,
    )
    result = torch.cat((behavior[:, None], torch.from_numpy(arrays).to(predictions.device)), 1)
    iw = (result[:, 4] - result[:, 0]).double().exp()
    if not (
        torch.isfinite(predictions).all()
        & torch.isfinite(result).all()
        & (result[:, 0] <= 1e-5).all()
        & (result[:, 4] <= 1e-5).all()
        & torch.isfinite(iw).all()
        & (iw > 0).all()
    ):
        raise ValueError("Nonfinite target pass or invalid importance weights")
    return result


def importance_stats(start_logp, behavior, macro):
    """Pre-step importance weight distribution, tails and relative ESS per domain."""
    w = (start_logp.double() - behavior.double()).exp()
    if not (torch.isfinite(w).all() and (w > 0).all()):
        raise ValueError("Invalid importance weights")
    result = {}
    for name, mask in (("all", None), ("combat", ~macro), ("macro", macro)):
        sub = w if mask is None else w[mask]
        if not len(sub):
            result[name] = None
            continue
        mean = sub.mean()
        ess = (mean * mean / sub.square().mean()).item()
        result[name] = dict(
            count=int(len(sub)),
            mean=mean.item(),
            p99=torch.quantile(sub, 0.99).item(),
            max=sub.max().item(),
            ess=ess,
            outside_20pct=float(((sub - 1).abs() > 0.2).double().mean().item()),
        )
    return result


def ppo_loss(
    critic, logits, distributions, macro, choices, labels, diagnostics=None, warmup=False, *,
    temperature=1.0, parts=None, entropy_bonus=True
):
    if labels.size(1) == 6:
        behavior, adv, returns, remaining, start_logp, start_v = labels.unbind(1)
    elif labels.size(1) == 4:
        behavior, adv, returns, remaining = labels.unbind(1)
        start_logp, start_v = behavior, returns
    else:
        raise ValueError("Unexpected target columns")
    scaled = logits if temperature == 1.0 else logits / temperature
    logs = scaled.log_softmax(1)
    chosen = logs.gather(1, choices[:, None]).squeeze(1)
    entropy = -(logs.exp() * logs.masked_fill(scaled.isneginf(), 0)).sum(1)
    # Hilton, Cobbe & Schulman (NeurIPS 2022): proximal ratio centered at frozen start_logp,
    # importance weight applied to the full clipped surrogate after advantage standardization.
    log_ratio = chosen - start_logp
    ratio = log_ratio.exp()
    weight = (start_logp - behavior).exp()
    w_adv = weight * adv
    if diagnostics is not None:
        with torch.no_grad():
            choice = (logits.isfinite().sum(1) > 1).double()
            delta = (chosen - behavior).double()
            drift = log_ratio.double()
            w64 = (start_logp - behavior).double().exp()
            behavior_kl = delta.expm1() - delta
            large = drift > 1
            small = drift.masked_fill(large, 0)
            start_kl = torch.where(
                large, delta.exp() - w64 * (1 + drift), w64 * (small.expm1() - small)
            )
            prox_clipped = ((ratio - 1).abs() > 0.2).double()
            beh_clipped = ((delta.exp() - 1).abs() > 0.2).double()
            value_drift = (critic.expectation(distributions[0]).detach() - start_v).abs().double()
            values = torch.stack(
                (
                    torch.ones_like(choice),
                    choice,
                    entropy.double() * choice,
                    start_kl * choice,
                    behavior_kl * choice,
                    prox_clipped * choice,
                    beh_clipped * choice,
                    value_drift,
                ),
                1,
            )
            total = values.sum(0)
            domain = (values * macro[:, None].double()).sum(0)
            diagnostics.append(torch.stack((total, total - domain, domain)))
    surrogate = torch.minimum(ratio * w_adv, ratio.clamp(0.8, 1.2) * w_adv)
    bonus = (torch.where(macro, 0.05, 0.01) if entropy_bonus else 0.0) * entropy
    if parts is not None:
        parts.extend((-surrogate, -bonus))
    y = critic.labels(torch.cat((returns, remaining)))
    main, cont = (-(y * torch.cat(distributions).log_softmax(1)).sum(1)).chunk(2)
    if warmup:
        return WEIGHT * (main + cont.masked_fill(macro, 0)), ratio
    loss = (
        WEIGHT * (main + cont.masked_fill(macro, 0))
        - surrogate
        - bonus
    )
    return loss, ratio


def aux_scale(labels):
    counts = labels[:, ::2].sum(0)
    return torch.where(counts > 0, len(labels) / counts.clamp_min(1), 0)


def untimed(name):
    return nullcontext()


class Learner:
    """One controller clock per completed update, one clip per effective batch."""

    def __init__(
        self, model, *, seed=15, optimizer="adam", normuon_lr=5e-5, kickstart=False, temperature=1.0
    ):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid temperature")
        self.model = model
        self.temperature = float(temperature)
        self.probe_params = tuple(
            getattr(model.actor, "trunk", model.actor).final_norm.parameters()
        )
        self._bf16_layers = tuple(
            m for m in model.modules() if getattr(m, "bf16", False) and hasattr(m, "weight")
        )
        self.controller = AuxController(seed)
        self.kind = optimizer
        self.kickstart = kickstart
        self.anchor = None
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
        self._set_rates()

    def _set_rates(self):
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
        anchor = self.anchor if not self.warming else None
        if anchor is not None:
            anchor.begin_step(batches)
        bf16_cached = []
        for layer in self._bf16_layers:
            if layer.weight.is_cuda:
                layer._bf16_w = layer.weight.detach().bfloat16()
                bf16_cached.append(layer)
        try:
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
                    parts = [] if anchor is not None and anchor.probing else None
                    ppo, ratio = ppo_loss(
                        self.model.critic,
                        policy.logits,
                        distributions,
                        batch.public.macro,
                        batch.choices,
                        batch.targets,
                        self.diagnostics,
                        self.warming,
                        temperature=self.temperature, parts=parts,
                        entropy_bonus=getattr(getattr(self, "fading", None), "entropy_bonus", True),
                    )
                    tasks = () if self.warming else self.model.auxiliary(policy, batch, scale)
                with timer("probes"):
                    loss = (
                        ppo if self.warming else self.controller.combine(ppo, tasks, self.probe_params)
                    )
                    self.losses.append(loss.detach().mean())
                    ok = loss.isfinite().all() & ratio.isfinite().all() & batch.targets.isfinite().all()
                    for t in tasks:
                        ok = ok & t.isfinite().all()
                    checks.append(ok)
                with timer("backward"):
                    objective = loss.sum() / len(labels)
                    if anchor is not None:
                        objective = anchor.add(objective, batch, policy.logits, parts, len(labels))
                    objective.backward()
                    del objective, parts
                del dense, policy, distributions, loss, ppo, tasks, ratio
        finally:
            for layer in bf16_cached:
                layer._bf16_w = None
        with timer("adam"):
            if not torch.stack(checks).all():
                raise ValueError("Nonfinite loss, ratio or labels")
            if anchor is not None:
                anchor.end_step(self)
                if anchor.calibration:
                    return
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
        for prefix, (
            rows,
            choices,
            ent,
            start_kl,
            beh_kl,
            prox_clip,
            beh_clip,
            v_drift,
        ) in zip(
            ("", "combat_", "macro_"), torch.stack(self.diagnostics).sum(0).tolist(), strict=True
        ):
            for key, value in (
                ("entropy", ent),
                ("approximate_kl", start_kl),
                ("sampled_start_kl", start_kl),
                ("sampled_behavior_kl", beh_kl),
                ("clip_fraction", prox_clip),
                ("behavior_clip_fraction", beh_clip),
            ):
                result[prefix + key] = value / choices if choices else None
            result[prefix + "value_drift"] = v_drift / rows if rows else None
        return result

    def end_update(self):
        if self.warming:
            self.warmed += 1
            return dict(aux_microbatches=0)
        return self.controller.end_update()


class ScratchLearner(Learner):
    """SCRATCH-01 uses constant rates for both groups, including the first update."""

    LR = 2e-4
    shuffle_chunk = 8

    def __init__(self, model, *, seed=9, effective_rows=4096, practice_lanes=0):
        if effective_rows not in (4096, 8192) or practice_lanes not in (0, 6):
            raise ValueError("Invalid scratch configuration")
        super().__init__(model, seed=seed, optimizer="normuon", normuon_lr=self.LR)
        self.effective_rows = effective_rows
        self.practice_lanes = practice_lanes
        self.ema5m = {
            k: v.clone() for k, v in model.state_dict().items() if not k.startswith("aux_heads.")
        }
        self._set_rates()

    def _set_rates(self):
        for group in self.optimizer.param_groups:
            group["lr"] = self.LR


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
    temperature: float = 1.0

    @classmethod
    @torch.no_grad()
    def freeze(cls, public, commands, versions, counts, behavior, model, *, temperature=1.0):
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
        logits = model.policy(public).logits
        start = (logits if temperature == 1.0 else logits / temperature).log_softmax(1)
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
            float(temperature),
        )

    @torch.no_grad()
    def score(self, model, *, at_start=False):
        if not sum(self.counts):
            raise ValueError("Empty fixed panel")
        if at_start:
            now = self.start
        else:
            logits = model.policy(self.public).logits
            now = (logits if self.temperature == 1.0 else logits / self.temperature).log_softmax(1)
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
        p_beh = self.behavior.exp()
        p_str = self.start.exp()
        p_now = now.exp()
        tv_bs = 0.5 * (p_beh - p_str).abs().sum(1)
        tv_sn = 0.5 * (p_str - p_now).abs().sum(1)
        tv_bn = 0.5 * (p_beh - p_now).abs().sum(1)
        retraced = 0.5 * (tv_bs + tv_sn - tv_bn)
        total_n = sum(self.counts)
        for key, vec in (
            ("tv_behavior", tv_bn),
            ("tv_start", tv_sn),
            ("retraced_tv", retraced),
        ):
            means = [
                vec[self.public.macro == bool(i)].mean().item() if n else None
                for i, n in enumerate(self.counts)
            ]
            overall = sum((v or 0.0) * n for v, n in zip(means, self.counts, strict=True)) / total_n
            result[key] = dict(combat=means[0], macro=means[1], combined=overall)
        shares = []
        num_all = den_all = 0.0
        for i, n in enumerate(self.counts):
            if not n:
                shares.append(None)
                continue
            mask = self.public.macro == bool(i)
            num = retraced[mask].mean().item() * n
            den = tv_bs[mask].mean().item() * n
            num_all += num
            den_all += den
            shares.append(num / den if den > 1e-12 else None)
        result["retraced_share"] = dict(
            combat=shares[0],
            macro=shares[1],
            combined=num_all / den_all if den_all > 1e-12 else None,
        )
        return result
