"""Full-menu forward KL, effective-batch probes and isolated optimizer calibration."""

from copy import deepcopy
import json
from statistics import mean
from time import perf_counter

import torch

from .overlap_runner import digest
from .normuon import Hybrid

CANDIDATES = (0.03, 0.1, 0.3, 1.0)


def weights(target, macro):
    return (target.isfinite().sum(1) >= 2).float() * (1 + macro.float())


def divergence(logits, target):
    teacher = target.detach().float()
    student = logits.float().log_softmax(-1)
    valid = teacher.isfinite()
    delta = teacher.masked_fill(~valid, 0) - student.masked_fill(~valid, 0)
    return (teacher.exp() * delta).sum(-1)


def regions(actor):
    names = dict(actor.named_parameters())
    return dict(
        blocks=[k for k in names if k.startswith("blocks.")],
        shared=[k for k in names if not k.startswith(("combat.", "macro."))],
        combat=[k for k in names if k.startswith("combat.")],
        macro=[k for k in names if k.startswith("macro.")],
    )


def vector(tensors, keys):
    return torch.cat([tensors[k].reshape(-1) for k in keys])


def cosine(x, y):
    return float(torch.nn.functional.cosine_similarity(x, y, dim=0))


def gradient_report(actor, grads):
    out = {}
    for name, keys in regions(actor).items():
        s, e, a = (vector(g, keys) for g in grads)
        out[name] = dict(
            surrogate=float(s.norm()),
            entropy=float(e.norm()),
            anchor=float(a.norm()),
            ratio=float(a.norm() / s.norm().clamp_min(1e-20)),
            cosine=cosine(a, s),
            entropy_cosine=cosine(e, s),
        )
    return out


class Anchor:
    """Only the first effective batch is probed online. No separate RNG or optimizer step."""

    def __init__(self, learner, beta, calibration=False):
        self.params = dict(learner.model.actor.named_parameters())
        self.beta, self.calibration = beta, calibration
        self.reports, self.sums = [], []
        self.probing = True

    def begin_step(self, batches):
        self.probing = self.calibration or not self.reports
        if self.probing:
            self.grads = [
                {k: torch.zeros_like(p) for k, p in self.params.items()} for _ in range(3)
            ]
        if self.beta or self.calibration:
            self.den = torch.stack([weights(b.anchor, b.public.macro).sum() for b in batches]).sum()
            self.den = self.den.clamp_min(1)

    def add(self, loss, batch, logits, parts, n):
        kl = None
        if self.beta or self.calibration:
            target, macro = batch.anchor, batch.public.macro
            w = weights(target, macro)
            values = divergence(logits, target)
            kl = (values * w).sum() / self.den
            with torch.no_grad():
                masks = torch.stack(((w > 0) & ~macro, (w > 0) & macro))
                self.sums.append(torch.stack((masks.sum(1), (values * masks).sum(1))))
        if self.probing:
            components = [p.sum() / n for p in parts] + [kl]
            for acc, term in zip(self.grads, components, strict=True):
                if term is None:
                    continue
                grads = torch.autograd.grad(
                    term, tuple(self.params.values()), retain_graph=True, allow_unused=True
                )
                for k, g in zip(self.params, grads, strict=True):
                    if g is not None:
                        acc[k].add_(g.detach())
        return loss + self.beta * kl if self.beta else loss

    def end_step(self, learner):
        if self.probing:
            self.reports.append(gradient_report(learner.model.actor, self.grads))
            if not self.calibration:
                del self.grads

    def metrics(self, coverage):
        result = dict(beta=self.beta, gradients=self.reports[0])
        if coverage is not None:
            counts, totals = torch.stack(self.sums).sum(0).tolist()
            for i, name in enumerate(("combat", "macro")):
                if counts[i] != 2 * coverage[name]:
                    raise ValueError("Missing or repeated teacher labels")
                result[name] = dict(kl=totals[i] / counts[i], beta=self.beta)
        return result


@torch.no_grad()
def clone_step(learner, base, extra, beta):
    model = deepcopy(learner.model)
    opt = Hybrid(model, 5e-5)
    opt.load_state_dict(deepcopy(learner.optimizer.state_dict()))
    for name, p in model.named_parameters():
        if name in base:
            p.grad = base[name].clone()
            if name.startswith("actor.") and beta:
                p.grad.add_(extra[name[6:]], alpha=beta)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
    opt.step()
    return {
        k: v.detach() - p.detach()
        for (k, v), p in zip(
            model.actor.named_parameters(), learner.model.actor.parameters(), strict=True
        )
    }


def effects(learner, samples, candidates):
    result = []
    for base, extra in samples:
        ref = clone_step(learner, base, extra, 0)
        row = {}
        for b in candidates:
            changed = clone_step(learner, base, extra, b)
            report = {}
            for name, keys in regions(learner.model.actor).items():
                a, z = vector(ref, keys), vector(changed, keys)
                report[name] = dict(
                    base=float(a.norm()),
                    anchored=float(z.norm()),
                    relative_delta=float((z - a).norm() / a.norm()),
                    cosine=cosine(a, z),
                )
            row[str(b)] = report
        result.append(row)
    return result


def measure(arm, learner, training, group, monitor):
    batches = [training[i * group : (i + 1) * group] for i in range(3)]
    folder = arm.folder
    if arm.mode == "reference":
        learner.step(batches[0])
        torch.save(learner.model.state_dict(), folder / "reference-step.pt")
        return {}
    ref = json.loads((folder / "reference.json").read_bytes())
    import numpy as np

    if ref["rng"] != arm.inputs["rng"]:
        raise ValueError("Behavior RNG changed")
    with np.load(folder / "reference-rows.npz") as a, np.load(folder / "measure-rows.npz") as b:
        for key in ("choice", "reward", "terminal", "macro"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"Behavior changed: {key}")
        diff = np.abs(a["logp"] - b["logp"])
        print(
            "Behavior logp comparison", int(np.count_nonzero(diff)), float(diff.max()), flush=True
        )
    anchor = learner.anchor = Anchor(learner, 0, calibration=True)
    samples = []
    for batch in batches:
        monitor.check()
        learner.step(batch)
        samples.append(
            (
                {
                    k: p.grad.clone()
                    for k, p in learner.model.named_parameters()
                    if p.grad is not None
                },
                anchor.grads[2],
            )
        )
    ratio = mean(r["blocks"]["ratio"] for r in anchor.reports)
    selected = 0.25 / ratio
    if not 0 < selected <= 1:
        raise ValueError(f"Review coefficient range: {selected}")
    candidates = sorted(set((*CANDIDATES, selected)))
    screen = {
        str(b): {
            name: b * mean(r[name]["ratio"] for r in anchor.reports) for name in anchor.reports[0]
        }
        for b in candidates
    }
    changes = effects(learner, samples, candidates)
    # Time otherwise identical optimizer steps in both orders, after device warmup.
    times = {"zero": [], "anchor": []}
    expected = torch.load(folder / "reference-step.pt", map_location="cuda", weights_only=True)
    for i, label in enumerate(("zero", "anchor", "anchor", "zero")):
        from .packed_learner import Learner

        fresh = Learner(
            deepcopy(learner.model), seed=9, optimizer="normuon", kickstart=True, temperature=0.5
        )
        fresh.warmed = 2
        fresh.optimizer.load_state_dict(deepcopy(learner.optimizer.state_dict()))
        fresh.begin_update()
        fresh.anchor = Anchor(fresh, selected if label == "anchor" else 0)
        fresh.anchor.reports.append({})  # Time the ordinary non-probe steps.
        torch.cuda.synchronize()
        start = perf_counter()
        for j, batch in enumerate(batches):
            fresh.step(batch)
            if not i and not j:
                after = {k: v.clone() for k, v in fresh.model.state_dict().items()}
        torch.cuda.synchronize()
        times[label].append((perf_counter() - start) / len(batches))
        del fresh
    error = float(torch.stack([(after[k] - v).abs().max() for k, v in expected.items()]).max())
    if not error < 2e-5:
        raise ValueError(f"Beta zero mismatch {error}")
    return dict(
        beta0=selected,  # Block-only interpolation. The experiment lock selects from the full screen.
        ratios=screen,
        gradients=anchor.reports,
        cloned_steps=changes,
        zero_max_abs=error,
        behavior_exact=bool(diff.max() == 0),
        logp_differences=int(np.count_nonzero(diff)),
        logp_max_abs=float(diff.max()),
        step_seconds=times,
        collect_reference_s=ref["collect_s"],
    )


def panel_v0(folder, fixed, version):
    path = folder / "panel.pt"
    receipt = folder / "panel.sha256"
    if not version and not path.exists():
        with path.open("xb") as f:
            torch.save(fixed, f)
        receipt.write_text(digest(path))
    if digest(path) != receipt.read_text():
        raise ValueError("Changed v0 panel")
    return torch.load(path, weights_only=False, map_location="cuda")


@torch.no_grad()
def drift(model, panel):
    logs = (model.policy(panel.public).logits.float() / panel.temperature).log_softmax(1)
    entropy = -(logs.exp() * logs.masked_fill(~panel.public.legal, 0)).sum(1)
    kl = divergence(logs, panel.start)
    return {
        name: dict(kl=float(kl[mask].mean()), entropy=float(entropy[mask].mean()))
        for name, mask in (("combat", ~panel.public.macro), ("macro", panel.public.macro))
    }
