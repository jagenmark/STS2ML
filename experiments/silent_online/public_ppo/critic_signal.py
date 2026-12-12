"""Trace pre-update signal changes in the two REG-02 CPU captures.

No host, policy forward pass, proposal sampling or optimizer step is needed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from critic_targets import VERSIONS, WIDTH, mse, paired_errors, projection, report, targets, variants
from policy_pilot import MAIN, digest
from schema10_credit import split_advantages, standardize


def target_sources(d, width=WIDTH):
    """Split the linear target difference by the state which supplied a bootstrap.

    Use zero rewards and actual terminal/rollout boundaries. A state's own
    estimate cancels in its return target, so the first state after a reset
    can have zero value. Its predecessors cannot use it either.
    """
    live = ~d["done"]
    next_v = d["next_v"] - live * d["current"][:, 1:, 0]
    next_macro = d["next_macro_v"] - live * d["current"][:, 1:, 1]
    if np.any(next_v[~live]) or np.any(next_macro[~live]):
        raise ValueError("Unexpected terminal bootstrap")
    cut = d["cut"]
    groups = {
        "combat": live & ~cut & d["next_combat"],
        "macro": live & ~cut & ~d["next_combat"],
        "boundary": live & cut,
    }
    inputs = dict(d, reward=np.zeros_like(d["reward"]))
    result = {}
    for key, take in groups.items():
        v, m = (np.pad(np.where(take, x, 0.), ((0, 0), (1, 0))) for x in (next_v, next_macro))
        delta = targets(v, m, inputs, width)
        result[key] = {k: delta[k] for k in ("target", "continuation")}
    return result


def trace(gap, delta, parts):
    """Reject missing paths even when errors would cancel in an aggregate."""
    total = sum(v.astype(float) for v in parts.values())
    error = float(np.max(np.abs(total - delta)))
    if not np.isfinite(error) or error > 2e-5:
        raise ValueError(f"Target decomposition does not reproduce the observed change ({error})")
    return dict(max_error=error, total=projection(gap, delta),
                projections={k: projection(gap, part) for k, part in parts.items()})


def coefficients(ratio, advantage):
    """Derivative of the PPO surrogate *objective* w.r.t. chosen log probability."""
    # At the two exact boundaries the clamp derivative is still 1 in PyTorch.
    clipped = ((advantage > 0) & (ratio > 1.2)) | ((advantage < 0) & (ratio < .8))
    return np.where(clipped, 0., ratio * advantage), clipped


def relative_part(weights, take):
    total = float(np.sum(np.abs(weights), dtype=float))
    return float(np.sum(np.abs(weights[take]), dtype=float)) / total if total else None


def policy_signal(logp, current_logp, advantages):
    """Use one fixed likelihood ratio for every counterfactual advantage vector."""
    ref = advantages["behavior"]
    if not ref.size or ref.ndim != 1 or any(
        x.shape != ref.shape or not np.isfinite(x).all()
        for x in (logp, current_logp, *advantages.values())
    ):
        raise ValueError("Expected finite aligned vectors for multi-action decisions")
    # The trainer casts old log probabilities to FP32 before subtraction.
    ratio = np.exp(current_logp.astype(np.float32) - logp.astype(np.float32))
    if not np.isfinite(ratio).all():
        raise ValueError("Nonfinite likelihood ratio")
    base, clipped = coefficients(ratio, ref)
    base = base.astype(float)
    norm = np.linalg.norm(base)
    results = {}
    for label, advantage in advantages.items():
        flip = (ref > 0) != (advantage > 0)
        coef, muted = coefficients(ratio, advantage)
        coef = coef.astype(float)
        den = norm * np.linalg.norm(coef)
        results[label] = dict(
            sign_changes=int(flip.sum()), original_magnitude_flipped=relative_part(ref, flip),
            clipped=int(muted.sum()), own_magnitude_clipped=relative_part(advantage, muted),
            coefficient_cosine=float(base @ coef / den) if den else None,
            relative_coefficient_change=float(np.linalg.norm(coef-base)/norm) if norm else None,
        )
    return dict(choices=len(ref), outside=int(((ratio < .8) | (ratio > 1.2)).sum()),
                clipped_positive=int((clipped & (ref > 0)).sum()),
                clipped_negative=int((clipped & (ref < 0)).sum()), alternatives=results)


def after_combat(d):
    """First in-batch macro state after a combat action within a rollout."""
    take = np.zeros_like(d["combat"])
    take[:, 1:] = d["combat"][:, :-1] & ~d["cut"][:, :-1] & ~d["combat"][:, 1:]
    return take


def refresh_rows(d, take, values, width=WIDTH):
    """Replace selected value estimates. Do not fetch successors outside the batch."""
    if take.shape != d["combat"].shape or take.dtype != bool or values.shape != (take.sum(), 2):
        raise ValueError("Expected one pair of estimates per selected board")
    if not np.isfinite(values).all() or not np.array_equal(values[~d["combat"][take], 0],
                                                        values[~d["combat"][take], 1]):
        raise ValueError("Invalid or inconsistent estimates outside combat")
    if take.shape[1] % width or not d["cut"][:, width-1::width].all():
        raise ValueError("Expected complete rollout blocks")
    changed = {}
    links = take[:, 1:] & ~d["cut"][:, :-1]
    for j, (now, after) in enumerate((("value", "next_v"), ("macro_v", "next_macro_v"))):
        changed[now], changed[after] = d[now].copy(), d[after].copy()
        changed[now][take] = values[:, j]
        changed[after][:, :-1][links] = changed[now][:, 1:][links]
    columns = ("reward", "value", "next_v", "done", "cut", "combat", "next_combat", "macro_v", "next_macro_v")
    arrays = [(changed[k] if k in changed else d[k]) for k in columns]
    adv, aux = (np.empty(take.shape, dtype=np.float32) for _ in range(2))
    for lane in range(take.shape[0]):
        for start in range(0, take.shape[1], width):
            here = lane, slice(start, start+width)
            adv[here], aux[here] = split_advantages(*(z[here] for z in arrays), gamma=1., lam=.95)
    return dict(target=changed["value"].astype(np.float32) + adv, continuation=aux,
                standardized=standardize(adv, d["combat"]))


def analyze(d, width=WIDTH):
    modes = variants(d, width)
    b, c = modes["behavior"], modes["current"]
    pieces = target_sources(d, width)
    exits = after_combat(d)
    macro = ~d["combat"]
    for name, take, model in (("after_combat", exits, "current"), ("after_combat_ema", exits, "ema"),
                              ("all_macro", macro, "current")):
        modes[name] = refresh_rows(d, take, d[model][:, :-1, :2][take], width)
    results = {}
    for name in ("combat", "macro", "continuation"):
        take = ~d["combat"] if name == "macro" else d["combat"]
        v, y = ("macro", "continuation") if name == "continuation" else ("value", "target")
        gap = (b[v] - c[v])[take].astype(float)
        delta = b[y][take].astype(float) - c[y][take]
        domain = trace(gap, delta, {k: p[y][take] for k, p in pieces.items()})
        actual = d["actual"][take]
        domain["selective"] = {}
        for key in ("after_combat", "after_combat_ema", "all_macro"):
            alternative = modes[key][y][take]
            diff = b[y][take].astype(float) - alternative
            domain["selective"][key] = dict(
                rows=int((macro if key == "all_macro" else exits).sum()),
                projection=projection(gap, diff),
                pre_fit_mse=mse(c[v][take] - alternative),
                target_return_mse=mse(alternative - actual),
                target_vs_behavior=paired_errors(d["seed"][take], b[y][take], alternative, actual))
        if name != "macro":
            # Only the first non-combat state after a fight can supply this
            # component. Neither alternative can reprice an unseen successor.
            if not np.array_equal(modes["after_combat"][y][take], modes["all_macro"][y][take]):
                raise ValueError("Later macro data changed a combat target")
        if name != "continuation":
            multi = take & d["multi"]
            domain["policy"] = policy_signal(
                d["logp"][multi], d["current"][:, :-1, 2][multi],
                {k: p["standardized"][multi] for k, p in modes.items()})
        results[name] = domain
    return results


def paired(folders):
    results = {}
    baseline = None
    samples = []
    for version, path in zip(VERSIONS, folders, strict=True):
        prior = report(path)  # includes capture checksums and parameter validation
        cfg = prior["config"]
        protocol = {k: v for k, v in cfg.items() if k not in ("behavior", "hashes")}
        if cfg["behavior"] != version or (baseline is not None and protocol != baseline):
            raise ValueError("Different protocols or incorrect order of checkpoint pairs")
        baseline = protocol
        with np.load(path / "shadow.npz", allow_pickle=False) as data:
            d = dict(data)
        samples.append(set(d["seed"].flat))
        details = analyze(d)
        for tag, domain in details.items():
            total = domain["total"]
            if total is None or abs(total - prior[tag]["projection"]) > 1e-6:
                raise ValueError("Projection mismatch")
        results[str(version)] = dict(capture=prior["capture"], **details)
    return dict(analysis=digest(Path(__file__)), overlapping_seeds=len(samples[0] & samples[1]), pairs=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs=2)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix != ".json" or args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a new report path outside the training folder")
    result = paired(args.folders)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(encoded + "\n")
