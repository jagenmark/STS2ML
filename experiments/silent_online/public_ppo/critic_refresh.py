"""Can a small, independent sample approximate refreshing the entire PPO critic?

This is a read-only REG-02 analysis. Predictions for a lane use a fit from
the other lane. The unobserved model scores are only used when evaluating
the approximation against the full reference. No outcomes enter the fit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from critic_signal import policy_signal, refresh_rows
from critic_targets import (HOLDOUT, TRAIN_SEEDS, VERSIONS, WIDTH, mse, paired_errors,
                            projection, report, targets, variants)
from policy_pilot import MAIN, digest

SAMPLE_SEED = 20261212
COMBAT = 96
MACRO = 32
STRIDE = 32


def sample(combat, seeds, n_combat=COMBAT, n_macro=MACRO):
    """Choose one set of indices for both read-only reference models."""
    if (combat.ndim != 2 or combat.shape != seeds.shape or len(combat) != 2 or combat.dtype != bool
            or set(seeds[0]) & set(seeds[1]) or min(n_combat, n_macro) < 2):
        raise ValueError("Require two separate lanes with disjoint game seeds")
    rng = np.random.default_rng(SAMPLE_SEED)
    indices = []
    for lane in combat:
        chosen = []
        for mask, size in ((lane, n_combat), (~lane, n_macro)):
            rows = np.flatnonzero(mask)
            if len(rows) < size:
                raise ValueError("Insufficient states for stratified sampling")
            chosen.append(rng.choice(rows, size=size, replace=False))
        indices.append(np.concatenate(chosen))
    return np.array(indices)


def fit(x, y, affine):
    """Least squares for the change in one scalar prediction."""
    if len(x) < 2 or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite paired scores")
    x, y = x.astype(float), y.astype(float)
    centered = x - x.mean()
    square = float(centered @ centered)
    slope = float(centered @ (y-x)) / square if affine and square > len(x)*1e-10 else 0.
    return (float((y-x).mean() - slope*x.mean()), 1. + slope)


def inputs(d):
    """Include the actor's final successors without requesting new model scores."""
    values = np.column_stack((d["value"], d["next_v"][:, -1]))
    macro = np.column_stack((d["macro_v"], d["next_macro_v"][:, -1]))
    combat = np.column_stack((d["combat"], d["next_combat"][:, -1]))
    if (not np.isfinite(values).all() or not np.isfinite(macro).all() or
            not np.array_equal(values[~combat], macro[~combat])):
        raise ValueError("Invalid actor estimates")
    return values, macro, combat


def correct(actor, selected, new_scores, *, affine):
    """Accept only the sampled scores. Fit and apply on separate lanes."""
    values, macro, combat = actor
    if (len(combat) != 2 or values.shape != combat.shape or macro.shape != combat.shape
            or len(selected) != 2 or len(new_scores) != 2 or any(
                ix.ndim != 1 or ix.dtype.kind not in "iu" or scores.shape != (len(ix), 2)
                or np.any(ix < 0) or np.any(ix >= combat.shape[1]-1) or len(set(ix)) != len(ix)
                for ix, scores in zip(selected, new_scores, strict=True))):
        raise ValueError("Bad sample or duplicate indices")
    out = [np.empty_like(values, dtype=float), np.empty_like(macro, dtype=float)]
    fits = []
    for dest in (0, 1):
        src = 1-dest
        take = selected[src]
        fit_info = {}
        for tag, is_combat, j in (("macro", False, 0), ("combat", True, 0), ("continuation", True, 1)):
            mask = combat[src, take] == is_combat
            ref = new_scores[src][mask, j]
            if not is_combat and not np.array_equal(ref, new_scores[src][mask, 1]):
                raise ValueError("Inconsistent non-combat reference values")
            original = (values, macro)[j]
            offset, slope = fit(original[src, take[mask]], ref, affine)
            fit_info[tag] = dict(offset=offset, slope=slope)
            apply = combat[dest] == is_combat
            out[j][dest, apply] = offset + slope * original[dest, apply]
        out[1][dest, ~combat[dest]] = out[0][dest, ~combat[dest]]
        fits.append(fit_info)
    return out, fits


def refresh_mask(combat, cut, stride=STRIDE):
    """Score at every new run, block or decision domain and then every stride."""
    if (stride <= 0 or int(stride) != stride or combat.shape != cut.shape or combat.ndim != 2
            or cut.dtype != bool or combat.dtype != bool):
        raise ValueError("Invalid masks or stride")
    start = np.ones_like(combat)
    start[:, 1:] = cut[:, :-1] | (combat[:, 1:] != combat[:, :-1])
    index = np.arange(combat.shape[1])[None, :]
    since = index - np.maximum.accumulate(np.where(start, index, 0), axis=1)
    return since % stride == 0


def carry(values, mask, scores):
    """Apply the most recent measured change. Read no future scores."""
    if (values.shape != (*mask.shape, 2) or not mask[:, 0].all() or mask.dtype != bool
            or scores.shape != (mask.sum(), 2) or not np.isfinite(scores).all()):
        raise ValueError("Missing or invalid refresh scores")
    positions = np.cumsum(mask, axis=1) - 1
    counts = mask.sum(axis=1)
    positions += (counts.cumsum() - counts)[:, None]
    return values + (scores-values[mask])[positions]


def matched(d, actor, model, width):
    """Compare local changes with a batch fit at the exact same scored states.

    Both approximations leave out-of-batch successors at the original scores.
    """
    mask = refresh_mask(d["combat"], d["cut"])
    indices = [np.flatnonzero(row) for row in mask]
    scores = [d[model][lane, ix, :2] for lane, ix in enumerate(indices)]
    old = np.stack([x[:, :-1] for x in actor[:2]], axis=-1).astype(float)
    local = carry(old, mask, np.concatenate(scores))
    fitted, info = correct(actor, indices, scores, affine=True)
    batch = np.stack([x[:, :-1] for x in fitted], axis=-1)
    result = {}
    for key, estimates in (("local", local), ("matched_affine", batch)):
        mode = refresh_rows(d, np.ones_like(mask), estimates.reshape(-1, 2), width)
        mode.update(value=estimates[:, :, 0], macro=estimates[:, :, 1])
        result[key] = mode
    return result, info


def difference(old, estimate, reference):
    """Remaining RMS distance as a fraction of the actor-reference distance."""
    gap = old.astype(float)-reference
    residual = estimate.astype(float)-reference
    scale = mse(gap)**.5
    error = mse(residual)**.5
    return dict(baseline_rms=scale, residual_rms=error,
                fraction=error/scale if scale else None,
                remaining_projection=projection(gap, residual))


def evaluate(d, selected, model, base, ref, width=WIDTH, *, local_trial=False):
    actor = inputs(d)
    picked = d[model][np.arange(2)[:, None], selected, :2]
    modes = dict(behavior=base, full=ref)
    fits = {}
    for key in ("offset", "affine"):
        (v, m), fits[key] = correct(actor, selected, picked, affine=key == "affine")
        modes[key] = targets(v, m, d, width)
    if local_trial:
        extra, fits["matched_affine"] = matched(d, actor, model, width)
        modes.update(extra)
    candidates = [k for k in modes if k not in ("behavior", "full")]
    results = {}
    for tag in ("combat", "macro", "continuation"):
        take = ~d["combat"] if tag == "macro" else d["combat"]
        v, y = ("macro", "continuation") if tag == "continuation" else ("value", "target")
        data = {}
        old, oracle = base[y][take], ref[y][take]
        truth = d["actual"][take]
        data.update(behavior_return_mse=mse(old-truth), full_return_mse=mse(oracle-truth))
        for key in candidates:
            mode = modes[key]
            candidate = mode[y][take]
            data[key] = dict(
                estimate=difference(base[v][take], mode[v][take], ref[v][take]),
                target=difference(old, candidate, oracle),
                target_return_mse=mse(candidate-truth),
                target_vs_behavior=paired_errors(d["seed"][take], old, candidate, truth))
        if tag != "continuation":
            multi = take & d["multi"]
            data["policy"] = policy_signal(
                d["logp"][multi], d["current"][:, :-1, 2][multi],
                {k: mode["standardized"][multi] for k, mode in modes.items()})
            for key in candidates:
                estimate, full = modes[key]["standardized"][multi], ref["standardized"][multi]
                data[key]["sign_disagreement_with_full"] = int(((estimate > 0) != (full > 0)).sum())
                data[key]["advantage"] = difference(base["standardized"][multi], estimate, full)
        results[tag] = data
    return dict(fits_by_destination=fits, **results)


def analyze(d, n_combat=COMBAT, n_macro=MACRO, width=WIDTH, *, local_trial=False):
    selected = sample(d["combat"], d["seed"], n_combat, n_macro)
    full = variants(d, width)
    result = dict(sampled=int(selected.size), sample_hash=hashlib.sha256(
        selected.astype("<i8").tobytes()).hexdigest())
    if local_trial:
        mask = refresh_mask(d["combat"], d["cut"])
        result.update(stride=STRIDE, local_rows=int(mask.sum()), local_combat=int((mask & d["combat"]).sum()),
                      local_hash=hashlib.sha256(mask.tobytes()).hexdigest())
    for model in ("current", "ema"):
        result[model] = evaluate(d, selected, model, full["behavior"], full[model], width, local_trial=local_trial)
    return result


def study(folders):
    if len(folders) not in (2, 3):
        raise ValueError("Need both development captures and optionally the held-out capture")
    versions = (*VERSIONS, HOLDOUT)[:len(folders)]
    results = {}
    known = set()
    baseline = None
    for v, path in zip(versions, folders, strict=True):
        prior = report(path)
        cfg = prior["config"]
        protocol = {k: val for k, val in cfg.items() if k not in ("behavior", "hashes", "code", "train_seed")}
        if cfg["behavior"] != v or (baseline is not None and protocol != baseline):
            raise ValueError("Incompatible captures")
        baseline = protocol
        with np.load(path / "shadow.npz", allow_pickle=False) as arrays:
            d = dict(arrays)
        seeds = set(d["seed"].flat)
        if (v == HOLDOUT and (known & seeds) or
                not all(s.startswith(f"PPO13_{TRAIN_SEEDS[v]}_TRAIN_") for s in seeds)):
            raise ValueError("Wrong seed prefix or reused holdout")
        known.update(seeds)
        results[str(v)] = dict(capture=prior["capture"], steps=prior["steps"], episodes=prior["episodes"],
                               holdout=v == HOLDOUT, **analyze(d, local_trial=True))
    return dict(code=digest(Path(__file__)), sample_seed=SAMPLE_SEED, combat_per_lane=COMBAT,
                macro_per_lane=MACRO, primary="current", metric="affine.target.fraction", pairs=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folders", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix != ".json" or args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a new report path outside the training folder")
    encoded = json.dumps(study(args.folders), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(encoded + "\n")
