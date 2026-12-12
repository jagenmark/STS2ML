"""Measure actor/learner disagreement on the chosen actions before PPO steps.

Takes detached predictions only. The standalone audit estimates the sampling
error of observing one random minibatch before any optimization on a rollout.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from critic_signal import coefficients, relative_part
from policy_pilot import MAIN

SEED, SAMPLES, SIZE = 21618, 512, 1024
VERSIONS = (21119, 21160, 21292, 21503)


def measure(old, now, advantage, combat, multi, gap=None, *, ratio=None):
    """Report the sampled KL estimator and clipping on non-forced decisions."""
    if (old.ndim != 1 or not old.size or any(x.shape != old.shape for x in (now, advantage, combat, multi))
            or combat.dtype != bool or multi.dtype != bool
            or not all(np.isfinite(x).all() for x in (old, now, advantage))
            or gap is not None and (gap.shape != old.shape or not np.isfinite(gap).all())):
        raise ValueError("Invalid sampled actions")
    delta = now.astype(np.float32, copy=False) - old.astype(np.float32, copy=False)
    if ratio is None:
        ratio = np.exp(delta)
    if (ratio.shape != old.shape or not np.isfinite(ratio).all() or np.any(ratio < 0)
            or not np.allclose(ratio, np.exp(delta), rtol=2e-6, atol=1e-8)):
        raise ValueError("Invalid PPO ratios")
    kl = np.expm1(delta) - delta
    outside = (ratio < .8) | (ratio > 1.2)
    _, muted = coefficients(ratio, advantage)
    out = {}
    for domain, mask in (("combat", combat), ("macro", ~combat)):
        take = multi & mask
        count = int(take.sum())
        stats = dict(rows=int(mask.sum()), decisions=count)
        if gap is not None and mask.any():
            shift = gap[mask].astype(float)
            stats.update(value_shift=float(shift.mean()), value_rms=float(np.mean(shift**2)**.5))
        if count:
            stats.update(sampled_kl=float(kl[take].mean(dtype=float)),
                         outside=float(outside[take].mean()), muted=float(muted[take].mean()),
                         muted_magnitude=relative_part(advantage[take], muted[take]))
        out[domain] = stats
    return out


def exposure(trace, fields, multi, order):
    """Pool actual pre-step scores in optimization order, with fresh row indices."""
    n = len(fields["old"])
    if (len(order) % 2 or not len(order) or order.ndim != 2 or multi.shape != (n,)
            or any(t.shape != (*order.shape, 2) for t in trace.values())
            or not all(np.array_equal(np.sort(ix.ravel()), np.arange(n)) for ix in np.split(order, 2))):
        raise ValueError("Expected two complete epochs")
    split = len(order)//2
    groups = {"first": slice(0, 1), "epoch1": slice(0, split), "epoch2": slice(split, None)}
    result = {}
    for group, sl in groups.items():
        ix = order[sl].ravel()
        result[group] = {}
        for arm, array in trace.items():
            lp, ratio = array[sl].reshape(-1, 2).T
            result[group][arm] = measure(fields["old"][ix], lp, fields["advantage"][ix],
                                         fields["combat"][ix], multi[ix], ratio=ratio)
    return result


def precision(inputs, rng, samples=SAMPLES, size=SIZE):
    """A fixed-population sampling study, without resampling the games."""
    full = measure(*inputs)
    if samples < 2 or not 1 <= size <= len(inputs[0]):
        raise ValueError("Invalid sampling design")
    observed = []
    for _ in range(samples):
        ix = rng.choice(len(inputs[0]), size, replace=False)
        observed.append(measure(*(x[ix] for x in inputs)))
    estimates = {}
    for domain, target in full.items():
        valid = [item[domain] for item in observed if item[domain]["decisions"]]
        if not valid:
            raise ValueError("No non-forced decisions for a domain")
        results = dict(valid=len(valid), decisions90=np.quantile(
            [x["decisions"] for x in valid], [.05, .95]).tolist())
        for k in ("sampled_kl", "outside", "muted", "muted_magnitude", "value_shift", "value_rms"):
            if k not in target:
                continue
            values = [x[k] for x in valid if x[k] is not None]
            if not values:
                results[k] = None
                continue
            err = np.asarray(values)-target[k]
            results[k] = dict(n=len(err), bias=float(err.mean()), abs_error95=float(np.quantile(abs(err), .95)))
        estimates[domain] = results
    return dict(full=full, samples=estimates)


def capture(path, behavior):
    from critic_targets import report, targets

    receipt = report(path)
    if receipt["config"]["behavior"] != behavior:
        raise ValueError("Unexpected capture version")
    with np.load(path/"shadow.npz", allow_pickle=False) as archive:
        d = dict(archive)
    # This array is in lane order. Use the same order for every field. The
    # uniform random subset has the same law as the first shuffled minibatch.
    values, macro = [np.column_stack((d[key], d[nxt][:, -1])) for key, nxt in
                     (("value", "next_v"), ("macro_v", "next_macro_v"))]
    adv = targets(values, macro, d)["standardized"]
    args = (d["logp"], d["current"][:, :-1, 2], adv, d["combat"], d["multi"],
            d["current"][:, :-1, 0] - d["value"])
    rng = np.random.default_rng([SEED, behavior])
    return dict(arrays=receipt["capture"]["arrays"], **precision([a.ravel() for a in args], rng))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("lab", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix != ".json" or args.out.exists() or args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a new private report file")
    results = {v: capture(args.lab/f"targets-{v}", v) for v in VERSIONS}
    data = dict(seed=SEED, samples=SAMPLES, size=SIZE, captures=results)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(json.dumps(data, indent=2, allow_nan=False)+"\n")
