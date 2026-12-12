"""Decompose changes in action probabilities on the same saved menus.

The first analysis uses completed private critic_update.py reports. The
second evaluates PPO on a probability mixture using frozen chosen-action
scores only. Neither analysis changes any policy or collects new samples.
"""
import argparse
import json
import math
from pathlib import Path


def shared_mass(reference, change, residual):
    """Common magnitude in the same direction, excluding overshoots."""
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in (reference, change, residual)):
        raise ValueError("Invalid total variation")
    h = (reference + change - residual)/2
    if not -1e-12 <= h <= min(reference, change)+1e-12:
        raise ValueError("Distances violate the triangle inequality")
    return max(0., min(reference, change, h))


def decompose(record):
    base = record["initial_policy"]
    n, gap = base["n"], base["tv"]
    if n < 1 or not gap:
        raise ValueError("No baseline gap")
    result = dict(menus=n, gap=gap)
    for tag in ("behavior", "current", "local"):
        start, actor = record[tag]["vs_start"], record[tag]["vs_actor"]
        if start["n"] != n or actor["n"] != n:
            raise ValueError("Different menu counts")
        motion = start["tv"]
        shared = shared_mass(gap, motion, actor["tv"])
        result[tag] = dict(toward_actor=shared, fraction_of_gap=shared/gap,
                           fraction_of_change=shared/motion if motion else None, other=motion-shared)
        if tag != "behavior":
            pair = record["behavior_vs_"+tag]
            if pair["n"] != n:
                raise ValueError("Different menu counts")
            control = record["behavior"]["vs_start"]["tv"]
            same = shared_mass(control, motion, pair["tv"])
            result[tag]["fraction_of_control_change"] = same/control if control else None
    return result


def summarize(report):
    if (len(report["updates"]) != 48 or report["info"]["iterations"] != 48
            or set(report["probes"]) != {"1", "2", "4", "8", "12", "16", "24", "32", "40", "48"}):
        raise ValueError("Expected complete two-epoch update")
    first = report["probes"]["1"]
    for row in report["probes"].values():
        if any(row[k]["initial_policy"] != first[k]["initial_policy"] for k in ("combat", "macro")):
            raise ValueError("Starting distribution changed")
    return {s: {k: decompose(row[k]) for k in ("combat", "macro")} for s, row in report["probes"].items()}


def path_stats(ratio, advantage, seeds):
    """Objective on valid action distributions (1-t) learner + t actor at each fixed state."""
    import numpy as np
    from critic_signal import coefficients

    if (ratio.ndim != 1 or not ratio.size or ratio.shape != advantage.shape or ratio.shape != seeds.shape
            or ratio.dtype.kind != "f"
            or not np.isfinite(ratio).all() or np.any(ratio < 0) or not np.isfinite(advantage).all()):
        raise ValueError("Invalid sampled probabilities or advantages")
    _, muted = coefficients(ratio, advantage)
    low, high = map(float, np.asarray([.8, 1.2], dtype=ratio.dtype))
    r = ratio.astype(float)
    a = advantage.astype(float)
    raw = (1.-r)*a
    clipped = np.where(muted, 0., raw)
    if np.any(raw[muted] >= 0.):
        raise ValueError("Clipping can only mute adverse terms along this path")

    def objective(t):
        mixture = (1.-t)*r+t
        return np.minimum(mixture*a, np.clip(mixture, low, high)*a)

    start = objective(0.)
    gain = objective(1.)-start
    # A muted row becomes linear as soon as the ratio reaches its nearest bound.
    # After that its derivative is negative. The whole path is concave.
    radius = np.where(r[muted] < 1., 1.-low, high-1.)
    turns = 1.-radius/abs(r[muted]-1.)
    order = np.argsort(turns)
    slopes = clipped.sum() + np.cumsum(raw[muted][order])
    if clipped.sum() <= 0.:
        peak = 0.
    elif raw.sum() >= 0.:
        peak = 1.
    else:
        first = min(int(np.searchsorted(-slopes, 0.)), len(order)-1)
        peak = float(turns[order[first]])
    points = (0., .1, .25, .5, .75, 1.)
    curve = [float((objective(t)-start).mean()) for t in points]
    best = float((objective(peak)-start).mean())
    if not np.all(np.diff(np.diff(curve)/np.diff(points)) < 1e-10) or best < max(curve)-1e-9:
        raise ValueError("Invalid objective path")

    labels, index, sizes = np.unique(seeds, return_inverse=True, return_counts=True)
    if len(labels) < 2:
        raise ValueError("At least two independent episode IDs needed for omission check")

    def describe(z):
        omit = (z.sum()-np.bincount(index.ravel(), weights=z))/(len(z)-sizes)
        return dict(mean=float(z.mean()), omit_one=[float(omit.min()), float(omit.max())])

    return dict(decisions=len(r), episodes=len(labels), muted=int(muted.sum()), unclipped=describe(raw),
                clipped=describe(clipped), to_actor=describe(gain), curve=curve,
                peak_at=peak, peak_gain=best, maximum_ratio=float(r.max()),
                relative_ess=float(r.mean()**2/np.mean(r**2)) if r.max() else 0.)


def capture(path, version, reference):
    import numpy as np
    from critic_targets import report, targets

    receipt = report(path)
    if receipt["config"]["behavior"] != version or receipt["capture"]["arrays"] != reference["arrays"]:
        raise ValueError("Different capture than the policy gap audit")
    with np.load(path/"shadow.npz", allow_pickle=False) as archive:
        data = dict(archive)
    value, macro = [np.column_stack((data[k], data[nxt][:, -1])) for k, nxt in
                    (("value", "next_v"), ("macro_v", "next_macro_v"))]
    advantage = targets(value, macro, data)["standardized"]
    ratio = np.exp(data["current"][:, :-1, 2].astype(np.float32) - data["logp"].astype(np.float32))
    result = dict(arrays=reference["arrays"])
    for k, mask in (("combat", data["combat"]), ("macro", ~data["combat"])):
        take = data["multi"] & mask
        stats = path_stats(ratio[take], advantage[take], data["seed"][take])
        control = reference["full"][k]
        if (stats["decisions"] != control["decisions"]
                or stats["muted"] != round(control["muted"]*control["decisions"])):
            raise ValueError("Changed clipping mask or decision count")
        result[k] = stats
    return result


def compare(lab):
    from policy_lag import VERSIONS
    from policy_pilot import ROOT, digest

    baseline = ROOT/"docs/evidence/policy-lag-v21503.json"
    reference = json.loads(baseline.read_bytes())["captures"]
    records = {v: capture(lab/f"targets-{v}", v, reference[str(v)]) for v in VERSIONS}
    return dict(baseline=digest(baseline), coordinates=[0., .1, .25, .5, .75, 1.], captures=records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path, nargs="*")
    cli.add_argument("--all-steps", action="store_true")
    cli.add_argument("--captures", type=Path, help="Parent of the four archived targets-* folders")
    args = cli.parse_args()
    if args.captures:
        if args.reports or args.all_steps:
            cli.error("Use captures or update reports separately")
        print(json.dumps(compare(args.captures), indent=2, allow_nan=False))
    elif not args.reports:
        cli.error("Pass captures or at least one completed update")
    for path in args.reports:
        data = json.loads(path.read_bytes())
        steps = summarize(data)
        print(json.dumps(dict(learner=data["info"]["version"], results=steps if args.all_steps else steps["48"]),
                         indent=2, allow_nan=False))
