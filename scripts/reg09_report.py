"""Compare saved fresh critic captures without fitting a model or starting an actor."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from reg09 import CODE, PINS, ROOT, sha
from reg09_vtrace import targets

sys.path.insert(0, str(CODE))
from schema10_credit import split_advantages


def compare(data, width):
    lanes, steps = data["reward"].shape
    names = ("reward", "done", "combat", "cut", "next_v", "next_macro_v", "next_combat",
             "step_limit", "episode_step", "seed", "logp", "value", "macro_v", "actual")
    if (steps % width or data["current"].shape != (lanes, steps+1, 3)
            or any(data[k].shape != (lanes, steps) for k in names)):
        raise ValueError("Mismatched panel")
    a = {k: data[k].ravel() for k in names}
    a.update(lane=np.repeat(np.arange(lanes), steps), origin=np.full(lanes*steps, "fresh"))
    if (not np.array_equal(a["cut"], a["done"] | ((np.arange(lanes*steps)+1) % width == 0))
            or not np.isfinite(a["actual"]).all()):
        raise ValueError("Invalid cuts or observed returns")
    v, m, lp = data["current"][:, :-1].reshape(-1, 3).T

    def gae(value, macro, next_v, next_m):
        adv, continuation = split_advantages(
            a["reward"], value, next_v, a["done"], a["cut"], a["combat"], a["next_combat"],
            macro, next_m, gamma=1., lam=.95)
        return value.astype(np.float32) + adv, continuation

    arms = {"behavior": gae(a["value"], a["macro_v"], a["next_v"], a["next_macro_v"])}
    for mode, logits in (("refresh", a["logp"]), ("vtrace", lp)):
        primary, continuation, stats = targets(a, logits, v, m, gamma=1., lam=.95)
        arms[mode] = primary, continuation
    # Independent refresh with the same actor tails as the staged learner.
    nv, nm = (np.where(a["cut"], a[key], np.roll(x, -1))
              for key, x in (("next_v", v), ("next_macro_v", m)))
    for actual, expected in zip(arms["refresh"], gae(v, m, nv, nm), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    report = {"weights": stats}
    for domain, mask, head in (("combat", a["combat"], 0), ("macro", ~a["combat"], 0),
                               ("continuation", a["combat"], 1)):
        if not mask.any():
            raise ValueError("Missing domain")
        report[domain] = {}
        for arm, labels in arms.items():
            y = labels[head][mask].astype(float)
            report[domain][arm] = dict(
                rows=len(y), variance=float(y.var()),
                return_mse=float(np.mean((y - a["actual"][mask])**2)),
                shift_rms_vs_refresh=float(np.mean((y - arms["refresh"][head][mask])**2)**.5))
    return report


def report(folder):
    manifest = (folder / "manifest.json").read_bytes()
    config = json.loads(manifest)
    receipt = json.loads((folder / "capture.json").read_bytes())
    path = folder / "shadow.npz"
    version = config["behavior"]
    if version not in (21292, 21503):
        raise ValueError("Unexpected behavior version")
    pinned = json.loads((ROOT / f"docs/evidence/critic-targets-v{version}.json").read_bytes())
    if (config != pinned["config"] or receipt != pinned["capture"]
            or sha(manifest) != receipt["manifest"] or sha(path.read_bytes()) != receipt["arrays"]
            or sha((CODE / "schema10_credit.py").read_text(encoding="utf-8").encode()) != PINS["schema10_credit.py"]):
        raise ValueError("Unexpected capture")
    with np.load(path, allow_pickle=False) as data:
        if data["reward"].shape != (2, 12288):
            raise ValueError("Missing rows")
        return dict(config=config, capture=receipt, **compare(dict(data), 1024))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(json.dumps(report(cli.parse_args().folder), indent=2, allow_nan=False))
