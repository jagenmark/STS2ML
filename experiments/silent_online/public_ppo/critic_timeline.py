"""Compare old pre-fit errors and the remaining adjacent checkpoints at the manual pause."""
import argparse
from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from boss_switch import paused_at
from critic_stability import decode, held_out, predict, published_bytes, rms
from decision_panel import ready
from policy_pilot import MAIN
from win_trend import compare, logs, window

PAUSE = 21618
BOUNDARY = 20570
STOP = 21594
# Use every adjacent pair of retained main checkpoints at or after the 65-publication series.
PAIRS = (21292, 21375, 21503, 21617)


def movement(checkpoints, cfg, kind):
    """Only a lag of one is observable for each isolated pair."""
    if len(checkpoints) != 2:
        raise ValueError("Expected a pair")
    combat, v, p = decode(checkpoints, cfg, kind)
    out = {}
    for domain, take in (("combat", combat), ("macro", ~combat)):
        multi = take & (np.array(cfg["lengths"]) > 1)
        if not multi.any():
            raise ValueError("No non-forced choices")
        x, y = v[:, take, 0]
        a, b = p[:, multi, :]
        positive = a > 0
        if not (b[positive] > 0).all():
            raise ValueError("Zero-probability action in learner")
        outside = (b < a*.8) | (b > a*1.2)
        out[domain] = dict(n=len(x), actor=float(x.mean()), learner=float(y.mean()),
                           rms=rms(y-x), centered=rms(y-x-(y-x).mean()), menus=len(a),
                           changed_top=int((a.argmax(-1) != b.argmax(-1)).sum()),
                           tv=float(.5*np.abs(a-b).sum(-1).mean()),
                           outside=float((a*outside).sum(-1).mean()),
                           kl=float((a[positive]*np.log(a[positive]/b[positive])).sum()/len(a)))
    return out


def check(metrics, v, blob):
    """Final publications cannot always be checked against a future actor."""
    code = sha256(blob).hexdigest()
    if metrics[v-1]["sha"] != code:
        raise ValueError("Checkpoint does not match publication")
    if v+1 in metrics:
        later = metrics[v+1]
        if later["behavior_version"] != v or later["behavior_sha"] != code:
            raise ValueError("Wrong overlap actor")
    return code


def periods(metrics, episodes, start, end):
    rows = [m for m in metrics if start <= m["version"] < end]
    if ([m["version"] for m in rows] != list(range(start, end))
            or any(m["behavior_version"] != m["version"]-1 for m in rows)):
        raise ValueError("Missing version or changed policy lag")
    diagnostic = [m for m in rows if "value_mse_before" in m]
    if not diagnostic or any("value_mse_after" not in m for m in diagnostic):
        raise ValueError("Missing pre/post diagnostics")
    cells, info = window(rows, episodes)
    parity = {}
    for i, name in enumerate(("even", "odd")):
        selected = [k for k, m in enumerate(rows) if m["version"] % 2 == i]
        game = cells[selected].sum(0)
        obs = [m for m in diagnostic if m["version"] % 2 == i]
        parity[name] = dict(games=int(game[0]), wins=int(game[-1]), diagnostics=len(obs),
                            before=mean(m["value_mse_before"] for m in obs) if obs else None,
                            after=mean(m["value_mse_after"] for m in obs) if obs else None)
    return dict(first=start, end_exclusive=end, counts=info["counts"], parity=parity, observations=len(diagnostic),
                before=mean(m["value_mse_before"] for m in diagnostic),
                after=mean(m["value_mse_after"] for m in diagnostic),
                continuation=mean(m["macro_continuation_mse"] for m in rows),
                mean_max_gradient=mean(m["gradient_norm_max"] for m in rows))


def report(folder):
    import rollout  # noqa: F401  Configure the public encoder before fixture imports.
    from ppo_actor import evaluation_weights

    def guard():
        if not paused_at(PAUSE) or not ready(folder, 5.5):
            raise RuntimeError("Resource or pause guard")

    guard()
    metrics, episodes, sources = logs(MAIN, 17111, PAUSE)
    by_version = {r["version"]: r for r in metrics}
    summaries = [periods(metrics, episodes, start, start+256) for start in range(BOUNDARY-12*256, STOP, 256)]
    groups = [periods(metrics, episodes, start, start+1024) for start in range(BOUNDARY-3*1024, STOP, 1024)]
    sensitivity = compare(metrics, episodes, 1024, (32,), 20000, BOUNDARY)
    del episodes
    guard()
    rows, cfg = held_out()
    snapshots = []
    for start in PAIRS:
        checkpoints, codes = [], []
        for v in (start, start+1):
            guard()
            data = published_bytes(MAIN/f"v{v}.npz")
            codes.append(check(by_version, v, data))
            checkpoints.append({k: predict(evaluation_weights(BytesIO(data), k), rows) for k in ("raw", "ema")})
        snapshots.append(dict(first=start, hashes=codes, **{
            k: movement(checkpoints, cfg, k) for k in ("raw", "ema")
        }))
    return dict(sources=sources, windows=summaries, groups=groups, sensitivity=sensitivity, snapshots=snapshots,
                fixture={k: x for k, x in cfg.items() if k not in ("domains", "lengths")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    file = cli.parse_args().out
    if file.exists() or file.suffix != ".json" or file.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a new private report path")
    data = report(file.parent)
    with file.open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2, allow_nan=False)+"\n")
