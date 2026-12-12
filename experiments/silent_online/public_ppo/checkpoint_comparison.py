"""Audit raw and EMA candidates on the seeds from the paused Act 3 crossover.

Only consumes private evaluation receipts and published checkpoint digests.
Each seed is one observation even when several policies won the same game.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import boss_report
from decision_report import load_panel
from frozen_win_audit import CONDITIONS, RECEIPT, check_standard, same, summary, verify_weights
from policy_pilot import MAIN, ROOT, digest, paired, read, validate
from win_trend import STAGES, counts

FIRST, N, GROUP, BLOCK = 130000, 2048, 128, 16
RAW = (18583, 19903, 21617, 21618)
EMA = (18583, 19903, 21618)
BOSS = {"ema19903": "AAA", "ema21618": "BBB"}
ARMS = tuple(f"ema{v}" for v in EMA) + tuple(f"raw{v}" for v in RAW)
DRAWS, SEED = 20_000, 18583
SOURCES = ("decision_panel.py", "ppo_actor.py", "rollout.py", "schema13_features.py",
           "schema13_native.py", "policy_options.py")


def publications():
    hashes = verify_weights(MAIN, RAW[:2])
    final = read(ROOT/"docs/evidence/critic-timeline-v21618.json")["snapshots"][-1]
    if final["first"] != RAW[-2]:
        raise ValueError("Wrong timeline endpoint")
    for v, sha in zip(RAW[-2:], final["hashes"], strict=True):
        if digest(MAIN/f"v{v}.npz") != sha:
            raise ValueError("Last weights do not match the published timeline")
        hashes[v] = sha
    return hashes


def check_panel(cfg, reference, arm, sha, first, n):
    check_standard(cfg, arm[:3])
    same(cfg, reference, (*[x for x in CONDITIONS if x != "weights"], "runtime_sha256", "lanes", "block"))
    same(cfg["source"], reference["source"], SOURCES)
    if (cfg["checkpoint_sha256"] != sha or cfg["seed_start"] != first or cfg["seeds"] != n
            or cfg["action_selection"] != {"sample": [1., 1.]} or "swap" in cfg
            or cfg["block"] != BLOCK or cfg["lanes"] != 2 or set(cfg["source"]) != set(SOURCES)):
        raise ValueError(f"Unexpected sample for {arm} at {first}")


def check_bridge(control, baseline):
    """The two independent runners must agree before pooling their games."""
    if len(control) != BLOCK or len(baseline) < BLOCK:
        raise ValueError("Missing identity block")
    for a, b in zip(control, baseline[:BLOCK], strict=True):
        same(a, b, RECEIPT)


def collect(boss, panel):
    hashes = publications()
    starts = range(FIRST, FIRST+N, GROUP)
    games, meta = boss_report.load([boss/f"panel-{i}" for i in starts], FIRST, N)
    ref = meta["conditions"]
    if ref["checkpoint_sha256"] != hashes[19903] or ref["donor_sha256"] != hashes[21618]:
        raise ValueError("Unexpected crossover policies")
    rows = {k: [g[m] for g in games] for k, m in BOSS.items()}
    manifests = {}
    for arm in ARMS:
        manifests[arm] = []
        dest = []
        for i in ([FIRST] if arm in BOSS else starts):
            folder = panel/(f"control-{arm}" if arm in BOSS else f"{arm}-{i}")
            cfg, batch = load_panel(folder)
            check_panel(cfg, ref, arm, hashes[int(arm[3:])], i, BLOCK if arm in BOSS else GROUP)
            manifests[arm].append(digest(folder/"manifest.json"))
            dest.extend(batch["sample"])
        if arm in BOSS:
            check_bridge(dest, rows[arm])
        else:
            rows[arm] = dest
    return rows, dict(hashes=hashes, crossover=meta["manifests"], sampled=manifests,
                      controls_per_ema=BLOCK, shared_source={k: ref["source"][k] for k in SOURCES},
                      host=ref["host_sha256"], dll=ref["actor_dll_sha256"], runtime=ref["runtime_sha256"])


def contrasts():
    """Later minus earlier within weight type, then EMA minus raw at matched versions."""
    cols = dict(zip(ARMS, np.eye(len(ARMS)), strict=True))
    out = {}
    for kind, versions in (("ema", EMA), ("raw", RAW)):
        for start, end in combinations(versions, 2):
            a, b = kind+str(start), kind+str(end)
            out[f"{b}-{a}"] = cols[b]-cols[a]
    for v in EMA:
        out[f"ema{v}-raw{v}"] = cols[f"ema{v}"]-cols[f"raw{v}"]
    for v in EMA[:-1]:
        out[f"change_in_ema_gap_since_{v}"] = out["ema21618-raw21618"]-out[f"ema{v}-raw{v}"]
    return out


def estimates(wins, draws=DRAWS):
    """Resample full seven-policy outcome patterns, preserving every shared seed."""
    if (wins.ndim != 2 or wins.shape[1] != len(ARMS) or not len(wins)
            or not np.isin(wins, (0, 1)).all() or draws < 2):
        raise ValueError("Expected complete binary outcomes")
    patterns, sizes = np.unique(wins, axis=0, return_counts=True)
    coef = contrasts()
    matrix = np.stack(list(coef.values()))
    observed = matrix @ wins.mean(axis=0)
    rng = np.random.default_rng(SEED)
    sample = rng.multinomial(len(wins), sizes / len(wins), size=draws)
    boot = sample @ (patterns @ matrix.T) / len(wins)
    width = np.quantile(np.abs(boot-observed).max(axis=1), .95)
    bounds = np.quantile(boot, [.025, .975], axis=0).T
    return {k: dict(delta=float(delta), pointwise95=ci.tolist(),
                    simultaneous95=[float(delta-width), float(delta+width)])
            for k, delta, ci in zip(coef, observed, bounds, strict=True)}


def summarize(rows, n=N, draws=DRAWS):
    if set(rows) != set(ARMS):
        raise ValueError("Unexpected set of policies")
    data, arms = {}, {}
    for name in ARMS:
        validate(rows[name], dict(first=FIRST, seeds=n))
        ordered = sorted(rows[name], key=lambda r: r["seed"])
        data[name] = ordered
        stats = summary(ordered)
        arms[name] = dict(counts=stats["counts"], mean_floor=stats["mean_floor"], caps=stats["caps"],
                          stages="".join(str(sum(counts(r))-1) for r in ordered))
    wins = np.array([[r["win"] for r in data[k]] for k in ARMS], dtype=int).T
    out = estimates(wins, draws)
    for name, result in out.items():
        if "-" in name:
            b, a = name.split("-")
            changes = paired(data[a], data[b])
            if not np.isclose(result["delta"], (changes["gained"]-changes["lost"])/n):
                raise ValueError("Win difference does not reconcile")
            result.update(changes)
    return dict(first=FIRST, n=n, order=ARMS, stages=STAGES, arms=arms, contrasts=out,
                seed=SEED, draws=draws)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("boss", type=Path)
    cli.add_argument("panel", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix != ".json" or args.out.exists() or args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a new private report path")
    data, meta = collect(args.boss, args.panel)
    report = dict(input=meta, **summarize(data))
    with args.out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+"\n")
