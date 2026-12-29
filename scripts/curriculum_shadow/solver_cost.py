"""Replay logged costs, preserving verification and all non-loss tracks."""

import math
import random
from collections import defaultdict
from statistics import mean

from .report import audit


def cost(r):
    # The policy timer starts before restore. Do not count restore twice.
    return r["solver"]["seconds"] + sum(x["seconds"] for x in [r["greedy"], *r["samples"]])


def prefix(r, k=5, stop=False):
    draws = r["samples"]
    if [v["draw"] for v in draws] != [1, 2, 3, 4, 5]:
        raise ValueError("Unexpected draw order")
    first = next((i for i, d in enumerate(draws, 1) if d["alive"]), 6)
    used = min(first, k) if stop else k
    missed = k < first <= 5
    return dict(
        omitted=5 - used,
        seconds=sum(v["seconds"] for v in draws[used:]),
        missed_sample_rescue=int(missed),
        false_joint_failure=int(missed and not r["solver"]["alive"] and not r["greedy"]["alive"]),
    )


def analyze(obj):
    report = obj["report"]
    if audit(obj)["matches_table"] is not True:
        raise ValueError("Cannot reproduce historical allocation")
    rows = report["results"]
    total = sum(map(cost, rows))
    perf = report["performance"]
    if not math.isclose(total, perf["policy_seconds"] + perf["solver_seconds"]):
        raise ValueError("Work ledger mismatch")
    losses = [r for r in rows if r["track"] == "openings"]
    other = total - sum(map(cost, losses))
    modes = {}
    for name, k, stop in [("one", 1, False), ("three", 3, False), ("until_first_win", 5, True)]:
        out = [prefix(r, k, stop) for r in losses]
        modes[name] = {key: sum(o[key] for o in out) for key in out[0]}
        modes[name]["work_saved_fraction"] = modes[name]["seconds"] / total
    rng = random.Random(8192)
    groups = defaultdict(list)
    for r in sorted(losses, key=lambda r: r["seed_id"]):
        groups[r["encounter"]].append(r)
    ordered = sorted(sorted(groups), key=lambda k: -len(groups[k]))
    samples = {32: [], 64: []}
    for _ in range(200):
        shuffled = [rng.sample(groups[k], len(groups[k])) for k in ordered]
        spread = [g[i] for i in range(len(shuffled[0])) for g in shuffled if len(g) > i]
        for n in samples:
            samples[n].append((other + sum(map(cost, spread[:n]))) / total)
    return dict(
        version=obj["version"],
        verified_losses=len(losses),
        total_worker_s=total,
        elapsed_s=report["seconds"],
        other_tracks_worker_s=other,
        prefix=modes,
        retained_work_fraction={k: mean(v) for k, v in samples.items()},
    )
