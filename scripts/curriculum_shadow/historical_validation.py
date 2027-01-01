"""Retrospective tests on paired review panels. All output is diagnostic only."""

import math
import random
from collections import Counter

from .report import audit, shares


def losses(envelope):
    audit(envelope)
    records = {}
    for r in envelope["report"]["results"]:
        if r["track"] != "openings":
            continue
        key = r["seed_id"]
        if key in records or not key:
            raise ValueError("Duplicate or missing terminal seed")
        solved = any(t["alive"] for t in (r["greedy"], r["solver"], *r["samples"]))
        records[key] = (r["encounter"], int(not solved))
    return records


def forecasts(previous, current):
    # Precompute before looking at current rescue outcomes. Leave the same
    # seed out of the historical rates because Block 1 repeats across panels.
    n = Counter(k for k, _ in previous.values())
    u = Counter(k for k, y in previous.values() if y)
    total = sum(u.values())
    out = {}
    for key, name in current.items():
        old, hit = previous.get(key, (None, 0))
        denom = len(previous) - (key in previous)
        if denom < 1:
            raise ValueError("No independent historical examples")
        pooled = (total - hit) / denom
        rate = (u[name] - hit * (old == name) + 8 * pooled) / (n[name] - (old == name) + 8)
        out[key] = (pooled, rate)
    return out


def tv(p, q):
    return sum(abs(p.get(k, 0) - q.get(k, 0)) for k in p.keys() | q.keys()) / 2


def compare(previous, current, draws=2000, fixed=None):
    pred = (
        fixed if fixed is not None else forecasts(previous, {k: v[0] for k, v in current.items()})
    )
    rows = [(name, y, *pred[k]) for k, (name, y) in sorted(current.items())]
    frozen = shares(Counter(k for k, y in previous.values() if y))

    def score(sample):
        actual, baseline, adjusted = Counter(), Counter(), Counter()
        for name, y, _, rate in sample:
            actual[name] += y
            baseline[name] += 1
            adjusted[name] += rate
        if not sum(actual.values()) or not sum(adjusted.values()):
            return None
        target = shares(actual)
        return tv(shares(baseline), target), tv(shares(adjusted), target), tv(frozen, target)

    result = score(rows)
    if result is None:
        return {"status": "insufficient_support"}
    simple, weighted, old = result
    rng = random.Random(8320)
    gains = []
    for _ in range(draws):
        s = score(rng.choices(rows, k=len(rows)))
        if s:
            gains.append(s[0] - s[1])
    gains.sort()
    interval = None
    if len(gains) >= max(100, draws * 0.95):
        interval = [gains[math.floor(q * (len(gains) - 1))] for q in (0.025, 0.975)]
    return dict(
        status="retrospective",
        verified_losses=len(rows),
        joint_unsolved=sum(y for _, y, *_ in rows),
        frozen_tv=old if frozen else None,
        current_deaths_tv=simple,
        adjusted_tv=weighted,
        gain=simple - weighted,
        conditional_paired_interval=interval,
        pooled_brier=sum((a - y) ** 2 for _, y, a, _ in rows) / len(rows),
        adjusted_brier=sum((b - y) ** 2 for _, y, _, b in rows) / len(rows),
    )
