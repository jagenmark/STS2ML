"""Simulate smaller fresh-loss review budgets using already verified outcomes."""

import random
from collections import Counter
from statistics import mean

from .historical_validation import forecasts, tv
from .report import shares


def simulate(old, now, repeats=200):
    # Freeze all predictions and sampling order before exposing labels.
    names = {s: k for s, (k, _) in now.items()}
    prediction = forecasts(old, names)
    keys = sorted(names)
    truth = shares(Counter(k for k, y in now.values() if y))
    if not truth:
        raise ValueError("No verified joint failures")
    base = Counter(names.values())
    start = Counter()
    pooled = Counter()
    for key in keys:
        start[names[key]] += prediction[key][1]
        pooled[names[key]] += prediction[key][0]
    result = dict(
        verified_losses=len(keys),
        current_only=tv(shares(base), truth),
        historical_prior=tv(shares(start), truth),
        budgets=[],
    )
    # Both strategies sample without replacement. Conditional on known encounter
    # identity, order is random. Never inspect a rescue outcome to decide a draw.
    rng = random.Random(8192)
    budgets = sorted({min(len(keys), n) for n in (16, 32, 64, 96, len(keys))})
    errors = {b: [] for b in budgets}
    groups = {k: [] for k in sorted(base)}
    for s in keys:
        groups[names[s]].append(s)
    for _ in range(repeats):
        uniform = rng.sample(keys, len(keys))
        # Equalize remaining coverage by visiting common encounters first
        # on each round, giving rare encounters an early first observation.
        by_group = [rng.sample(g, len(g)) for g in sorted(groups.values(), key=len, reverse=True)]
        spread = [g[i] for i in range(max(base.values())) for g in by_group if len(g) > i]
        for b in budgets:
            pair = []
            for order in (uniform, spread):
                approx = start.copy()
                for s in order[:b]:
                    approx[names[s]] += now[s][1] - prediction[s][1]
                pair.append(tv(shares(approx), truth))
            simple = pooled.copy()
            for s in spread[:b]:
                simple[names[s]] += now[s][1] - prediction[s][0]
            pair.append(tv(shares(simple), truth))
            errors[b].append(pair)
    for b in budgets:
        a, z, pool = zip(*errors[b])
        result["budgets"].append(
            dict(
                rows=b,
                spread_pooled_mean=mean(pool),
                uniform_mean=mean(a),
                spread_mean=mean(z),
                uniform_p90=sorted(a)[int(0.9 * repeats)],
                spread_p90=sorted(z)[int(0.9 * repeats)],
            )
        )
    return result
