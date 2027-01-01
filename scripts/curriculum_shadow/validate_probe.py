"""Known-answer checks for the fresh transfer statistic. No model or simulator."""

import json
from itertools import product
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from .fresh_transfer import measure


def rollout(games):
    lanes = {
        i: dict(
            episodes=[],
            terminal=np.zeros(4096, bool),
            macro=np.zeros(4096, bool),
            logp=np.zeros(4096, np.float32),
        )
        for i in range(6, 24)
    }
    new = np.zeros(24 * 4096, np.float32)
    for i, (behavior, candidate, won) in enumerate(games):
        lane = 6 + i % 18
        data = lanes[lane]
        start = data["episodes"][-1]["offset"] + 1 if data["episodes"] else 0
        end = start + len(behavior)
        assert start <= 1096 and end <= 4096
        data["terminal"][end - 1] = True
        data["logp"][start:end] = np.log(behavior)
        data["macro"][start] = True
        new[lane * 4096 + start : lane * 4096 + end] = np.log(candidate)
        data["episodes"].append(dict(lane=lane, steps=end - start, win=won, offset=end - 1))
    return SimpleNamespace(count=4096, lanes=lanes, version=9), new


def exact(a, b):
    # Win iff both independent binary choices succeed. Enumerate all paths
    # under the uniform behavior policy to remove Monte Carlo error.
    games = [
        ([0.5, 0.5], [a if u else 1 - a, b if v else 1 - b], bool(u and v))
        for u, v in product((0, 1), repeat=2)
    ]
    batch, logp = rollout(games)
    r = measure(batch, 10, logp)
    prediction = 0.5 * (a - 0.5) + 0.5 * (b - 0.5)
    assert abs(r["mean"] - prediction) < 1e-6
    assert abs(r["path_check"]["mean"] - (a * b - 0.25)) < 1e-6
    return dict(
        whole_game=r["path_check"]["mean"],
        new_probabilities=[a, b],
        local_estimate=r["mean"],
        true_change=a * b - 0.25,
        interaction=(a - 0.5) * (b - 0.5),
    )


def benchmark():
    # 36 games of 560 decisions approximate the observed eligible row count.
    rng = np.random.default_rng(8320)
    games = [([0.5] * 560, rng.uniform(0.47, 0.53, 560), i % 3 == 0) for i in range(36)]
    batch, logp = rollout(games)
    times = []
    for _ in range(105):
        t = perf_counter_ns()
        r = measure(batch, 10, logp)
        times.append((perf_counter_ns() - t) / 1e6)
    return dict(
        games=r["games"],
        rows=r["rows"],
        repeats=100,
        cpu_median_ms=median(times[5:]),
        cpu_p95_ms=float(np.percentile(times[5:], 95)),
        excludes="GPU transfer, contention, model execution, journaling",
    )


def noise():
    # Synthetic unrelated action changes add zero expected value but nonzero variance.
    # An entire 32-update block has 36 games/update. Binomial counts compress the
    # irrelevant binary actions without changing the distribution.
    rng = np.random.default_rng(13)
    rows = []
    for extra in (0, 559):
        estimates = []
        for _ in range(500):
            win = rng.binomial(1, 0.5, 36 * 32)
            irrelevant = 2 * rng.binomial(extra, 0.5, len(win)) - extra
            estimates.append(
                float(np.mean((win - 0.5) * (0.002 * (2 * win - 1) + 0.02 * irrelevant)))
            )
        rows.append(
            dict(
                extra_actions=extra,
                true_gain=0.001,
                blocks=len(estimates),
                mean=float(np.mean(estimates)),
                sd=float(np.std(estimates)),
                wrong_sign=sum(x < 0 for x in estimates) / len(estimates),
            )
        )
    return rows


if __name__ == "__main__":
    print(
        json.dumps(
            dict(exact=[exact(0.6, 0.41), exact(0.51, 0.5)], noise=noise(), timing=benchmark()),
            indent=2,
        )
    )
