"""Unconditional milestone differences for the two fixed raw comparisons in REG-01."""
import argparse
import json
from pathlib import Path

import numpy as np

from frozen_win_audit import PAIRS
from policy_pilot import MAIN, digest, read
from win_trend import STAGES, split_delta

SEED = 20570
DRAWS = 20_000
N = len(STAGES)


def table(pair):
    """Match the two seed-ordered compact vectors."""
    n = pair["games"]
    old, new = pair["old_stage"], pair["new_stage"]
    if (type(n) is not int or n <= 0 or len(old) != n or len(new) != n or
            not set(old+new).issubset({str(k) for k in range(N)})):
        raise ValueError("Invalid paired outcomes")
    a, b = [np.fromiter(map(int, x), dtype=int) for x in (old, new)]
    return np.bincount(N*a+b, minlength=N*N).reshape(N, N)


def verify(t, panel):
    if (t.shape != (N, N) or np.any(t < 0) or not t.sum() or
            not np.issubdtype(t.dtype, np.integer)):
        raise ValueError("Invalid transition table")
    for name, axis in (("old", 1), ("new", 0)):
        totals = t.sum(axis=axis)[::-1].cumsum()[::-1]
        if totals.tolist() != panel[name]["counts"]:
            raise ValueError(f"{name} milestones disagree with seed vectors")
    gained, lost = int(t[:-1, -1].sum()), int(t[-1, :-1].sum())
    if (gained != panel["paired"]["gained"] or lost != panel["paired"]["lost"]
            or not np.isclose((gained-lost)/t.sum(), panel["paired"]["win_delta"], rtol=0., atol=1e-12)):
        raise ValueError("Win outcomes disagree with seed vectors")


def bootstrap(t, rng, draws=DRAWS):
    """Sample seed pairs with replacement, leaving every stage of a game together."""
    n = int(t.sum())
    counts = rng.multinomial(n, t.ravel()/n, size=draws).reshape(draws, N, N)
    marginal = counts.sum(axis=1)-counts.sum(axis=2)
    return marginal[:, :0:-1].cumsum(1)[:, ::-1]


def describe(t, panel, samples):
    verify(t, panel)
    a, b = [np.asarray(panel[key]["counts"]) for key in ("old", "new")]
    diff = (b[1:]-a[1:])/a[0]
    # The same bound in percentage points covers the largest absolute
    # deviation across the five inspected milestone differences.
    width = float(np.quantile(np.max(np.abs(samples-diff), axis=1), .95))
    return dict(
        joint=t.tolist(), farther=int(np.triu(t, 1).sum()), same=int(np.trace(t)),
        earlier=int(np.tril(t, -1).sum()), delta=diff.tolist(),
        pointwise95=np.quantile(samples, [.025, .975], axis=0).T.tolist(),
        simultaneous95=np.column_stack((diff-width, diff+width)).clip(-1., 1.).tolist(),
        contribution=split_delta(a, b) if a[-2] and b[-2] else None)


def describe_raw(report, draws=DRAWS):
    """Retain the two fixed strata. This does not resample checkpoints."""
    if tuple(report["stages"]) != STAGES or len(report["raw"]["pairs"]) != 2 or draws < 2:
        raise ValueError("Expected the two REG-01 pairs and all milestones")
    raw = report["raw"]
    tables, samples, results = [], [], []
    rng = np.random.default_rng(SEED)
    for (old, new, first), pair in zip(PAIRS, raw["pairs"], strict=True):
        if (pair["versions"] != [old, new] or pair["first"] != first
                or pair["games"] not in range(128, 1025, 128)):
            raise ValueError("Wrong versions or seed range")
        t = table(pair)
        verify(t, pair)
        counts = bootstrap(t, rng, draws)
        tables.append(t)
        samples.append(counts)
        results.append(dict(versions=pair["versions"], first=first, **describe(t, pair, counts/t.sum())))
    if tables[0].sum() != tables[1].sum():
        raise ValueError("Checkpoint pairs must have equal weight")
    pooled = sum(tables)
    both = describe(pooled, raw["combined"], sum(samples)/pooled.sum())
    change = (samples[0][:, -1]-samples[1][:, -1])/tables[0].sum()
    return dict(stages=STAGES, seed=SEED, draws=draws, pairs=results, combined=both,
                win_difference_between_pairs=results[0]["delta"][-1]-results[1]["delta"][-1],
                win_difference_between_pairs95=np.quantile(change, [.025, .975]).tolist())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix != ".json" or args.out.resolve().is_relative_to(MAIN.parent):
        cli.error("Use a new report path outside the training folder")
    result = describe_raw(read(args.panel))
    encoded = json.dumps(dict(input_sha256=digest(args.panel), **result), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(encoded + "\n")
