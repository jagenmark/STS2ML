"""Audit win-rate changes in non-overlapping windows of the main PPO run.

The dashboard is a rolling view of terminals only. Here a fresh step limit
is a loss. Each episode belongs to the update that reported its outcome.
"""
import argparse
import operator
from bisect import bisect_left
from collections import Counter
import itertools
from math import isclose, prod
from pathlib import Path
from statistics import mean

import numpy as np

from decision_training import segment
from pipeline_state import REWARD_WEIGHTS, STEP_LIMIT_PENALTY
from policy_pilot import MAIN, digest, read, write


STAGES = ("games", "act1_clear", "act2_clear", "act3_boss1", "act3_boss2", "win")
DIAGNOSTICS = (
    "combat_entropy", "macro_entropy", "approximate_kl", "combat_approximate_kl",
    "macro_approximate_kl", "clip_fraction", "macro_clip_fraction", "ema_raw_l2",
    "fresh_decision_fraction", "seed_decision_fraction", "encounter_decision_fraction",
    "hl_gauss_loss", "behavior_logp_max_error", "replay_save_restore_failures",
)


def logs(folder, start, stop):
    """Use complete prefixes and reject ambiguous replacement segments."""
    files = {}
    for path in folder.glob("metrics-*-*.jsonl"):
        v = int(path.name.split("-")[1])
        if start <= v < stop and path.stat().st_size:
            if v in files:
                raise ValueError(f"Ambiguous nonempty segment at {v}")
            files[v] = path
    if start not in files:
        raise ValueError("Start at a real, nonempty segment boundary")
    bounds = sorted(files) + [stop]
    metrics, fresh, seen, sources = [], [], set(), []
    replay = Counter()
    for a, b in zip(bounds, bounds[1:]):
        p = files[a]
        ms, mh = segment(p, a, b)
        es, eh = segment(p.with_name(p.name.replace("metrics-", "episodes-")), a, b)
        if [m["version"] for m in ms] != list(range(a, b)):
            raise ValueError(f"Missing or repeated update in {p}")
        receipts = Counter((e["version"], e["status"]) for e in es)
        for m in ms:
            v = m["version"]
            if (m["terminal"] != receipts[v, "terminal"] or m["step_limits"] != receipts[v, "step_limit"]
                    or m["unique"] <= 0 or m["unique"] != m["combat_decisions"] + m["macro_decisions"]):
                raise ValueError(f"Incomplete accounting at v{v}")
            # The post-v17111 run has no elite bonus. The logged sum includes
            # ordinary games and both kinds of replay, including cap penalties.
            expected = sum(c*w for c, w in zip(m["components"], REWARD_WEIGHTS, strict=True))
            expected += STEP_LIMIT_PENALTY * m["step_limits"]
            if not isclose(expected, m["reward"], rel_tol=0, abs_tol=1e-6):
                raise ValueError(f"Reward components do not reconcile at v{v}")
        for e in es:
            if e.get("replayed"):
                replay[e["replay_kind"]] += 1
                continue
            if (e.get("replay_kind") or e["seed"] in seen or e["source"] != e["seed"] or e["start_floor"] != 1
                    or type(e["win"]) is not bool or e["a1"] != (e["act"] >= 2) or e["a2"] != (e["act"] >= 3)
                    or not 1 <= e["act"] <= 3 or e["win"] and e["act"] != 3
                    or not (e["status"] == "terminal" and 0 < e["steps"] <= 3000 or
                            e["status"] == "step_limit" and e["steps"] == 3000 and not e["win"])):
                raise ValueError(f"Unexpected fresh game at v{e['version']} {e['seed']}")
            seen.add(e["seed"])
            fresh.append(e)
        metrics.extend(ms)
        sources.append(dict(start=a, end_exclusive=b, file=p.name, metrics_sha256=mh, episodes_sha256=eh))
    if len({m["unique"] for m in metrics}) != 1:
        raise ValueError("Unlike decision budgets per generation")
    return metrics, fresh, dict(sources=sources, excluded_replays=dict(replay), fresh=len(fresh))


def check_dashboard(snapshot, metrics, fresh, size=500):
    """Compare every fully covered rolling point, including its decision offset."""
    now = snapshot["current"]
    start, stop = metrics[0]["version"], metrics[-1]["version"] + 1
    if snapshot["generation"] != stop or now["n"] != size or now["decisions"] != snapshot["decisions"]:
        raise ValueError("Dashboard and log cutoffs differ")
    games = [e for e in fresh if e["status"] == "terminal"]
    versions = [e["version"] for e in games]
    checked = 0
    for point in now["points"]:
        offset, extra = divmod(now["decisions"] - point[0], metrics[0]["unique"])
        if stop - offset <= start:
            continue
        n = bisect_left(versions, stop - offset)
        if n < size:
            continue
        wins = sum(e["win"] for e in games[n-size:n])
        if extra or offset < 0 or not isclose(wins * 100 / size, point[8], abs_tol=1e-8):
            raise ValueError(f"Different dashboard point at decision {point[0]}")
        checked += 1
    last = sum(e["win"] for e in games[-size:])
    if (not checked or now["points"][-1][0] != now["decisions"]
            or not isclose(last * 100 / size, now["win"], abs_tol=1e-8)):
        raise ValueError("Dashboard endpoint does not match")
    return dict(points_verified=checked, decisions=now["decisions"], terminal_window=size, wins=last)


def counts(e):
    # Act 2 varies in length. Use local floors for the two Act 3 bosses.
    local = max(e["act_floor"] if e["act"] == 3 else 0, e["floors"][2])
    return (1, e["a1"], e["a2"], e["win"] or local >= 15, e["win"] or local >= 16, e["win"])


# Each row maps stage to substitution step in one of the 120 original orders.
_STAGE_STEPS = np.array(list(itertools.permutations(range(5)))).argsort(axis=1)
_USE_AFTER = _STAGE_STEPS[:, None, :] < np.arange(6)[None, :, None]


def split_delta(old, new):
    """Average each stage's contribution over all substitution orders."""
    before, after = [x[1:] / x[:-1] for x in (old, new)]
    if (type(old) is type(new) is np.ndarray and old.shape == new.shape == (6,)
            and old.dtype == new.dtype == np.int64
            and np.isfinite(before).all() and np.isfinite(after).all()):
        rates = np.where(_USE_AFTER, after, before)
        # Multiply in stage order, then add each stage's deltas in permutation order.
        products = np.multiply.accumulate(rates, axis=2)[:, :, -1]
        deltas = np.take_along_axis(np.diff(products, axis=1), _STAGE_STEPS, axis=1)
        return (np.add.accumulate(deltas, axis=0)[-1] / len(_STAGE_STEPS)).tolist()

    attribution = np.zeros(len(before))
    orders = list(itertools.permutations(range(len(before))))
    for order in orders:
        rates = before.copy()
        for i in order:
            previous = prod(rates)
            rates[i] = after[i]
            attribution[i] += prod(rates) - previous
    return (attribution / len(orders)).tolist()


def interval(old, new, block, draws, seed):
    """Resample contiguous update blocks, preserving the game count in each."""
    rng = np.random.default_rng(seed)
    rates = []
    for side in old, new:
        if block <= 0 or len(side) % block or len(side) < 2 * block:
            raise ValueError("Each side needs two or more whole blocks")
        groups = side.reshape(-1, block, side.shape[1]).sum(1)
        if not (groups[:, 0] > 0).all():
            raise ValueError("Empty bootstrap block")
        n = len(groups)
        draws_by_block = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        sample = draws_by_block @ groups[:, [0, -1]]
        rates.append(sample[:, 1] / sample[:, 0])
    return np.quantile(rates[1] - rates[0], [.025, .975]).tolist()

def window(metrics, episodes):
    start, stop = metrics[0]["version"], metrics[-1]["version"] + 1
    cells = np.zeros((stop - start, len(STAGES)), dtype=np.int64)
    by_map = {}
    caps = floors = steps = 0
    for e in episodes:
        if start <= e["version"] < stop:
            row = counts(e)
            if any(x < y for x, y in zip(row, row[1:])):
                raise ValueError(f"Unordered milestones for {e['seed']}")
            cells[e["version"] - start] += row
            caps += e["status"] == "step_limit"
            floors += e["floor"]
            steps += e["steps"]
            stats = by_map.setdefault(e["act1_name"], [0, 0])
            stats[0] += 1
            stats[1] += e["win"]
    totals = cells.sum(0)
    if min(totals[:-1]) <= 0 or totals[0] == caps:
        raise ValueError("Empty stage denominator or no terminals")
    diag = {}
    for k in DIAGNOSTICS:
        values = [m[k] for m in metrics if m.get(k) is not None]
        if values:
            diag[k] = dict(mean=mean(values), observations=len(values))
    peak = max(metrics, key=lambda m: m["gradient_norm_max"])
    report = dict(start=start, end_exclusive=stop, decisions=sum(m["unique"] for m in metrics),
                  counts=totals.tolist(), caps=caps, maps_games_wins=by_map,
                  fresh_mean_floor=floors / int(totals[0]), fresh_mean_steps=steps / int(totals[0]),
                  all_sources_mean_update_reward=mean(m["reward"] for m in metrics),
                  win_rate=float(totals[-1] / totals[0]),
                  terminal_only_rate=float(totals[-1] / (totals[0] - caps)),
                  conversion=(totals[1:] / totals[:-1]).tolist(),
                  diagnostics=diag, peak_preclip=[peak["version"], peak["gradient_norm_max"]])
    return cells, report


def compare(metrics, episodes, width, blocks, draws, seed):
    if width <= 0 or len(metrics) < width * 2:
        raise ValueError("Insufficient generations for two windows")
    a, old = window(metrics[-width*2:-width], episodes)
    b, new = window(metrics[-width:], episodes)
    w, z = old["maps_games_wins"], new["maps_games_wins"]
    if w.keys() != z.keys():
        raise ValueError("Missing starting map")
    adjusted = sum((w[k][0] + z[k][0]) * (z[k][1] / z[k][0] - w[k][1] / w[k][0]) for k in w)
    return dict(previous=old, recent=new, delta=new["win_rate"] - old["win_rate"],
                delta_common_map_mix=adjusted / (old["counts"][0] + new["counts"][0]),
                stage_contributions=split_delta(a.sum(0), b.sum(0)),
                block_bootstrap95={str(k): interval(a, b, k, draws, seed) for k in blocks})


def audit(folder, start, stop, dashboard=None, *, widths=(256, 512, 1024),
          blocks=(16, 32), draws=20_000, seed=20570):
    metrics, episodes, report = logs(folder, start, stop)
    report.update(stages=STAGES, draws=draws, seed=seed, settings={
        k: sorted({m[k] for m in metrics}) for k in ("learning_rate", "gamma", "optimizer_steps", "unique")
    })
    if dashboard:
        report["dashboard"] = dict(sha256=digest(dashboard),
                                   **check_dashboard(read(dashboard), metrics, episodes))
    report["windows"] = {str(n): compare(metrics, episodes, n, blocks, draws, seed) for n in widths}
    # Non-overlapping segments for plotting, anchored at the same end.
    report["history"] = []
    # logs() preserves segment order, including ties and gaps between fresh games.
    version = operator.itemgetter("version")
    for end in reversed(range(stop, start + 127, -128)):
        sample = metrics[end-128-start:end-start]
        first = bisect_left(episodes, end - 128, key=version)
        last = bisect_left(episodes, end, lo=first, key=version)
        _, w = window(sample, episodes[first:last])
        report["history"].append([w["start"], *w["counts"], w["caps"]])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--start", type=int, default=17111)
    cli.add_argument("--stop", type=int, required=True, help="Exclusive update boundary")
    cli.add_argument("--widths", type=int, nargs="+", default=(256, 512, 1024),
                     help="Updates per window, multiples of 32 with at least two blocks")
    cli.add_argument("--dashboard", type=Path, help="Frozen API response at the same generation")
    args = cli.parse_args()
    if args.out.resolve().is_relative_to(MAIN.parent) or args.out.exists() or args.out.suffix != ".json":
        cli.error("Use a new private report path")
    data = audit(MAIN, args.start, args.stop, args.dashboard, widths=args.widths)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, data)
    print(data.get("dashboard"), data["settings"])
    for n, result in data["windows"].items():
        print(n, result["previous"]["counts"], result["recent"]["counts"],
              result["delta"], result["block_bootstrap95"])
