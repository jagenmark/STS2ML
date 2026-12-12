"""Evaluate alternate non-final PIMC budgets on complete games with paired policy draws.

Use a separate output directory per immutable set of variants. The pure policy
episode supplies a checked common prefix, including its action samples. Each
search variant independently plays the rest of the game. Results are saved per
complete seed and resume only against exactly matching source and binary hashes.
"""
import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict, replace
from itertools import permutations
import json
from math import isfinite, lgamma, log, log1p
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pimc_v2 as v
from pimc_budget_probe import sha, write


def choose_order(names, index):
    # At most three search policies. Every policy gets equal time in each slot.
    if not 1 <= len(names) <= 3:
        raise ValueError("Compare the default to at most two other policies")
    orders = list(permutations(names))
    return orders[index % len(orders)]


def conservative_win_interval(seeds, gained, lost):
    """Simultaneous 95% bounds for P(win only second) - P(win only first).

    The two counts have binomial marginals across independent seeds, but are
    dependent within each seed. Bound the four tails at .05/4 each and use
    the union bound. This still gives uncertainty if every outcome agrees.
    """
    import numpy as np

    if seeds <= 0 or min(gained, lost) < 0 or gained + lost > seeds:
        raise ValueError("Invalid paired outcome counts")

    def limits(k):
        if k > seeds // 2:
            low, high = limits(seeds - k)
            return 1 - high, 1 - low
        if not k:
            return 0., 1 - .0125 ** (1 / seeds)
        i = np.arange(k + 1)
        total = lgamma(seeds + 1)
        coeff = np.array([total - lgamma(j + 1) - lgamma(seeds - j + 1) for j in range(k + 1)])

        def invert(length, target):
            # P(X < length) decreases with p. Work in log space for long runs.
            low, high = 0., 1.
            for _ in range(50):
                p = (low + high) / 2
                terms = coeff[:length] + i[:length] * log(p) + (seeds - i[:length]) * log1p(-p)
                if np.logaddexp.reduce(terms) > log(target):
                    low = p
                else:
                    high = p
            return (low + high) / 2

        return invert(k, .9875), invert(k + 1, .0125)

    a, b = limits(gained), limits(lost)
    return [a[0] - b[1], a[1] - b[0]]


def compare(rows, first, second, *, draws=8192):
    """Use one paired bootstrap sample for win, floor, boss and cost differences."""
    import numpy as np

    def features(arm):
        outcome = arm["receipt"]
        return [float(outcome[k]) for k in ("win", "floor", "a2", "reached_a3_boss", "act3_boss1_clear")] + [
            arm["seconds"], arm["search_ms"], len(arm["roots"])]

    a, b = [np.array([features(r["arms"][name]) for r in rows]) for name in (first, second)]
    if not len(a):
        return None
    diff = b - a
    rng = np.random.default_rng(1285)
    def batches():
        for i in range(0, draws, 128):
            ids = rng.integers(len(a), size=(min(128, draws-i), len(a)))
            sample = diff[ids].mean(axis=1)
            totals = a[ids].sum(axis=1)
            other = b[ids].sum(axis=1)
            nonzero = (totals[:, 6] > 0) & (other[:, 7] > 0)
            ratios = np.full((len(ids), 1), np.nan)
            ratios[nonzero, 0] = (other[nonzero, 6] * totals[nonzero, 7] /
                                  (totals[nonzero, 6] * other[nonzero, 7])) - 1
            episode = np.full((len(ids), 1), np.nan)
            timed = totals[:, 5] > 0
            episode[timed, 0] = other[timed, 5] / totals[timed, 5] - 1
            yield np.concatenate((sample, episode, ratios), axis=1)
    draws_array = np.concatenate(list(batches()))
    result = dict(seeds=len(a), won_instead=int((diff[:, 0] == 1).sum()),
                  lost_instead=int((diff[:, 0] == -1).sum()))
    result["conservative_win_95"] = conservative_win_interval(
        len(a), result["won_instead"], result["lost_instead"])
    labels = ("win", "floors", "clear_act2", "act3_boss", "clear_first", "seconds", "search_ms", "roots")
    for j, name in enumerate(labels):
        result[name] = [float(diff[:, j].mean()), *np.quantile(draws_array[:, j], [.025, .975]).tolist()]
    elapsed = draws_array[:, -2]
    if np.isfinite(elapsed).all() and a[:, 5].sum() > 0:
        result["relative_episode_seconds"] = [float(b[:, 5].sum() / a[:, 5].sum() - 1),
                                              *np.quantile(elapsed, [.025, .975]).tolist()]
    cost = draws_array[:, -1]
    if np.isfinite(cost).all():
        total_a, total_b = a.sum(axis=0), b.sum(axis=0)
        result["relative_search_ms"] = [float(total_b[6] * total_a[7] / (total_a[6] * total_b[7]) - 1),
                                        *np.quantile(cost, [.025, .975]).tolist()]
    return result


def summarize(rows, variants):
    def stats(name):
        arms = [r["arms"][name] for r in rows]
        skips = Counter()
        for arm in arms:
            skips.update(arm["skipped"])
        return dict(wins=sum(x["receipt"]["win"] for x in arms),
                    caps=sum(x["receipt"]["status"] == "step_limit" for x in arms),
                    roots=sum(len(x["roots"]) for x in arms),
                    switches=sum(k["switch"] for x in arms for k in x["roots"]),
                    seconds=sum(x["seconds"] for x in arms),
                    search_ms=sum(x["search_ms"] for x in arms), skipped=dict(skips))
    return dict(seeds=len(rows), retries=sum(len(row["retries"]) for row in rows),
                arms={name: stats(name) for name in ["policy", *variants]},
                vs_policy={name: compare(rows, "policy", name) for name in variants},
                vs_default={name: compare(rows, "default", name) for name in variants if name != "default"})


def one_episode(worker, index, **kwargs):
    worker.profile.samples.clear()
    started = perf_counter()
    receipt, roots, skipped, _stages = worker.episode(index, **kwargs)
    seconds = perf_counter() - started
    timings = worker.profile.samples["search_ms"]
    if len(roots) != len(timings):
        raise RuntimeError("Search timings do not match observed roots")
    details = [dict(step=r["step"], stage=r["boss_stage"], digest=r["digest"], fight=r["fight"],
                    choice=r["choice"], baseline=r["baseline"], switch=r["choice"] != r["baseline"],
                    reason=r["switch_gate"]["reason"], ms=t) for r, t in zip(roots, timings, strict=True)]
    return dict(receipt=receipt, seconds=seconds, roots=details, skipped=skipped, search_ms=sum(timings))


def run_seed(worker, index, variants, order):
    from rollout import native
    errors = []
    for attempt in range(3):
        prefix = v.PairedPrefix()
        try:
            if worker.game is None:
                worker.game = worker.game_open()
            worker.search_lanes()
            worker.budget = variants["default"]
            arms = {"policy": one_episode(worker, index, record=prefix)}
            for name in order:
                worker.budget = variants[name]
                arms[name] = one_episode(worker, index, match=prefix)
            return dict(index=index, arms=arms, order=order, retries=errors)
        except (native.NativeError, TimeoutError, json.JSONDecodeError, v.PairDiverged) as error:
            errors.append(f"{type(error).__name__}: {error}")
            print(f"Seed {index} attempt {attempt+1} {errors[-1]}", flush=True)
            if worker.game:
                worker.game.close()
                worker.game = None
            worker.close_lanes()
            if attempt == 2:
                raise


def low_memory(available_gib, commit_gib):
    if commit_gib:
        from ppo_long import system_memory
        headroom = system_memory()
        return (headroom["available"] < available_gib * 2**30
                or headroom["commit_free"] < commit_gib * 2**30)
    import psutil
    return psutil.virtual_memory().available < available_gib * 2**30


def run(args):
    checkpoint = args.checkpoint.resolve(strict=True)
    runtime = args.runtime.resolve(strict=True)
    schema, dll = v.configure_runtime(checkpoint, runtime)
    if schema != 13:
        raise ValueError("This protocol requires a Schema 13 policy")
    from policy_options import ACTIVE
    from prior_withdrawal import options as prior_options
    from settings import runtime_host
    base = replace(v.Budget(), gamma=v.checkpoint_gamma(checkpoint, schema), lanes=args.lanes, batch_size=1)
    v.validate_process_lanes(base, args.lane_processes)
    variants = {"default": base}
    for schedule in args.schedule:
        name = ",".join(f"{n}x{m}" for n, m in schedule)
        variants[name] = v.StageBudget(**asdict(base), nonfinal_schedule=schedule)
    if args.nonfinal_stop_gain is not None:
        variants[f"stop-{args.nonfinal_stop_gain}"] = v.EarlyStopBudget(
            **asdict(base), nonfinal_stop_gain=args.nonfinal_stop_gain)
    requested = len(args.schedule) + int(args.nonfinal_stop_gain is not None)
    if len(variants) != requested + 1 or requested not in (1, 2):
        raise ValueError("Use one or two distinct non-final variants")
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=True)
    manifest = target / "protocol.json"
    code = Path(__file__).parent
    files = sorted(path for path in code.iterdir() if path.suffix in (".py", ".pyx", ".pyd", ".dll", ".json", ".gz")
                   and not path.name.startswith("test_"))
    plan = json.loads(json.dumps(dict(first=args.first, seeds=args.seeds, actor=sha(dll), host=sha(runtime_host(runtime)),
        runtime=str(runtime), runtime_manifest=sha(runtime / "runtime.json"), model=sha(checkpoint), policy_options=prior_options(checkpoint, ACTIVE),
        lane_processes=args.lane_processes, variants={k: asdict(val) for k, val in variants.items()},
        source={p.name: sha(p) for p in files})))
    if manifest.exists():
        if plan != json.loads(manifest.read_text(encoding="utf-8")):
            raise ValueError("The protocol differs from the previous run")
    else:
        if any(target.iterdir()):
            raise ValueError("Use a new folder for the first run")
        write(manifest, plan)
    rows = []
    with TemporaryDirectory(dir=target) as temp, closing(v.Worker(
            checkpoint, base, Path(temp), "below_normal", lane_processes=args.lane_processes)) as worker:
        for i in range(args.seeds):
            index = args.first + i
            path = target / f"game-{index}.json"
            order = choose_order(list(variants), i)
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
                if row["index"] != index or row["order"] != list(order):
                    raise ValueError(f"Unpaired seed {index}")
            else:
                if (target / "STOP").exists() or low_memory(args.available_gib, args.commit_gib):
                    print(f"Paused after {len(rows)} games", flush=True)
                    break
                row = run_seed(worker, index, variants, order)
                write(path, row)
                print(i+1, index, [(k, int(a["receipt"]["win"]), len(a["roots"]), round(a["seconds"], 2))
                                  for k,a in row["arms"].items()], flush=True)
            rows.append(row)
    report = summarize(rows, variants)
    report["policy_options"] = plan["policy_options"]
    report["complete"] = len(rows) == args.seeds
    write(target / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", type=Path, default=v.RUNTIME)
    parser.add_argument("--schedule", default=[], action="append", type=v.parse_schedule)
    parser.add_argument("--nonfinal-stop-gain", type=float, help="Compare early stopping to the default search.")
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--lane-processes", type=int, default=1,
                        help="Use several CPU processes per search. Default shares a single interpreter.")
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--available-gib", type=float, default=5.0)
    parser.add_argument("--commit-gib", type=float, default=0.,
                        help="Also pause between whole seed pairs below this Windows commit headroom")
    args = parser.parse_args()
    if not 1 <= args.lane_processes <= args.lanes:
        parser.error("Choose between one search process and the number of lanes")
    if (args.first < 0 or min(args.lanes, args.seeds) <= 0
            or not isfinite(args.available_gib) or args.available_gib <= 0):
        parser.error("Use positive limits and nonnegative starting seed")
    if not isfinite(args.commit_gib) or args.commit_gib < 0 or (args.commit_gib and os.name != "nt"):
        parser.error("--commit-gib must be finite and nonnegative, and is only supported on Windows")
    print(run(args), flush=True)


if __name__ == "__main__":
    main()
