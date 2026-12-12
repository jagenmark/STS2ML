"""Compare sequential halving schedules on the same sampled positions and fresh worlds.

All searches start from the unmodified offline policy trajectory. Scores are used
to choose moves before any held-out simulation. Each seed is the unit of resampling.
A search can reuse identical rollouts from a different schedule. Its charge is
still the full number of jobs and simulated actions it would require on its own.
"""
import argparse
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pimc_v2 as v


class Panel:
    """One position and one checkpoint. Do not retain trees across positions."""

    def __init__(self, worker, root):
        self.worker = worker
        self.root = root
        self.table = {}
        self.prefixes = {}

    def simulate(self, jobs, budget):
        from ppo_actor import combat_active

        def play(lane, action, seed):
            score = yield from lane.rollout(self.root, action, seed, budget, prefixes=self.prefixes)
            game = lane.game
            fields = game._state
            player = fields.get("player") or (fields.get("combat_state") or {}).get("player") or {}
            _, _, _, won, abandoned = game.progress()
            if abandoned:
                raise ValueError("Unexpected abandoned rollout")
            dead = game.phase == "game_over" and not won
            resolved = game.phase == "game_over" or not combat_active(game)
            hp = 0 if dead else player.get("schema12_end_combat_hp", player.get("hp"))
            return dict(score=float(score), steps=len(game._game.history), resolved=bool(resolved),
                        cleared=bool(resolved and not dead), hp=hp, won=bool(won))

        w = self.worker
        return v.drive(w.search_lanes(), jobs, w.inference, w.executor, play, stream=True)

    def select(self, ranked, baseline, budget):
        steps = jobs = 0

        def evaluate(pairs, extra):
            nonlocal steps, jobs
            horizon = replace(budget, rollout_turns=budget.rollout_turns + extra)
            keys = [(a, s, horizon.rollout_turns, horizon.max_rollout_decisions) for a, s in pairs]
            missing = [k for k in keys if k not in self.table]
            if missing:
                results = self.simulate([(a, s) for a, s, *_ in missing], horizon)
                self.table.update(zip(missing, results, strict=True))
            steps += sum(self.table[k]["steps"] for k in keys)
            jobs += len(keys)
            return [self.table[k]["score"] for k in keys]

        action, _, _, gate = v.sequential_halving(
            ranked, budget, self.root.digest, evaluate, baseline=baseline, act3_boss=self.root.stage != "other")
        return dict(action=int(action), jobs=jobs, steps=steps, reason=gate["reason"])

    def compare(self, probabilities, baseline, schedules, worlds, *, salt, deep=True, keep_final=False,
                nonfinal_stop_gain=None):
        base = self.worker.budget
        if base.beam_depth or not base.stream_lanes or base.greedy:
            raise ValueError("The paired probe expects a sampled policy, no beam and streaming lanes")
        ranked = sorted(range(len(probabilities)), key=lambda a: -probabilities[a])
        choices = {"default": self.select(ranked, baseline, base)}
        if nonfinal_stop_gain is not None:
            trial = v.EarlyStopBudget(**asdict(base), nonfinal_stop_gain=nonfinal_stop_gain)
            choices[f"stop-{nonfinal_stop_gain}"] = self.select(ranked, baseline, trial.at_stage(self.root.stage))
        for name, schedule in schedules.items():
            if keep_final:
                budget = v.StageBudget(**asdict(base), nonfinal_schedule=schedule).at_stage(self.root.stage)
            else:
                budget = replace(base, halving_schedule=schedule, close_gap=0.)
            choices[name] = self.select(ranked, baseline, budget)
        # Freeze every choice and drop even the public prefix cache before scoring.
        self.prefixes = {}
        actions = sorted({row["action"] for row in choices.values()})
        seen = {s for _, s, *_ in self.table}
        del self.table
        result = dict(choices=choices, baseline=int(baseline), digest=self.root.digest,
                      stage=self.root.stage, nworlds=worlds, outcomes={})
        if len(actions) == 1:
            return result
        seeds = [v.world_seed(salt, self.root.digest, i) for i in range(worlds)]
        if len(set(seeds)) != worlds or not seen.isdisjoint(seeds):
            raise ValueError("Scoring worlds must be independent of all search worlds")
        pairs = [(a, s) for s in seeds for a in actions]
        check = replace(base, rollout_turns=32 if deep else 3,
                        max_rollout_decisions=192 if deep else base.max_rollout_decisions)
        for (a, _), row in zip(pairs, self.simulate(pairs, check), strict=True):
            result["outcomes"].setdefault(str(a), []).append(row)
        return result


def compare_rows(rows, name):
    """Report differences per eligible position, including exact zeros for tied choices."""
    import numpy as np

    by_seed = defaultdict(list)
    changed = improved = worsened = unresolved = pairs = 0
    base_steps = trial_steps = 0
    for r in rows:
        first, second = (r["choices"][k] for k in ("default", name))
        base_steps += first["steps"]
        trial_steps += second["steps"]
        a, b = str(first["action"]), str(second["action"])
        n = r["nworlds"]
        if a == b:
            by_seed[r["index"]].append([1, 0, 0, 0, 0, 0])
            continue
        changed += 1
        left, right = r["outcomes"][a], r["outcomes"][b]
        if len(left) != n or len(right) != n:
            raise ValueError("Unpaired world counts")
        diff = lo = hi = score = hp = 0.
        for x, y in zip(left, right, strict=True):
            score += y["score"] - x["score"]
            pairs += 1
            if not x["resolved"] or not y["resolved"]:
                unresolved += 1
            else:
                improved += int(y["cleared"] and not x["cleared"])
                worsened += int(x["cleared"] and not y["cleared"])
            delta = int(y["cleared"]) - int(x["cleared"])
            diff += delta
            lo += delta - int(not x["resolved"])
            hi += delta + int(not y["resolved"])
            hp += y["hp"] - x["hp"] if x["hp"] is not None and y["hp"] is not None else float("nan")
        by_seed[r["index"]].append([1, score / n, diff / n, lo / n, hi / n, hp / n])
    grouped = np.array([np.sum(vectors, axis=0) for vectors in by_seed.values()])
    count = len(grouped)
    if not count:
        raise ValueError("No positions to compare")
    rng = np.random.default_rng(31241)
    estimates = grouped.sum(0)[1:] / len(rows)
    draws = rng.multinomial(count, [1. / count] * count, size=8192) @ grouped
    ci = np.quantile(draws[:, 1:] / draws[:, :1], [.025, .975], axis=0)

    def interval(i):
        return [float(estimates[i]), *ci[:, i].tolist()]

    return dict(roots=len(rows), represented_seeds=count, disagreements=changed,
                jobs=sum(r["choices"][name]["jobs"] for r in rows),
                steps=trial_steps, default_steps=base_steps, pairs=pairs, improved=improved,
                worsened=worsened, unresolved=unresolved, score=interval(0),
                clear=interval(1) if not unresolved else None,
                clear_bounds=[float(estimates[2]), float(estimates[3])],
                hp=interval(4) if not unresolved and np.isfinite(estimates[4]) else None)

def sha(path):
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(args):
    import psutil

    checkpoint = args.checkpoint.resolve(strict=True)
    runtime = args.runtime.resolve(strict=True)
    schema, dll = v.configure_runtime(checkpoint, runtime)
    if schema != 13:
        raise ValueError("This probe requires Schema 13")
    from policy_options import ACTIVE
    from prior_withdrawal import options as prior_options
    from settings import runtime_host

    budget = replace(v.Budget(), gamma=v.checkpoint_gamma(checkpoint, schema), lanes=args.lanes, batch_size=1)
    schedules = {",".join(f"{a}x{w}" for a, w in seq): seq for seq in args.schedule}
    if args.nonfinal_stop_gain is not None:
        v.EarlyStopBudget(**asdict(budget), nonfinal_stop_gain=args.nonfinal_stop_gain)
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "probe.json"
    config = dict(model=sha(checkpoint), actor=sha(dll), runtime=str(runtime), host=sha(runtime_host(runtime)),
                  runtime_manifest=sha(runtime / "runtime.json"), policy_options=prior_options(checkpoint, ACTIVE),
                  search=sha(Path(v.__file__)), probe=sha(Path(__file__)), budget=asdict(budget),
                  schedules=schedules, prefix=args.prefix, worlds=args.worlds, deep=not args.short,
                  keep_final=args.keep_final, nonfinal_stop_gain=args.nonfinal_stop_gain,
                  first=args.first, seeds=args.seeds, salt="PIMC-paired-check-v1")
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != json.loads(json.dumps(config)):
            raise ValueError("Probe configuration or code changed, choose a new output directory")
    elif any(folder.iterdir()):
        raise ValueError("Use an empty output directory or an existing probe")
    else:
        write(manifest, config)

    def check():
        if (folder / "STOP").exists() or psutil.virtual_memory().available < args.available_gib * 2**30:
            raise InterruptedError("Probe paused. Resume with the same arguments.")

    with TemporaryDirectory(dir=folder) as temp, closing(
            v.Worker(checkpoint, budget, Path(temp), "below_normal")) as worker:
        for index in range(args.first, args.first + args.seeds):
            path = folder / f"seed-{index}.json"
            if path.exists():
                continue
            check()
            if worker.game is None:
                worker.game = worker.game_open()
            positions = []

            def collect(root, evidence, probabilities, _value, _macro):
                check()
                data = Panel(worker, root).compare(probabilities, evidence["baseline"], schedules,
                                                   args.worlds, salt=config["salt"], deep=config["deep"],
                                                   keep_final=config["keep_final"],
                                                   nonfinal_stop_gain=config["nonfinal_stop_gain"])
                data.update(index=index, fight=evidence["fight"], step=evidence["step"],
                            enemies=[e["id"] for e in root.public["enemies"]])
                positions.append(data)

            worker.profile.samples.clear()
            seed = f"{args.prefix}{index:05d}"
            receipt, _, skipped, _ = worker.episode(index, collection_seed=seed, on_root=collect, collect_only=True)
            write(path, dict(index=index, seed=seed, status=receipt["status"], skipped=skipped, rows=positions))
            print(index, len(positions), receipt["status"], flush=True)
    return report(folder)


def report(folder):
    config = json.loads((folder / "probe.json").read_text(encoding="utf-8"))
    paths = [folder / f"seed-{i}.json" for i in range(config["first"], config["first"] + config["seeds"])]
    data = [json.loads(p.read_text(encoding="utf-8")) for p in paths if p.exists()]
    rows = [r for seed in data for r in seed["rows"]]
    result = dict(episodes=len(data), complete=len(data) == len(paths), positions=len(rows),
                  policy_options=config.get("policy_options"),
                  step_limits=sum(seed["status"] == "step_limit" for seed in data),
                  skipped=sum(sum(seed["skipped"].values()) for seed in data), comparisons={})
    names = list(config["schedules"])
    if config.get("nonfinal_stop_gain") is not None:
        names.append(f"stop-{config['nonfinal_stop_gain']}")
    for name in names:
        groups = {"all": rows}
        for stage in v.BOSS_STAGES:
            groups[stage] = [r for r in rows if r["stage"] == stage]
        result["comparisons"][name] = {k: compare_rows(sample, name) for k, sample in groups.items() if sample}
    write(folder / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runtime", type=Path, default=v.RUNTIME)
    parser.add_argument("--schedule", action="append", type=v.parse_schedule, default=[],
                        help="Candidate/world rounds such as 8x1,4x1,2x2. Each variant disables extra close worlds.")
    parser.add_argument("--nonfinal-stop-gain", type=float, help="Compare early stopping to the default search.")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--prefix", default="S13_PIMC_BUDGET_CHECK_")
    parser.add_argument("--lanes", type=int, default=3)
    parser.add_argument("--short", action="store_true", help="Score with the three-turn value proxy.")
    parser.add_argument("--keep-final", action="store_true",
                        help="Use the original search on the second Act 3 boss, matching --nonfinal-schedule.")
    parser.add_argument("--available-gib", type=float, default=4.5)
    args = parser.parse_args()
    if not args.schedule and args.nonfinal_stop_gain is None:
        parser.error("Choose at least one search schedule or an early stopping gain")
    if (args.first < 0 or min(args.seeds, args.lanes, args.worlds) < 1
            or not args.prefix or not 0 < args.available_gib < float("inf")):
        parser.error("Use a nonempty prefix, nonnegative first index and positive limits")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
