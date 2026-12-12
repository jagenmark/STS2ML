"""One-worker, paired full-run evaluation with search restricted to one encounter."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time

import psutil

import pimc_v2 as pimc
from evaluation_protocol import describe
from pimc_expert import BUDGET, owner, sha, source_hash


MAIN = pimc.ARTIFACTS / "public-ppo-schema13-v114-main"


@dataclass(frozen=True)
class Target:
    act: int
    room: str
    stage: str = "other"
    encounter: str | None = None


GROUPS = {"elite": Target(1, "Elite"), "boss1": Target(3, "Boss", "act3_boss1"),
          "boss2": Target(3, "Boss", "act3_boss2")}


def parse_target(value):
    """A named group or an exact opening encounter, e.g. 1:Elite:MONSTER.BYGONE_EFFIGY."""
    if value in GROUPS:
        return GROUPS[value]
    match = re.fullmatch(r"([123]):(Monster|Elite|Boss|Boss1|Boss2):([A-Za-z0-9._+\-]+)", value)
    if not match:
        raise ValueError(f"Unknown target {value!r}. Use elite, boss1, boss2 or ACT:ROOM:ENCOUNTER")
    act, room, encounter = match.groups()
    if room.startswith("Boss") and (act == "3") != (room != "Boss"):
        raise ValueError("Use Boss1 or Boss2 for Act 3 and Boss for Acts 1–2")
    if room in ("Boss1", "Boss2"):
        return replace(GROUPS[room.lower()], encounter=encounter)
    return Target(int(act), room, encounter=encounter)


class FightProbe:
    def __init__(self, target):
        self.target = target
        self.cleared_first = False
        self.visited = set()
        self.result = None

    def enter(self, game):
        from ppo_actor import encounter_identity

        act, floor, room, *_ = game.progress()
        # Latch the same public clear event as Episode.observe, including a
        # transient reward screen between the two bosses.
        self.cleared_first |= act == 3 and game.act3_boss1_cleared
        target = self.target
        if (act, room) != (target.act, target.room):
            return False
        if self.result is None and game.phase == "combat_play":
            stage = "other"
            if act == 3 and room == "Boss":
                stage = "act3_boss2" if self.cleared_first else "act3_boss1"
            key = floor, stage
            if target.stage != stage or key in self.visited:
                return False
            self.visited.add(key)
            encounter = encounter_identity(game._state)
            if target.encounter is not None and target.encounter != encounter:
                return False
            self.result = dict(act=act, room=room, stage=stage, floor=floor, encounter=encounter,
                               digest=game._game._observation_digest(), hp_in=game._state["player"]["hp"],
                               hp_out=None, survived=None, potions_used=0)
        return bool(self.result and self.result["hp_out"] is None
                    and floor == self.result["floor"])

    def action(self, action):
        self.result["potions_used"] += int(action.kind == "use_potion")

    def after(self, game):
        state = game._state
        terminal = game.phase == "game_over"
        if terminal or (game.phase != "combat_play" and not state.get("combat_state") and not state.get("in_combat")):
            self.result.update(hp_out=state["player"]["hp"], survived=not terminal or bool(state.get("victory")))


class Worker(pimc.Worker):
    def episode(self, index, **kwargs):
        return super().episode(index, fight_probe=FightProbe(self.target), **kwargs)


def validate_pair(row, index, target):
    first, second = row["baseline"], row["pimc"]
    a, b = first["probe"], second["probe"]
    if first["seed"] != second["seed"] or first["seed"] != f"TIME1129_EVAL_{index:07d}":
        raise ValueError("Mismatched paired seed")
    if a is None and b is None:
        return False
    if not a or not b or not a["encounter"] or not a["digest"] or any(
        a[key] != b[key] for key in ("act", "room", "stage", "floor", "encounter", "digest", "hp_in")
    ):
        raise ValueError("Mismatched opening encounter")
    if (a["act"], a["room"], a["stage"]) != (target.act, target.room, target.stage) or (
        target.encounter is not None and target.encounter != a["encounter"]
    ):
        raise ValueError("Wrong target encounter")
    if any(tuple(r["fight"]) != (target.act, a["floor"], target.room) or r["boss_stage"] != target.stage
           for r in row.get("roots", ())):
        raise ValueError("Search outside the target encounter")
    return True


def yield_reason():
    stop = MAIN / "STOP"
    try:
        handoff = not stop.read_bytes().startswith(b"Manual pause requested")
    except FileNotFoundError:
        handoff = False
    if handoff or any(pimc.ARTIFACTS.glob("*/gpu-reserved.json")):
        return "training/eval handoff"
    if psutil.virtual_memory().available < 4 * 2**30 or shutil.disk_usage(MAIN).free < 2 * 2**30:
        return "waiting for RAM or disk"
    for process in psutil.process_iter(["name", "cmdline"]):
        args = process.info["cmdline"] or []
        if (process.info["name"] or "").lower() == "python.exe" and "--backfill-routes" not in args and any(
                Path(arg).name == "evaluate.py" for arg in args):
            return "other evaluation running"
    return None


def run(folder, checkpoint, count, *, targets=tuple(GROUPS), seeds=192, seed_start=0,
        greedy=False, gamma=None, switch_se=0.0, runtime=pimc.RUNTIME, lanes=BUDGET.lanes,
        lane_processes=1, share_unchanged=False):
    if not 0 < count <= seeds or not 0 <= seed_start < seed_start + seeds <= 192:
        raise ValueError("Require pairs <= seeds within the 192-seed frozen panel")
    groups = {name.replace(":", "-"): parse_target(name) for name in targets}
    if not groups or len({name.casefold() for name in groups}) != len(targets):
        raise ValueError("Choose distinct targets")
    if not 1 <= lane_processes <= lanes:
        raise ValueError("Require 1 <= lane processes <= lanes")
    frozen = folder / "ema-source.npz"
    manifest_path = folder / "manifest.json"
    fresh = not manifest_path.exists()
    if fresh:
        if any(p.name != ".pilot.lock" for p in folder.iterdir()):
            raise ValueError("Use an empty probe folder or resume a matching manifest")
        shutil.copyfile(checkpoint, frozen)
    if sha(checkpoint) != sha(frozen):
        raise ValueError("Checkpoint does not match frozen experiment")
    schema, dll = pimc.configure_runtime(frozen, runtime)
    from ppo_actor import MAX_EPISODE

    if gamma is None:
        gamma = pimc.checkpoint_gamma(checkpoint.resolve(), schema)
    batch_size = pimc.inference_batch_size(schema, 1, BUDGET.stream_lanes)
    budgets = {group: replace(BUDGET, lanes=lanes, batch_size=batch_size, acts=(target.act,), rooms=(target.room,),
                              max_roots_per_seed=4, reserve_act3_bosses=0, greedy=greedy, gamma=gamma,
                              switch_se=switch_se)
               for group, target in groups.items()}
    for budget in budgets.values():
        pimc.validate_process_lanes(budget, lane_processes)
    protocol = describe(checkpoint, schema, "ema", "seeded", seeds, MAX_EPISODE, runtime=runtime,
                        dll=dll, greedy=greedy, seed_start=seed_start, search_gamma=gamma)
    experiment = dict(protocol=protocol, pairs=count, code_sha256=source_hash(),
                      lane_processes=lane_processes, share_unchanged=share_unchanged,
                      rollout_selection="greedy", targets={g: asdict(t) for g, t in groups.items()},
                      budgets={group: asdict(budget) for group, budget in budgets.items()})
    if fresh:
        pimc.write_result(manifest_path, experiment)
    elif pimc.canonical(json.loads(manifest_path.read_bytes())) != pimc.canonical(experiment):
        raise ValueError("Frozen experiment identity changed")
    receipts = folder / "pairs"
    receipts.mkdir(exist_ok=True)
    unmatched = folder / "unmatched"
    reached = Counter()
    seen = set()
    for path in receipts.glob("*.json"):
        row = json.loads(path.read_bytes())
        group, index = row["group"], row["index"]
        if (group not in groups or not seed_start <= index < seed_start + seeds
                or path.name != f"{group}-{index:04}.json" or (group, index) in seen):
            raise ValueError(f"Unexpected probe receipt {path}")
        seen.add((group, index))
        reached[group] += int(validate_pair(row, index, groups[group]))
    worker = None
    work = None
    try:
        for index in range(seed_start, seed_start + seeds):
            if all(reached[g] >= count for g in groups):
                break
            for group, budget in budgets.items():
                excluded = unmatched / f"{group}-{index:04}.json"
                if reached[group] >= count or (group, index) in seen or excluded.exists():
                    continue
                while reason := yield_reason():
                    if worker:
                        worker.close()
                        worker = None
                        work.cleanup()
                        work = None
                    print(reason, flush=True)
                    time.sleep(20)
                if worker is None:
                    work = TemporaryDirectory(prefix="host-", dir=folder)
                    worker = Worker(frozen, budget, Path(work.name), "below_normal", lane_processes=lane_processes)
                worker.budget, worker.target = budget, groups[group]
                try:
                    result, _ = worker.pair(index, share=share_unchanged)
                except pimc.PairDiverged as error:
                    # The normal pair runner already retried in fresh hosts.
                    # Keep an audit record and continue with the next panel seed.
                    pimc.write_result(excluded, dict(group=group, index=index, error=str(error)))
                    print("Unmatched pair", group, index, error, flush=True)
                    continue
                matched = validate_pair(result, index, groups[group])
                roots = result["roots"]
                result.update(group=group, index=index, searches=len(roots), profile=worker.profile.summary(),
                              switches=sum(r["choice"] != r["baseline"] for r in roots))
                pimc.write_result(receipts / f"{group}-{index:04}.json", result)
                reached[group] += int(matched)
                print(index, group, dict(reached), result["searches"], flush=True)
    finally:
        if worker:
            worker.close()
        if work:
            work.cleanup()
    summary = summarize(folder, groups, count)
    pimc.write_result(folder / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def summarize(folder, groups, count):
    """Keep reached pairs even when no root passed the gate or a run was capped."""
    panels = {g: [] for g in groups}
    for path in sorted((folder / "pairs").glob("*.json")):
        row = json.loads(path.read_bytes())
        panels[row["group"]].append(row)
    skipped = Counter(json.loads(p.read_bytes())["group"] for p in (folder / "unmatched").glob("*.json"))
    result = {}
    for group, rows in panels.items():
        reached = [r for r in rows if r["baseline"]["probe"] is not None]
        complete = [(r["baseline"]["probe"], r["pimc"]["probe"]) for r in reached
                    if all(r[arm]["probe"]["survived"] is not None for arm in ("baseline", "pimc"))]
        hp = [b["hp_out"] - a["hp_out"] for a, b in complete if a["survived"] and b["survived"]]
        result[group] = dict(
            paired=len(rows), unmatched=skipped[group], reached=len(reached), requested=count,
            shared_episodes=sum(bool(r.get("shared_episode")) for r in rows),
            panel_exhausted=len(reached) < count, completed=len(complete),
            searched=sum(r["searches"] > 0 for r in reached), switched=sum(r["switches"] > 0 for r in reached),
            saved=sum(not a["survived"] and b["survived"] for a, b in complete),
            lost=sum(a["survived"] and not b["survived"] for a, b in complete),
            both_survived=len(hp), mean_paired_hp_delta=sum(hp) / len(hp) if hp else None,
            wins={arm: sum(r[arm]["win"] for r in reached) for arm in ("baseline", "pimc")},
            step_limits={arm: sum(r[arm]["status"] == "step_limit" for r in reached)
                         for arm in ("baseline", "pimc")})
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--pairs", type=int, default=50)
    cli.add_argument("--targets", nargs="+", default=tuple(GROUPS),
                     help="elite boss1 boss2 or exact ACT:ROOM:ENCOUNTER keys (Boss1/Boss2 in Act 3)")
    cli.add_argument("--seed-start", type=int, default=0)
    cli.add_argument("--seeds", type=int, default=192)
    cli.add_argument("--gamma", type=float)
    cli.add_argument("--greedy", action="store_true")
    cli.add_argument("--switch-se", type=float, default=0.0)
    cli.add_argument("--runtime", type=Path, default=pimc.RUNTIME)
    cli.add_argument("--lanes", type=int, default=BUDGET.lanes)
    cli.add_argument("--lane-processes", type=int, default=1, help="Split one search across CPU interpreters.")
    cli.add_argument("--share-unchanged", action="store_true",
                     help="Reuse the searched receipt if no action changed. Omit for independent replay checks.")
    args = cli.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with owner(args.folder):
        run(args.folder.resolve(), args.checkpoint, args.pairs, greedy=args.greedy, gamma=args.gamma,
            switch_se=args.switch_se, targets=args.targets, seeds=args.seeds, seed_start=args.seed_start,
            runtime=args.runtime.resolve(), lanes=args.lanes, lane_processes=args.lane_processes,
            share_unchanged=args.share_unchanged)
