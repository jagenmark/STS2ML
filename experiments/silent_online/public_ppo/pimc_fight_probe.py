"""One-worker, paired full-run evaluation with search restricted to one encounter."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import psutil

import pimc_v2 as pimc
from pimc_expert import BUDGET, owner, sha


GROUPS = {"elite": (1, "Elite"), "boss": (3, "Boss")}
MAIN = pimc.ARTIFACTS / "public-ppo-schema13-v114-main"


class FightProbe:
    def __init__(self, group):
        self.act, self.room = GROUPS[group]
        self.result = None

    def enter(self, game):
        from ppo_actor import encounter_identity

        act, floor, room, *_ = game.progress()
        if self.result is None and (act, room, game.phase) == (self.act, self.room, "combat_play"):
            self.result = dict(floor=floor, encounter=encounter_identity(game._state),
                               digest=game._game._observation_digest(), hp_in=game._state["player"]["hp"],
                               hp_out=None, survived=None, potions_used=0)
        return bool(self.result and self.result["hp_out"] is None
                    and (act, floor, room) == (self.act, self.result["floor"], self.room))

    def action(self, action):
        self.result["potions_used"] += int(action.kind == "use_potion")

    def after(self, game):
        state = game._state
        terminal = game.phase == "game_over"
        if terminal or (game.phase != "combat_play" and not state.get("combat_state") and not state.get("in_combat")):
            self.result.update(hp_out=state["player"]["hp"], survived=not terminal or bool(state.get("victory")))


class Worker(pimc.Worker):
    def episode(self, index, **kwargs):
        return super().episode(index, fight_probe=FightProbe(self.group), **kwargs)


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


def run(folder, checkpoint, count, *, greedy=False, gamma=None, switch_se=0.0):
    frozen = folder / "ema-source.npz"
    manifest_path = folder / "manifest.json"
    fresh = not manifest_path.exists()
    if fresh:
        shutil.copyfile(checkpoint, frozen)
    schema, _ = pimc.configure_runtime(frozen)
    if gamma is None:
        gamma = pimc.checkpoint_gamma(checkpoint.resolve(), schema)
    budgets = {group: replace(BUDGET, acts=(act,), rooms=(room,), max_roots_per_seed=4,
                              reserve_act3_bosses=0, greedy=greedy, gamma=gamma, switch_se=switch_se)
               for group, (act, room) in GROUPS.items()}
    experiment = dict(source=str(checkpoint.resolve()), sha256=sha(frozen), pairs=count,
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
        seen.add((row["group"], row["index"]))
        reached[row["group"]] += int(row["baseline"]["probe"] is not None)
    worker = None
    work = None
    try:
        index = 0
        while min(reached[g] for g in GROUPS) < count:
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
                    worker = Worker(frozen, budget, Path(work.name), "below_normal")
                worker.budget, worker.group = budget, group
                try:
                    result, _ = worker.pair(index)
                except pimc.PairDiverged as error:
                    # The normal pair runner already retried in fresh hosts.
                    # Keep an audit record and continue with the next panel seed.
                    pimc.write_result(excluded, dict(group=group, index=index, error=str(error)))
                    print("Unmatched pair", group, index, error, flush=True)
                    continue
                a, b = [result[k]["probe"] for k in ("baseline", "pimc")]
                if (a is None) != (b is None) or (a and
                        (a["digest"] != b["digest"] or a["hp_in"] != b["hp_in"] or not a["encounter"])):
                    raise ValueError(f"Unmatched encounter at {group} seed {index}")
                roots = result.pop("roots")
                result.update(group=group, index=index, searches=len(roots), profile=worker.profile.summary(),
                              switches=sum(r["choice"] != r["baseline"] for r in roots))
                pimc.write_result(receipts / f"{group}-{index:04}.json", result)
                reached[group] += int(a is not None)
                print(index, group, dict(reached), result["searches"], flush=True)
            index += 1
    finally:
        if worker:
            worker.close()
        if work:
            work.cleanup()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--pairs", type=int, default=50)
    cli.add_argument("--gamma", type=float)
    cli.add_argument("--greedy", action="store_true")
    cli.add_argument("--switch-se", type=float, default=0.0)
    args = cli.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    with owner(args.folder):
        run(args.folder.resolve(), args.checkpoint, args.pairs, greedy=args.greedy, gamma=args.gamma,
            switch_se=args.switch_se)
