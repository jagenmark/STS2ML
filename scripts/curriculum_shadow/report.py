"""Read-only Schema 15 curriculum report. No solver dispatch or weight publication."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from experiments.silent_online.public_ppo import schema14_gap as gap

from .arrivals import canonical, summarize

HISTORY = {512: 5, 1024: 6, 2048: 7, 4096: 8, 5632: 9, 6656: 10}


def shares(counts):
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total else {}


def audit(envelope):
    report = envelope["report"]
    results, failures = report["results"], report["failures"]
    ids = [r["index"] for r in results + failures]
    if report["k"] != 5 or sorted(ids) != list(range(report["planned"])):
        raise ValueError("Incomplete or duplicate solver ledger")
    stats = defaultdict(Counter)
    tracks = Counter()
    terminal_seeds = set()
    for row in results:
        track = row["track"]
        tracks[track] += 1
        if track == "anchor":
            continue
        greedy, solver, samples = row["greedy"], row["solver"], row["samples"]
        if (
            solver["verified"] is not True
            or [x["draw"] for x in samples] != [1, 2, 3, 4, 5]
            or any(type(r["alive"]) is not bool for r in [greedy, solver, *samples])
        ):
            raise ValueError("Incomplete solver verification")
        s = stats[row["encounter"]]
        if track == "openings":
            if not row["seed_id"] or row["seed_id"] in terminal_seeds:
                raise ValueError("Duplicate or missing terminal seed")
            terminal_seeds.add(row["seed_id"])
            sampled = any(x["alive"] for x in samples)
            s["losses"] += 1
            s["greedy"] += greedy["alive"]
            s["best5"] += sampled
            s["solver_deaths"] += not solver["alive"]
            s["joint_unsolved"] += not (solver["alive"] or sampled or greedy["alive"])
            s["solver_only"] += solver["alive"] and not sampled and not greedy["alive"]
        elif track == "hp_bleed":
            s["hp_rows"] += 1
            s["sample_hp"] += max(x["end_hp"] for x in samples) - greedy["end_hp"]
            s["solver_hp"] += solver["end_hp"] - greedy["end_hp"]
            if greedy["alive"] and solver["alive"]:
                s["paired_survivors"] += 1
                s["potions_saved"] += solver["potions_left"] - greedy["potions_left"]
        else:
            raise ValueError("Unknown solver track")
    combat = shares(
        {
            k: max(0, s["best5"] - s["greedy"])
            + 0.03 * max(0, s["sample_hp"])
            + 0.01 * max(0, s["sample_hp"], s["solver_hp"])
            for k, s in stats.items()
        }
    )
    replay = shares({k: s["solver_deaths"] for k, s in stats.items()})
    expected = getattr(gap, f"WEIGHTS_V{HISTORY.get(envelope['version'])}", None)
    matches = None
    if expected:
        matches = all(
            math.isclose(column.get(k, 0), expected.get(k, (0, 0))[i], abs_tol=1e-10)
            for i, column in enumerate((combat, replay))
            for k in set(expected) | set(stats)
        )
    recommendations = report.get("per_encounter_recommendations")
    reported = sum(r["fresh_losses"] for r in recommendations) if recommendations else None
    return dict(
        version=envelope["version"],
        status=envelope["status"],
        tracks=tracks,
        unknown=len(failures),
        reported_losses=reported,
        excess_losses=None if reported is None else reported - tracks["openings"],
        matches_table=matches,
        historical_combat=combat,
        historical_replay=replay,
        joint_unsolved_share=shares({k: s["joint_unsolved"] for k, s in stats.items()}),
        encounters=stats,
    )


def snapshot(train, version):
    import torch

    path = train / f"v{version}.pt"
    raw = path.with_suffix(".json").read_bytes()
    latest = json.loads((train / "latest.json").read_bytes())
    if latest != dict(version=version, receipt=hashlib.sha256(raw).hexdigest()):
        raise ValueError("Latest checkpoint changed or receipt mismatch")
    receipt = json.loads(raw)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != receipt["sha256"]:
            raise ValueError("Checkpoint digest mismatch")
    state = torch.load(path, weights_only=True, map_location="meta", mmap=True)
    bank = json.loads(state["bank"])
    if (
        state["contract"]["schema"] != 15
        or bank["generation"] != version
        or state["contract"] != receipt["contract"]
        or state["contract"]["clock"]["version"] != version
        or state["contract"]["scratch"]["practice_lanes"] != 6
    ):
        raise ValueError("Checkpoint identity mismatch")
    counts = defaultdict(Counter)
    excluded = 0
    for seed, group, won, loss in bank["history"]:
        if int(seed.split("_")[-2]) < 6:
            excluded += 1
            continue
        act, room, order, enemy, band = group
        name = gap.elite(group) or enemy
        s = counts[f"{name}/act{act}/{room}/order{order}/hp{band}"]
        s["arrivals"] += 1
        s["deaths"] += not won
        s["survivor_damage_bp_sum"] += loss
    return dict(version=version, curriculum=bank.get("gap"), excluded=excluded, groups=counts)


def panel(folder):
    counts = defaultdict(Counter)
    checkpoints = set()
    for i in range(192):
        game = json.loads((folder / f"block1-ema-{i:03}.json").read_bytes())
        if game["index"] != i or game["actor"] != "ema" or game["seed"] != f"S15_BLOCK1_{i:07d}":
            raise ValueError("Invalid panel identity")
        if (
            type(game["won"]) is not bool
            or type(game["capped"]) is not bool
            or not 0 < game["steps"] <= 3000
            or sum(game["routed"].values()) != game["steps"]
            or (game["capped"] and (game["won"] or game["steps"] != 3000))
        ):
            raise ValueError("Invalid panel identity")
        checkpoints.add(game["checkpoint"])
        for j, fight in enumerate(game["fights"]):
            s = counts[canonical(fight[3])]
            s["arrivals"] += 1
            if (
                j == len(game["fights"]) - 1
                and not game["won"]
                and not game["capped"]
                and game["last"]
                and game["last"][:4] == fight[:4]
                and game["end"]["hp"] <= 0
            ):
                s["deaths"] += 1
    receipt = folder.parent / "train" / (folder.name[7:] + ".json")
    if len(checkpoints) != 1 or (
        receipt.exists() and json.loads(receipt.read_bytes())["sha256"] not in checkpoints
    ):
        raise ValueError("Mixed panel checkpoints")
    return dict(
        panel=folder.name,
        games=192,
        checkpoint=checkpoints.pop(),
        encounters=counts,
        death_share=shares({k: s["deaths"] for k, s in counts.items()}),
    )


def inputs(run, evaluator):
    train = run / "train"
    latest = json.loads((train / "latest.json").read_bytes())
    panels = sorted(
        (
            p
            for p in run.glob("paired-v*")
            if p.name[8:].isdigit()
            and int(p.name[8:]) <= latest["version"]
            and len(list(p.glob("block1-ema-*.json"))) == 192
        ),
        key=lambda p: int(p.name[8:]),
    )
    receipts = sorted(
        f for name in ("inbox", "quarantine") for f in (evaluator / name).glob("*.json")
    )
    folder = panels[-1] if panels else None
    stamps = (
        tuple(sorted((p.name, p.stat().st_mtime_ns) for p in folder.glob("block1-ema-*.json")))
        if folder
        else ()
    )
    return (
        latest["version"],
        folder,
        tuple((f, f.stat().st_mtime_ns) for f in receipts),
        latest["receipt"],
        stamps,
    )


def build(run, sources):
    version, folder, files, _, _ = sources
    audits, rejected = {}, {}
    copies = Counter(path.stem for path, _ in files)
    for path, _ in files:
        try:
            env = json.loads(path.read_bytes())
            if not env.get("report", {}).get("results") or env.get("version", 0) < 512:
                continue
            if (
                env["job_id"] != path.stem
                or env["report"]["mode"] != "review"
                or env["report"]["run"] != run.name
                or copies[path.stem] != 1
            ):
                raise ValueError("Conflicting job or unrelated run")
            audits[path.stem] = dict(audit(env), source=path.parent.name)
        except (AttributeError, KeyError, ValueError, TypeError, OSError) as exc:
            rejected[path.name] = str(exc)
    report = dict(
        mode="observation_only",
        training=snapshot(run / "train", version),
        greedy_40m=panel(folder) if folder else None,
        solver=audits,
        rejected=rejected,
    )
    report["arrivals"] = summarize(report)
    return report


def refresh(run, evaluator, output, previous):
    sources = inputs(run, evaluator)
    if previous == sources:
        return previous, None
    report = build(run, sources)
    if sources != inputs(run, evaluator):
        raise ValueError("Inputs changed during capture")
    raw = json.dumps(report, allow_nan=False, indent=2)
    path = output / f"shadow-v{sources[0]}-{time.time_ns()}.json"
    temp = path.with_suffix(".partial")
    with temp.open("x", encoding="utf8") as f:
        f.write(raw)
    temp.rename(path)
    return sources, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--evaluator", type=Path, default=Path(os.getenv("LOCALAPPDATA", ".")) / "STS2Evaluator"
    )
    parser.add_argument(
        "--watch", action="store_true", help="Refresh on new inputs every 60 seconds"
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/curriculum-shadow"))
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if any(
        args.output.resolve().is_relative_to(root.resolve()) for root in (args.run, args.evaluator)
    ):
        parser.error("Choose an output folder outside the training and evaluator inputs")
    args.output.mkdir(parents=True, exist_ok=True)
    previous = None
    while True:
        try:
            previous, path = refresh(args.run, args.evaluator, args.output, previous)
            if path:
                print(path, flush=True)
        except (OSError, KeyError, ValueError, RuntimeError, TypeError, EOFError) as exc:
            if not args.watch:
                raise
            print(
                f"Snapshot unavailable, retrying in 60 seconds: {exc}", file=sys.stderr, flush=True
            )
        if not args.watch:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
