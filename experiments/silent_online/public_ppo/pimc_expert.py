"""Offline Schema 13 PIMC pilot. See docs/pimc_expert_iteration.md."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, replace
import hashlib
from itertools import count
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter
import zlib

import pimc_v2 as pimc
from pimc_eval import write_result

BUDGET = pimc.Budget(acts=(3,), rooms=("Boss",), boss_per_round=True,
                     max_roots_per_fight=4, max_roots_per_seed=8)
SPLITS = ("train", "validation")
CHECKPOINT = "original.npz"
FORMAT = 1
TEMPERATURE = 0.15
ANCHOR = 0.5
CODE = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_hash():
    # Pin the local public policy/rollout implementation even with uncommitted edits.
    sources = {p.name: sha(p) for p in CODE.iterdir()
               if p.suffix in (".py", ".json", ".pyd") and not p.name.startswith("test_")}
    return hashlib.sha256(pimc.canonical(sources)).hexdigest()


def identity(checkpoint, runtime, dll):
    schema, dll = pimc.configure_runtime(checkpoint, runtime, dll)
    if schema != 13:
        raise ValueError("Select a Schema 13 EMA checkpoint")
    from settings import runtime_host
    return dict(schema=schema, runtime=str(runtime), actor_dll=str(dll),
                checkpoint_sha256=sha(checkpoint), host_sha256=sha(runtime_host(runtime)),
                game_sha256=sha(runtime / "lib/sts2.dll"), actor_sha256=sha(dll),
                runtime_manifest_sha256=sha(runtime / "runtime.json"), code_sha256=source_hash())


def pilot_budget(manifest):
    source = Path(manifest["original"])
    gamma = manifest.get("gamma_override")
    return replace(BUDGET, gamma=pimc.checkpoint_gamma(source, 13) if gamma is None else gamma)


def initialize(args):
    import numpy as np
    if not 0 < args.validation_roots < args.roots:
        raise ValueError("Require 0 < validation roots < total roots")
    run = args.run
    runtime = args.runtime.resolve(strict=True)
    source = args.checkpoint.resolve(strict=True)
    if run.exists() or run.is_relative_to(runtime) or run.is_relative_to(source.parent):
        raise ValueError("Choose a new, separate pilot directory")
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent) as temp:
        stage = Path(temp) / "pilot"
        stage.mkdir()
        frozen = stage / CHECKPOINT
        shutil.copyfile(source, frozen)
        ids = identity(frozen, runtime, args.actor_dll)
        from schema13_model import load_weights
        with np.load(frozen, allow_pickle=False) as archive:
            load_weights(archive, ema=True)
            meta = {k: int(archive[k]) for k in ("width", "heads", "layers", "ema_steps", "id_version")}
        manifest = dict(format=FORMAT, original=str(source), **ids, **meta, gamma_override=args.gamma,
                        goals=dict(train=args.roots - args.validation_roots, validation=args.validation_roots),
                        target=dict(temperature=TEMPERATURE, anchor=ANCHOR), seed_namespace="EXIT13_V1")
        manifest["budget"] = asdict(pilot_budget(manifest))
        write_result(stage / "manifest.json", manifest)
        stage.rename(run)


def verify(run):
    manifest = read(run / "manifest.json")
    ids = identity(run / CHECKPOINT, Path(manifest["runtime"]), Path(manifest["actor_dll"]))
    if (manifest["format"] != FORMAT or any(manifest[k] != v for k, v in ids.items())
            or pimc.canonical(manifest["budget"]) != pimc.canonical(asdict(pilot_budget(manifest)))):
        raise ValueError("Frozen checkpoint, pilot code, budget or runtime differs from this pilot")
    return manifest


@contextmanager
def owner(run):
    # The OS releases the lock on process exit, including an interrupted stage.
    with (run / ".pilot.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def policy_target(original, legal, evidence):
    """Tilt only the compared pair, with matched worlds at the final horizon."""
    import numpy as np
    p = np.asarray(original, np.float64)
    baseline = evidence["baseline"]
    rounds = evidence["rounds"]
    seen = np.zeros(len(p), bool)
    for stage in rounds:
        seen[stage["candidates"]] = True
    if (not legal[baseline] or np.any(seen & ~legal) or np.any(p[~legal] != 0)
            or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1)):
        raise ValueError("Search and legal action binding disagree")
    target = p.copy()
    supervised = np.zeros(len(p), bool)
    gate = evidence["switch_gate"]
    diagnostic = dict(reason="no_comparison", worlds=0)
    if "challenger" in gate:
        challenger = gate["challenger"]
        pair = [baseline, challenger]
        horizon = rounds[-1]["extra_turns"]
        deltas = [v for stage in rounds if stage["extra_turns"] == horizon
                  for v in stage["paired_deltas"].get(challenger, [])]
        if len(deltas) < 2 or not np.isfinite(deltas).all() or not seen[pair].all():
            raise ValueError("Invalid matched-world search evidence")
        gain = float(np.mean(deltas))
        se = float(np.std(deltas, ddof=1) / np.sqrt(len(deltas)))
        if not np.isclose(gain, gate["paired_mean_gain"], rtol=1e-6, atol=1e-8):
            raise ValueError("Teacher gate disagrees with paired returns")
        # A conservative heuristic, not a calibrated post-selection confidence interval.
        margin = abs(gain) - 2 * se
        diagnostic = dict(reason="weak_evidence", worlds=len(deltas), gain=gain, se=se, margin=margin)
        if margin >= max(pimc.SWITCH_NOISE_FLOOR, BUDGET.min_switch_gain):
            winner = challenger if gain > 0 else baseline
            if evidence["choice"] != winner:
                raise ValueError("Search choice and supported direction disagree")
            mass = p[pair].sum()
            if mass > 0:
                tilt = np.array([0., np.copysign(min(margin / TEMPERATURE, 30), gain)])
                scaled = p[pair] * np.exp(tilt - tilt.max())
                target[pair] = ANCHOR * p[pair] + (1 - ANCHOR) * mass * scaled / scaled.sum()
                supervised[pair] = True
                diagnostic["reason"] = "supported_switch" if gain > 0 else "supported_baseline"
    return target.astype("<f4"), seen, supervised, diagnostic


def encode_root(root, evidence, probabilities, combat, macro):
    import numpy as np
    from numeric import pack
    board, choices, prior, _ = root.row
    actions = pimc.actions_signature(root.actions)
    legal = prior > -1e6
    if len(choices) != len(actions) or len(prior) != len(choices) or len(prior) != len(probabilities):
        raise ValueError("Root action count mismatch")
    target, seen, supervised, confidence = policy_target(probabilities, legal, evidence)
    data, offsets = pack(choices)
    return (evidence["digest"], evidence["step"], evidence["boss_stage"], pimc.canonical(actions),
            zlib.compress(board, 1), zlib.compress(data, 1), offsets.astype("<i8").tobytes(),
            prior.astype("<f4").tobytes(), legal.tobytes(), target.tobytes(), combat, 1, macro,
            np.asarray(probabilities, "<f8").tobytes(), seen.tobytes(), supervised.tobytes(),
            confidence["reason"], pimc.canonical(dict(**evidence, confidence=confidence)))


def collection_seed(split, index):
    return f"EXIT13_V1_{split.upper()}_{index:07d}"


def collect_seed(split, index):
    from rollout import native
    worker = pimc.WORKER
    seed = collection_seed(split, index)
    errors = []
    for attempt in range(3):
        worker.profile.samples.clear()
        if worker.game is None:
            worker.game = worker.game_open()
        rows = []

        def capture(*args):
            rows.append(encode_root(*args))

        try:
            receipt, _, skipped, stages = worker.episode(index, collection_seed=seed, on_root=capture)
            return rows, dict(receipt=receipt, skipped=skipped, stages=stages, errors=errors,
                              search_ms=worker.profile.samples.get("search_ms", []))
        except (native.NativeError, TimeoutError, json.JSONDecodeError) as error:
            worker.game.close()
            worker.game = None
            worker.close_lanes()
            errors.append(f"{type(error).__name__}: {error}")
            if attempt == 2:
                # Persist the failed seed, never its partial decisions. Evaluation
                # deliberately retains the stricter fail-the-pair retry semantics.
                return [], dict(receipt=dict(seed=seed, status="host_error"), skipped={},
                                stages={stage: {} for stage in pimc.BOSS_STAGES},
                                errors=errors, search_ms=[])


ROOT_COLUMNS = """digest,step,stage,actions,board,candidates,offsets,prior,mask,policy,
                  value,combat,macro_value,original_policy,searched_mask,supervised_mask,reason,evidence"""
SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (manifest_sha TEXT PRIMARY KEY, split TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS seeds (
    idx INTEGER PRIMARY KEY, run TEXT UNIQUE NOT NULL, wall REAL NOT NULL, result TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY, split TEXT NOT NULL, run TEXT NOT NULL REFERENCES seeds(run),
    digest TEXT UNIQUE NOT NULL, step INTEGER NOT NULL, stage TEXT NOT NULL,
    actions BLOB NOT NULL, board BLOB NOT NULL, candidates BLOB NOT NULL, offsets BLOB NOT NULL,
    prior BLOB NOT NULL, mask BLOB NOT NULL, policy BLOB NOT NULL, value REAL NOT NULL,
    combat INTEGER NOT NULL, macro_value REAL NOT NULL, original_policy BLOB NOT NULL,
    searched_mask BLOB NOT NULL, supervised_mask BLOB NOT NULL, reason TEXT NOT NULL,
    evidence BLOB NOT NULL, UNIQUE(run,step)
);
"""


def open_shard(run, split, create):
    path = run / f"{split}.sqlite3"
    db = sqlite3.connect(path.resolve().as_uri() + ("?mode=rwc" if create else "?mode=ro"), uri=True)
    db.execute("PRAGMA foreign_keys=ON")
    ident = sha(run / "manifest.json"), split
    try:
        if create:
            db.executescript(SCHEMA)
            with db:
                if not db.execute("SELECT 1 FROM metadata").fetchone():
                    db.execute("INSERT INTO metadata VALUES (?,?)", ident)
        if db.execute("SELECT * FROM metadata").fetchall() != [ident]:
            raise ValueError(f"{split} shard belongs to a different pilot or split")
    except BaseException:
        db.close()
        raise
    return db


def root_counts(shards):
    return {s: db.execute("SELECT count(*) FROM decisions").fetchone()[0] for s, db in shards.items()}


def commit_seed(shards, split, index, rows, result, elapsed):
    other = shards["validation" if split == "train" else "train"]
    db = shards[split]
    seed = collection_seed(split, index)
    if result["receipt"]["seed"] != seed:
        raise ValueError("Wrong episode receipt")
    with db:
        db.execute("INSERT INTO seeds VALUES (?,?,?,?)", (index, seed, elapsed, json.dumps(result, allow_nan=False)))
        for row in rows:
            if other.execute("SELECT 1 FROM decisions WHERE digest=?", (row[0],)).fetchone():
                continue
            db.execute(f"""INSERT INTO decisions (split,run,{ROOT_COLUMNS})
                           VALUES ({','.join('?' for _ in range(len(row)+2))})
                           ON CONFLICT(digest) DO NOTHING""", (split, seed, *row))


def coverage(shards):
    from pimc_eval import timing
    report = {}
    all_times = []
    wall = 0
    for split, db in shards.items():
        counts = dict(db.execute("SELECT stage,count(*) FROM decisions GROUP BY stage"))
        reasons = dict(db.execute("SELECT reason,count(*) FROM decisions GROUP BY reason"))
        skipped, stages = Counter(), {stage: Counter() for stage in pimc.BOSS_STAGES[:2]}
        retries = seeds = failed = 0
        for elapsed, raw in db.execute("SELECT wall,result FROM seeds"):
            seed = json.loads(raw)
            wall = max(wall, elapsed)
            seeds += 1
            exhausted = seed["receipt"]["status"] == "host_error"
            failed += int(exhausted)
            retries += len(seed["errors"]) - int(exhausted)
            skipped.update(seed["skipped"])
            all_times.extend(seed["search_ms"])
            for stage in stages:
                stages[stage].update(seed["stages"][stage])
        report[split] = dict(seeds=seeds, unique_roots=sum(counts.values()), coverage=counts,
                             targets=reasons, retries=retries, failed_seeds=failed,
                             skips=dict(skipped), stage_counts=stages)
    total = sum(v["unique_roots"] for v in report.values())
    return dict(splits=report, unique_roots=total, collection_wall_seconds=wall,
                roots_per_hour=total * 3600 / wall if wall else None, search_ms=timing(all_times))


def collect(args, manifest):
    run = args.run
    goals = manifest["goals"]
    if args.max_waves is not None and args.max_waves < 1:
        raise ValueError("--max-waves must be positive")
    with ExitStack() as stack:
        shards = {s: stack.enter_context(closing(open_shard(run, s, True))) for s in SPLITS}
        current = coverage(shards)
        start = perf_counter() - current["collection_wall_seconds"]
        work = Path(stack.enter_context(TemporaryDirectory(prefix="exit13-collect-")))
        pool = stack.enter_context(ProcessPoolExecutor(args.workers, initializer=pimc.initialize_worker,
                                   initargs=(run / CHECKPOINT, pilot_budget(manifest), work, "below_normal")))
        indexes = {s: count(db.execute("SELECT coalesce(max(idx),-1)+1 FROM seeds").fetchone()[0])
                   for s, db in shards.items()}
        slot_number = count(sum(v["seeds"] for v in current["splits"].values()))
        # Under the pilot lock only commit_seed changes the shard sizes.
        sizes = {s: current["splits"][s]["unique_roots"] for s in SPLITS}
        for cycle in count():
            pending = [s for s in SPLITS if sizes[s] < goals[s]]
            if not pending or (args.max_waves is not None and cycle >= args.max_waves):
                break
            tasks = []
            for _ in range(args.workers):
                # Interleave complete independent seed streams. Finish a short split on its own.
                planned = "validation" if next(slot_number) % 10 == 0 else "train"
                split = planned if planned in pending else pending[0]
                idx = next(indexes[split])
                tasks.append((split, idx, pool.submit(collect_seed, split, idx)))
            for split, idx, future in tasks:
                rows, result = future.result()
                commit_seed(shards, split, idx, rows, result, perf_counter() - start)
                if result["receipt"]["status"] == "host_error":
                    print(f"{split} seed {idx} exhausted retries: {result['errors']}", flush=True)
                    recent = shards[split].execute("SELECT result FROM seeds ORDER BY idx DESC LIMIT 3").fetchall()
                    if len(recent) == 3 and all(json.loads(r)["receipt"]["status"] == "host_error" for r, in recent):
                        raise RuntimeError(f"Three consecutive {split} seeds failed; inspect recorded host errors")
                sizes = root_counts(shards)
                print(f"{split} seed {idx}: {len(rows)} searched; unique {sizes}", flush=True)
                if sum(sizes.values()) >= 200 and not (run / "first-200.json").exists():
                    write_result(run / "first-200.json", coverage(shards))
        report = coverage(shards)
        report["complete"] = all(report["splits"][s]["unique_roots"] >= goals[s] for s in SPLITS)
        write_result(run / "collection.json", report)
        print(json.dumps(report), flush=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--checkpoint", type=Path, required=True)
    init.add_argument("--gamma", type=float, help="Override the discount when using a renamed checkpoint")
    init.add_argument("--runtime", type=Path, default=pimc.RUNTIME)
    init.add_argument("--actor-dll", type=Path)
    init.add_argument("--roots", type=int, default=2000)
    init.add_argument("--validation-roots", type=int, default=200)
    collection = commands.add_parser("collect")
    collection.add_argument("--max-waves", type=int, help="Stop cleanly after this many worker batches")
    fit = commands.add_parser("fit")
    fit.add_argument("--epochs", type=int, default=2)
    fit.add_argument("--batch-size", type=int, default=32)
    fit.add_argument("--lr", type=float, default=0.00005)
    evaluation = commands.add_parser("eval")
    evaluation.add_argument("--seeds", type=int, default=192)
    evaluation.add_argument("--seed-start", type=int, default=0)
    for sub in (collection, evaluation):
        sub.add_argument("--workers", type=int, choices=(1, 2), default=2)
    for sub in (init, collection, fit, evaluation):
        sub.add_argument("run", type=Path)
    args = cli.parse_args(argv)
    args.run = args.run.resolve()
    live = pimc.ARTIFACTS / "public-ppo-schema13-v114-main"
    if args.run.is_relative_to(live.resolve()):
        cli.error("Choose a pilot directory outside the live run")
    if args.command == "init":
        initialize(args)
        return
    with owner(args.run):
        manifest = verify(args.run)
        if args.command == "collect":
            collect(args, manifest)
        elif args.command == "fit":
            from pimc_expert_student import fit_student
            fit_student(args, manifest)
        else:
            from pimc_expert_student import evaluate_student
            evaluate_student(args, manifest)


if __name__ == "__main__":
    main()
