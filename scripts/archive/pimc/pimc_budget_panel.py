"""Run a private, time-bounded, CPU-only PIMC-01 panel on the pinned EMA."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pimc_teacher_fast18b as t
import pimc_ticket_host

MODEL = t.ART / "reg04-ema-v22016/selected-mid/v22016.npz"
MODEL_SHA = "38c07fbb42a5370f9a366d4aa0b5dade0edeeb67add93a61864db53047955a16"
OUT = t.ART / "pimc-budget-v22016"
PAUSE = t.ART / "public-ppo-schema13-v114-main/STOP"
RELEASE = t.ART / "pimc-released-20261212.txt"
PANELS = {"smoke": (6700000, 12), "first": (6710000, 1536), "second": (6720000, 1536)}
GIB = 2**30
require = t.require


def initialize():
    pimc_ticket_host.bind()
    t.configure()
    os.environ.pop("PUBLIC_SCHEMA13_ROW_REFS", None)
    import pimc_v2 as v
    schema, dll = v.configure_runtime(MODEL, t.RUNTIME)
    from policy_options import ACTIVE
    from pimc_budget_variants import variants
    require(schema == 13 and dll.samefile(t.RUNTIME / t.ACTOR), "Unexpected schema or DLL")
    require(ACTIVE == {"commit_smith": True}, "Unexpected menu options")
    return variants(v.Budget(lanes=1, batch_size=1, gamma=v.checkpoint_gamma(MODEL, 13)))


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def checksum(value):
    return hashlib.sha256(encode(value)).hexdigest()


def publish(path, value):
    temp = path.with_suffix(".partial")
    with temp.open("xb") as f:
        f.write(encode(value))
    require(not path.exists(), "Duplicate publication")
    temp.rename(path)


def protocol(name, workers):
    variants = initialize()
    t.verify(MODEL, MODEL_SHA)
    t.verify_runtime()
    from policy_options import ACTIVE
    from prior_withdrawal import options
    require(options(MODEL, ACTIVE) == {"commit_smith": True}, "Unexpected checkpoint options")
    paths = [p for p in t.CODE.iterdir() if p.suffix in (".py", ".pyx", ".pyd", ".dll", ".json", ".gz")
             and not p.name.startswith("test_")]
    paths.extend(HERE / f"pimc_{k}.py" for k in ("teacher_fast18b", "ticket_host", "budget_panel", "budget_seed",
                                                  "budget_report", "budget_variants"))
    first, seeds = PANELS[name]
    return json.loads(encode(dict(first=first, seeds=seeds, workers=workers, model=MODEL_SHA,
        policy_options=options(MODEL, ACTIVE), runtime=t.PINS, python=sys.version, row_references=False,
        variants={k: asdict(val) for k, val in variants.items()}, source={p.name: t.digest(p) for p in paths})))


def resources():
    from ppo_long import system_memory
    memory = system_memory()
    return [round(v / GIB, 4) for v in (shutil.disk_usage(t.ART).free, memory["available"], memory["commit_free"])]


def allowed(folder, deadline, pause):
    if time.time() >= deadline or (folder / "STOP").exists() or (OUT / "STOP").exists():
        return False
    require(not RELEASE.exists() and PAUSE.read_bytes() == pause, "Reservation changed")
    disk, ram, commit = resources()
    return disk > 23.41 and min(ram, commit) >= 6.15


def open_hosts(worker):
    from response_pipe import ResponsePipe
    from pimc_bodies import PublicBodies
    import rollout
    import root_signals
    import schema12_features
    require(worker.bound_prior is None, "Unexpected prior adjustment")
    worker.game = worker.game_open()
    lane, = worker.search_lanes()
    dll = worker.inference.dll
    require(rollout.host.samefile(t.RUNTIME / t.HOST) and Path(dll._name).samefile(t.RUNTIME / t.ACTOR)
            and hasattr(dll, "schema13_memo_hits") and isinstance(lane.bodies, PublicBodies), "Wrong bindings")
    require(schema12_features._record.__module__ == "_schema12_wire_v4"
            and root_signals._role_board.__module__ == "_root_roles_v3", "Missing compiled encoders")
    for game in (worker.game, lane.game):
        session = game._game
        require(isinstance(session.process.stdout, ResponsePipe) and session.inline_save
                and not getattr(session, "_row_request", None), "Unexpected transport")


def block(folder, indices, first, pin, deadline, pause):
    variants = initialize()
    from pimc_budget_seed import play
    from rollout import native
    import pimc_v2 as v
    completed = 0
    if not allowed(folder, deadline, pause):
        return 0
    with TemporaryDirectory(dir=folder) as temp, closing(v.Worker(
            MODEL, variants["default"], Path(temp), "below_normal")) as worker:
        for index in indices:
            errors = []
            for attempt in range(3):
                if not allowed(folder, deadline, pause):
                    return completed
                try:
                    if worker.game is None:
                        open_hosts(worker)
                    row = play(worker, variants, index, first)
                    break
                except (native.NativeError, TimeoutError, json.JSONDecodeError, v.PairDiverged) as exc:
                    errors.append(f"{type(exc).__name__}: {str(exc)[:500]}")
                    if attempt == 2:
                        raise
                    if worker.game is not None:
                        worker.game.close()
                        worker.game = None
                    worker.close_lanes()
            row.update(retries=errors, protocol_sha=pin)
            row["checksum"] = checksum(row)
            publish(folder / f"game-{index}.json", row)
            completed += 1
    return completed


def run(name, folder, workers, deadline, pause):
    plan = protocol(name, workers)
    first, n = PANELS[name]
    pin = checksum(plan)
    folder.mkdir(exist_ok=True)
    require(folder.resolve() == folder, "Unexpected output path")
    manifest = folder / "protocol.json"
    if not manifest.exists():
        require(not any(folder.iterdir()), "Unidentified output")
        publish(manifest, plan)
    require(plan == json.loads(manifest.read_bytes()), "Protocol changed")
    from pimc_budget_report import check_row, choose_order, VARIANTS
    todo = []
    for i in range(first, first + n):
        path = folder / f"game-{i}.json"
        if not path.exists():
            todo.append(i)
        else:
            row = json.loads(path.read_bytes())
            require(row.pop("checksum") == checksum(row) and row["index"] == i and row["protocol_sha"] == pin,
                    "Unverified previous result")
            check_row(row, choose_order(VARIANTS, i-first))
    size = 2 if name == "smoke" else 12
    batches = iter([todo[i:i + size] for i in range(0, len(todo), size)])
    started = time.monotonic()
    count = n - len(todo)
    print("Beginning", name, pin, count, resources(), flush=True)
    minimum = resources()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = set()
        try:
            while True:
                keep = allowed(folder, deadline, pause)
                while keep and len(pending) < workers and (batch := next(batches, None)):
                    pending.add(pool.submit(block, folder, batch, first, pin, deadline, pause))
                if not pending:
                    break
                done, pending = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
                minimum = list(map(min, minimum, resources()))
                if not keep:
                    (folder / "STOP").touch(exist_ok=True)
                for future in done:
                    count += future.result()
                    if count % 96 == 0 or count <= 12 or count == n:
                        print(name, count, "elapsed", round(time.monotonic()-started, 1),
                              "min free disk/ram/commit", minimum, flush=True)
        except BaseException:
            (folder / "STOP").touch(exist_ok=True)
            raise
    require(plan == protocol(name, workers), "Changed protocol during run")
    print("Finished", name, count, round(time.monotonic()-started, 1), minimum, flush=True)
    return count == n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=[*PANELS, "both"])
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--suffix", type=str, default="")
    parser.add_argument("--until", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    require(args.until.tzinfo and args.until.timestamp() > time.time(), "Supply a future offset-aware cutoff")
    require(not args.suffix or args.suffix.isalnum(), "Invalid suffix")
    initialize()
    import psutil
    busy = [p.info for p in psutil.process_iter(["name", "pid"]) if (p.info["name"] or "").lower()
            in ("dotnet.exe", "league of legends.exe")]
    require(not busy, f"CPU reservation is busy {busy}")
    pause = PAUSE.read_bytes()
    require(b"Manual pause requested at v21618" in pause, "Expected paused main")
    OUT.mkdir(exist_ok=True)
    require(OUT.resolve() == OUT and not RELEASE.exists(), "Closed reservation or invalid path")
    lock = OUT / "active.lock"
    lock.mkdir()
    try:
        load = psutil.cpu_percent(1)
        print(datetime.now().astimezone().isoformat(), "initial CPU", load, "free GiB", resources())
        require(load < 25 and resources()[0] > 23.5, "Insufficient idle headroom")
        for name in (("first", "second") if args.panel == "both" else (args.panel,)):
            folder = OUT / (name + args.suffix)
            if not allowed(folder, args.until.timestamp(), pause) or not run(
                    name, folder, args.workers, args.until.timestamp(), pause):
                break
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
