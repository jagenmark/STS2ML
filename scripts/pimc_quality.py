"""Private CPU-only PIMC-02 collection and evaluation on exact PIMC-01 positions."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
from dataclasses import replace
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import zlib

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pimc_budget_panel as base

LAB = base.t.ART / "pimc-quality-v22016"
GA = base.t.ART / "reg07-lr-20261212"
ARCHIVE = HERE.parent / "docs/evidence/pimc-budget-v22016.json"
STAGES = ("act2_boss", "act3_boss2", "act3_boss1", "act2_elite")
SALT = "PIMC-02/v22016/positions/1"
LIMIT = datetime.fromisoformat("2026-12-13T01:11:00+01:00").timestamp()
require = base.require


class Paused(RuntimeError):
    pass


def guard(pause, *, starting=False):
    if (time.time() >= LIMIT - (60 if starting else 0) or (LAB / "STOP").exists()
            or base.PAUSE.read_bytes() != pause):
        raise Paused("Reservation ended or paused")
    disk, ram, commit = base.resources()
    if disk < 23.59 or min(ram, commit) < 7.45:
        raise Paused(f"Headroom limit {disk}, {ram}, {commit}")


def capacity():
    import psutil
    busy = False
    for p in psutil.process_iter(["name", "cmdline"]):
        name = (p.info["name"] or "").lower()
        cmd = " ".join(p.info["cmdline"] or []).lower()
        if name.startswith("python"):
            busy |= "reg07_lr_screen.py" in cmd
            require(not any(k in cmd for k in ("ppo_long.py", "ppo_timed.py", "ppo_learner.py")),
                    "Training in progress")
        require(name != "league of legends.exe", "Machine in use")
    return 6 if not busy and any((GA / k).is_file() for k in ("decision.json", "hold.txt")) else 3


def choose(rows, size=32):
    """Sample by stage and seed without looking at outcomes, switches or scores."""
    from pimc_budget_report import stage_key
    used, picked = set(), []
    for stage in STAGES:
        candidates = []
        for r in rows:
            i = r["index"]
            if i in used:
                continue
            for j, root in enumerate(r["arms"]["default"]["roots"]):
                if stage_key(root) == stage:
                    candidates.append((base.checksum([SALT, stage, i, j]), i, j, root["digest"]))
        n = 0
        for _, i, j, digest in sorted(candidates):
            if i in used:
                continue
            used.add(i)
            picked.append(dict(index=i, ordinal=j, digest=digest, stage=stage))
            n += 1
            if n == size:
                break
        require(n == size, f"Insufficient {stage} roots")
    return picked


def select():
    from pimc_budget_report import load_panel
    pools = []
    for name, spec in zip(("first", "second"), json.loads(ARCHIVE.read_bytes())["design"], strict=True):
        cfg, rows = load_panel(base.OUT / (name+"ticket"))
        require(base.checksum(cfg) == spec["protocol_sha"] and base.protocol(name, 8) == cfg,
                "Reproduction requires the PIMC-01 code, runtime and model")
        require(hashlib.sha256(b"".join(bytes.fromhex(r["checksum"]) for r in rows)).hexdigest()
                == spec["ordered_rows_sha"], "Unexpected game checksums")
        pools.append([dict(x, panel=name) for x in choose(rows)])
    # Interleave panels and stages. A stopped block never silently changes the sample.
    cases = [pool[j + 32*s] for j in range(32) for s in range(4) for pool in pools]
    require(len({x["digest"] for x in cases}) == len({x["index"] for x in cases}) == 256,
            "Repeated root or game")
    return cases


def atomic(path, data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    path.parent.mkdir(exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("xb") as f:
        f.write(hashlib.sha256(raw).digest() + zlib.compress(raw, 3))
    require(not path.exists(), "Duplicate result")
    partial.rename(path)


def read(path, pin=None):
    raw = path.read_bytes()
    body = zlib.decompress(raw[32:])
    require(hashlib.sha256(body).digest() == raw[:32], "Corrupt result")
    doc = json.loads(body)
    if pin is not None:
        require(doc["pin"] == pin, "Changed experiment")
    return doc


def load_root(w, job):
    import pimc_v2 as v
    from ppo_actor import Episode, distribution
    from expert_stream import row_digest
    lane, = w.search_lanes()
    game = lane.game
    v.install(game, job["observation"], job["memory"])
    _, row = game.features(include_teacher=False)
    require(row_digest(row) == job["row_digest"] and game.phase == "combat_play"
            and not (game._state.get("act1_search_support") or {}).get("draw_knowledge_risks"),
            "Unmatched features or hidden-order risk")
    v.public_draw_count(game._public_input)
    episode = Episode(job["seed"], None)
    episode.__dict__.update(job["episode"])
    episode.bosses = set(map(tuple, episode.bosses))
    root = replace(v.Root.capture(game, row, episode, None, job["prefix"]), save_json=job["save_json"])
    require(root.digest == job["case"]["digest"] and v.same_memory(root.memory, job["memory"])
            and base.encode(v.actions_signature(root.actions)) == base.encode(job["actions"]),
            "Unmatched public digest, action order or history")
    logits, value, _ = w.inference.run([row])[0]
    probabilities = distribution(logits)
    require(probabilities.tolist() == job["probabilities"] and value == job["value"],
            "Changed model output")
    return root, probabilities


class Captured(Exception):
    pass


def capture(w, case, check):
    import pimc_v2 as v
    from expert_stream import episode_info, row_digest
    index = case["index"]
    entry = json.loads((base.OUT / (case["panel"]+"ticket") / f"game-{index}.json").read_bytes())
    require(entry.pop("checksum") == base.checksum(entry), "Source row changed")
    roots = entry["arms"]["default"]["roots"]
    actual_search = v.search
    visited = 0

    def inspect(root, probabilities, value, budget, *args, baseline, **kwargs):
        nonlocal visited
        check()
        ref = roots[visited]
        require((ref["digest"], ref["baseline"], ref["step"], ref["stage"]) ==
                (root.digest, baseline, root.episode.steps, root.stage), "Different replay prefix")
        choice, scores, rounds, gate = actual_search(root, probabilities, value, budget, *args,
                                                    baseline=baseline, **kwargs)
        require(choice == ref["choice"] and gate["reason"] == ref["reason"], "Different standard search")
        if visited == case["ordinal"]:
            require(root.digest == case["digest"] and root.save_json, "Wrong target")
            data = dict(case=case, seed=root.episode.seed, observation=root.observation, memory=root.memory,
                        actions=v.actions_signature(root.actions), row_digest=row_digest(root.row),
                        episode=episode_info(root.episode), prefix=root.prefix, save_json=root.save_json,
                        probabilities=probabilities.tolist(), value=float(value), baseline=int(baseline),
                        standard=int(choice), rounds=rounds, gate=gate)
            raise Captured(data)
        visited += 1
        return choice, scores, rounds, gate

    v.search = inspect
    try:
        w.episode(index, record=v.PairedPrefix(), probe_first=True)
    except Captured as exc:
        data, = exc.args
    else:
        raise ValueError(f"Missing target in game {index}")
    finally:
        v.search = actual_search
    job = json.loads(json.dumps(data, allow_nan=False))
    root, _ = load_root(w, job)
    lane, = w.search_lanes()
    for i in range(2):
        lane.restore(root, v.world_seed("PIMC-02/restore-check", root.digest, i))
    return job


def outfile(kind, i):
    return LAB / kind / f"case-{i:03d}.z"


def block(kind, cases, pin, source_pin, pause):
    budget = base.initialize()["default"]
    import pimc_v2 as v
    completed = 0
    check = lambda: guard(pause)
    if kind == "score":
        import pimc_quality_eval as study
    try:
        guard(pause, starting=True)
        with TemporaryDirectory(dir=LAB) as tmp, closing(v.Worker(
                base.MODEL, budget, Path(tmp), "below_normal")) as w:
            base.open_hosts(w)
            for i, case in cases:
                guard(pause, starting=True)
                w.profile.samples.clear()
                try:
                    if kind == "capture":
                        result = capture(w, case, check)
                    else:
                        job = read(outfile("capture", i), source_pin)
                        require(job["case"] == case, "Wrong frozen case")
                        root, probs = load_root(w, job)
                        result = study.score(w, root, probs, job, check)
                        result.update(case=case, input_sha=base.t.digest(outfile("capture", i)))
                except Paused:
                    raise
                except Exception as exc:
                    raise RuntimeError(f"{kind} case {i} seed {case['index']}") from exc
                atomic(outfile(kind, i), dict(result, pin=pin))
                completed += 1
    except Paused as exc:
        return completed, str(exc)
    return completed, None


def publish_plan(kind, cfg):
    f = LAB / f"{kind}.json"
    if not f.exists():
        base.publish(f, cfg)
    require(json.loads(f.read_bytes()) == cfg, "Manifest mismatch")
    return base.checksum(cfg)


def run(args, pause):
    guard(pause, starting=True)
    require(args.workers <= capacity(), "Wait for GA handoff before scaling")
    print(datetime.now().isoformat(), args.kind, args.workers, base.resources(), flush=True)
    src = Path(__file__).resolve()
    if args.kind == "capture":
        cases = select()
        cfg = dict(cases=cases, archive=base.t.digest(ARCHIVE), collector=base.t.digest(src),
                   host=base.t.PINS, model=base.MODEL_SHA, salt=SALT)
    else:
        cfg = json.loads((LAB / "capture.json").read_bytes())
        cases = cfg["cases"]
        require(cfg["archive"] == base.t.digest(ARCHIVE) and cfg["collector"] == base.t.digest(src)
                and cfg["host"] == base.t.PINS and cfg["model"] == base.MODEL_SHA, "Changed collection")
        for name in ("first", "second"):
            require(base.protocol(name, 8) == json.loads((base.OUT / (name+"ticket")/"protocol.json").read_bytes()),
                    "Inference bindings changed")
    source_pin = publish_plan("capture", cfg)
    pin = source_pin
    if args.kind == "score":
        import pimc_quality_eval as study
        files = [outfile("capture", i) for i in range(len(cases))]
        pin = publish_plan("score", dict(source=source_pin, files=[base.t.digest(p) for p in files],
                            comparison=base.t.digest(Path(study.__file__)), settings=study.settings()))
    todo = []
    for i, case in enumerate(cases):
        out = outfile(args.kind, i)
        if out.exists():
            require(read(out, pin)["case"] == case, "Case mismatch")
        else:
            todo.append((i, case))
    total = len(cases)-len(todo)
    if args.take:
        todo = todo[:args.take]
    print(args.kind, pin, total, "done, starting", len(todo), flush=True)
    size = 8 if args.kind == "capture" else 3
    work = iter([todo[i:i+size] for i in range(0,len(todo),size)])
    minimum = base.resources()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        active = set()
        try:
            while True:
                if not (LAB / "STOP").exists():
                    while len(active) < args.workers and (batch := next(work, None)):
                        guard(pause, starting=True)
                        active.add(pool.submit(block, args.kind, batch, pin, source_pin, pause))
                if not active:
                    break
                done, active = wait(active, timeout=2, return_when=FIRST_COMPLETED)
                minimum = list(map(min, minimum, base.resources()))
                for future in done:
                    n, stop = future.result()
                    total += n
                    if stop:
                        raise Paused(stop)
                    if total % 16 < size:
                        print(args.kind, total, "minimum free GiB", minimum, flush=True)
        except BaseException:
            (LAB/"STOP").touch(exist_ok=True)
            raise
    print(args.kind, total, "finished", minimum, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("capture", "score"))
    parser.add_argument("--workers", type=int, choices=range(1,7), default=1)
    parser.add_argument("--take", type=int, choices=range(1,257))
    args = parser.parse_args()
    base.initialize()
    pause = base.PAUSE.read_bytes()
    require(pause.startswith(b"Manual pause requested at v21618"), "Expected the original main pause")
    guard(pause, starting=True)
    LAB.mkdir(exist_ok=True)
    require(LAB.resolve() == LAB, "Unexpected lab directory")
    lock = LAB / "active.lock"
    lock.mkdir()
    try:
        run(args, pause)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
