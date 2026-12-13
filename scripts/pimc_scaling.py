"""PIMC-06. Private CPU pilot with one durable receipt per paired world."""
import argparse
from collections import defaultdict
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean
import sys
from tempfile import TemporaryDirectory
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pimc_quality as q
import pimc_scaling_host as host

base, require = q.base, q.require
LAB = base.t.ART / "pimc-scaling-v22016"
ARCHIVE = HERE.parent / "docs/evidence/pimc-quality-v22016.json"
ARMS = ("sampled", "greedy", "1x", "4x", "16x")
K = 4


def select(rows):
    selected = []
    for stage in q.STAGES:
        pool = []
        for i, row in enumerate(rows):
            if row["case"]["stage"] != stage:
                continue
            group = row["outcomes"][row["moves"]["sampled"]]
            require(len(group) == 32, "Bad screen size")
            if any(type(x["alive"]) is not bool for x in group):
                continue
            hits = sum(x["alive"] for x in group)
            tie = base.checksum(["PIMC-06", row["case"]["digest"]])
            pool.append((max(0, 7-hits, hits-25), tie, i, hits))
        require(len(pool) >= K, "Incomplete stratum")
        for _, _, i, hits in sorted(pool)[:K]:
            selected.append(dict(i=i, screen=hits, **rows[i]["case"]))
    for key in ("index", "digest"):
        require(len({x[key] for x in selected}) == len(selected), "Duplicate position or game")
    return [selected[j + K*s] for j in range(K) for s in range(len(q.STAGES))]


def panel():
    pins = json.loads(ARCHIVE.read_bytes())["pins"]
    capture, score = [json.loads((q.LAB / (k+".json")).read_bytes()) for k in ("capture", "score")]
    require(base.checksum(capture) == pins["capture"] == score["source"] and
            base.checksum(score) == pins["score"] and capture["model"] == base.MODEL_SHA, "Source mismatch")
    ordered, rows = hashlib.sha256(), []
    for i, case in enumerate(capture["cases"]):
        path = q.outfile("score", i)
        ordered.update(bytes.fromhex(base.t.digest(path)))
        row = q.read(path, pins["score"])
        require(row["case"] == case and row["input_sha"] == score["files"][i], "Wrong position")
        rows.append(row)
    require(len(rows) == 256 and ordered.hexdigest() == pins["results"], "Changed selection outcomes")
    cases = select(rows)
    for c in cases:
        c["input"] = score["files"][c["i"]]
    return dict(cases=cases, source=pins, recipe=base.t.digest(Path(__file__)))


def scaled(budget, factor):
    return replace(budget, halving_schedule=tuple((a, n*factor) for a, n in budget.halving_schedule),
                   extra_worlds=budget.extra_worlds*factor)


def streams(seed, digest, mode):
    values = {kind: [seed("PIMC-06/"+mode+"/"+kind, digest, j) for j in range(16)]
              for kind in ("entry", "policy")}
    all_ids = [x for group in values.values() for x in group]
    excluded = {seed("PIMC-02/holdout", digest, j) for j in range(32)}
    excluded.update(seed("PIMC-06/"+other+"/"+k, digest, j)
                    for other in ("calibrate", "pilot") if mode != other
                    for k in values for j in range(16))
    require(len(set(all_ids)) == 32 and excluded.isdisjoint(all_ids), "Seed overlap")
    return values


def play(w, live, root, arm, ids, j, check):
    import numpy as np
    import pimc_v2 as v
    import psutil
    from ppo_actor import combat_active, distribution, MAX_EPISODE

    lane, = w.search_lanes()
    processes = [psutil.Process(pid) for pid in (os.getpid(), live.game._game.process.pid,
                                                 lane.game._game.process.pid)]

    def cpu():
        return sum(sum(p.cpu_times()[:2]) for p in processes)

    start, before = time.perf_counter(), cpu()
    game = live.game
    ep = deepcopy(root.episode)
    ticket = live.restore(root, ids["entry"][j])
    row = root.row
    rng = np.random.default_rng(ids["policy"][j])
    budget = scaled(w.budget, int(arm[:-1])) if arm.endswith("x") else None
    trace, work, skipped, decisions = [], [], 0, []
    original = lane.rpc
    forbidden = set(ids["entry"] + ids["policy"])

    def restore(cmd):
        if cmd["cmd"] == "pimc_v2_restore":
            require(cmd["world_seed"] not in forbidden, "Search seed overlap")
            if game._game.history:
                cmd = dict(cmd, past=dict(entry=ids["entry"][j], actions=game._game.history))
            if time.monotonic() >= restore.next_check:
                check()
                restore.next_check = time.monotonic() + 1
        return original(cmd)

    restore.next_check = 0
    lane.rpc = restore
    try:
        for step in range(min(512, MAX_EPISODE-ep.steps)):
            check()
            logits, value, _ = w.inference.run([row])[0]
            probs = distribution(logits)
            sampled = int(rng.choice(len(probs), p=probs))
            move = int(logits.argmax()) if arm == "greedy" else sampled
            current = replace(v.Root.capture(game, row, ep, None, root.prefix), save_json=root.save_json)
            if step == 0:
                require(current.digest == root.digest, "Entry mismatch")
            if budget and v.eligible(game, probs, budget):
                if (game._state.get("act1_search_support") or {}).get("draw_knowledge_risks"):
                    skipped += 1
                else:
                    v.public_draw_count(current.public)
                    w.profile.samples.clear()
                    move, scores, rounds, _ = v.search(
                        current, probs, value, budget, [lane], w.inference, w.executor, w.profile,
                        baseline=sampled)
                    decisions.append([step, base.checksum([scores, rounds, int(move)])])
                    sims = sum(len(r["candidates"])*len(r["world_indices"]) for r in rounds)
                    work.append((sims, len(w.profile.samples["engine_ms"]), sum(w.profile.samples["search_ms"])))
                    w.profile.samples.clear()
            trace.append([current.digest, sampled, int(move)])
            game.step(ticket, move)
            ep.steps += 1
            ep.observe(game, was_in_combat=True)
            terminal = game.phase == "game_over"
            if terminal or not combat_active(game):
                player = game._state.get("player") or {}
                alive = bool(not terminal or ep.won)
                return dict(alive=alive, hp=int(player["hp"]) if alive else 0,
                            left=len(player.get("potions") or ()),
                            used=sum(c.get("action") == "use_potion" for c in game._game.history),
                            trace=trace, decisions=decisions, skipped=skipped, searches=len(work),
                            sims=sum(x[0] for x in work),
                            sim_steps=sum(x[1] for x in work), search_ms=sum(x[2] for x in work),
                            cpu=cpu()-before, seconds=time.perf_counter()-start)
            ticket, row = live.features()
        raise ValueError("Fight censored")
    finally:
        lane.rpc = original


def validate(row, key):
    require(row["key"] == key and set(row["arms"]) == set(ARMS), "Receipt identity")
    for name, a in row["arms"].items():
        require(type(a["alive"]) is bool and a["trace"] and a["trace"][0][0] == key["digest"]
                and (a["alive"] or a["hp"] == 0)
                and all(type(a[k]) is int and a[k] >= 0 for k in
                        ("hp", "left", "used", "searches", "sims", "sim_steps", "skipped"))
                and all(math.isfinite(a[k]) and a[k] >= 0 for k in ("cpu", "seconds", "search_ms"))
                and len(a["decisions"]) == a["searches"]
                and (a["searches"] > 0) == name.endswith("x"), "Invalid arm")
        if a["decisions"]:
            require(a["decisions"][0][0] == 0, "Opening search missing")
        if name == "sampled":
            require(all(x == y for _, x, y in a["trace"]), "Wrong sampled policy")
    for a, b in combinations(row["arms"].values(), 2):
        for i, (x, y) in enumerate(zip(a["trace"], b["trace"])):
            require(x[:2] == y[:2], "Different public prefix or policy stream")
            if a["searches"] and b["searches"]:
                require((i in dict(a["decisions"])) == (i in dict(b["decisions"])), "Unequal eligibility")
            if x[2] != y[2]:
                break
        else:
            require(all(a[k] == b[k] for k in ("trace", "alive", "hp", "left", "used")), "Unequal replay")


def publish(path, data):
    raw = base.encode(dict(data=data, sha=base.checksum(data)))
    tmp = path.with_suffix("."+uuid.uuid4().hex+".partial")
    with tmp.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    require(not path.exists(), "Duplicate receipt")
    tmp.rename(path)


def read(path):
    doc = json.loads(path.read_bytes())
    require(doc["sha"] == base.checksum(doc["data"]), "Corrupt receipt")
    return doc["data"]


def guard(deadline, pause):
    require(time.time() < deadline-60 and not (LAB/"STOP").exists(), "Reservation ended")
    base.t.verify(base.PAUSE, pause)
    disk, ram, commit = base.resources()
    require(disk >= 17.8 and min(ram, commit) >= 7.45, "Resource guard")


def collect(args, chunk, cfg, cancel):
    def check():
        require(not cancel.is_set(), "Other worker stopped")
        guard(args.deadline, args.pause)

    if cancel.is_set():
        return
    budget = host.configure(args.host)
    import pimc_v2 as v
    check()
    with TemporaryDirectory(dir=LAB) as tmp, closing(v.Worker(
            base.MODEL, budget, Path(tmp), "below_normal")) as w:
        base.open_hosts(w)
        w.game.reset("PIMC-06-WARMUP")
        require(w.game._game.process.pid != w.search_lanes()[0].game._game.process.pid, "Shared host")
        live = v.Lane(w.game, v.Profile())
        for path, key, case in chunk:
            check()
            base.t.verify(q.outfile("capture", case["i"]), case["input"])
            job = q.read(q.outfile("capture", case["i"]), cfg["source"]["capture"])
            require(job["case"] == {k: case[k] for k in job["case"]} and
                    job["case"]["digest"] == key["digest"], "Wrong source")
            root, probs = q.load_root(w, job)
            if args.mode == "calibrate":
                choice, _, rounds, gate = v.search(
                    root, probs, job["value"], budget, w.search_lanes(), w.inference, w.executor,
                    w.profile, baseline=job["baseline"])
                require(choice == job["standard"] and gate == job["gate"] and
                        json.loads(json.dumps(rounds)) == job["rounds"], "Standard replay mismatch")
            ids = streams(v.world_seed, root.digest, args.mode)
            offset = (case["i"]+key["j"]) % len(ARMS)
            arms = {}
            for arm in ARMS[offset:]+ARMS[:offset]:
                live.profile.samples.clear()
                arms[arm] = play(w, live, root, arm, ids, key["j"], check)
            row = dict(key=key, arms=arms)
            validate(row, key)
            check()
            publish(path, row)
            print(path.name, round(sum(a["seconds"] for a in arms.values()), 2), flush=True)


def tasks(cfg, mode):
    pin = base.checksum(cfg)
    for j in range(16 if mode == "pilot" else 1):
        for i, c in enumerate(cfg["cases"] if mode == "pilot" else cfg["cases"][:4]):
            key = dict(pin=pin, mode=mode, digest=c["digest"], j=j)
            yield LAB/mode/f"{i:02}-{j:02}.json", key, c


def audit_searches(rows):
    seen = {}
    repeats = 0
    for _, row in rows:
        for arm, a in row["arms"].items():
            for step, proof in a["decisions"]:
                digest, baseline, _ = a["trace"][step]
                key = arm, digest, baseline
                repeats += key in seen
                require(seen.setdefault(key, proof) == proof, "Search varies with hidden world")
    return repeats


def summary(rows, draws=4096):
    result = dict(repeated_public_searches=audit_searches(rows))
    for arm in ARMS:
        group = [row["arms"][arm] for _, row in rows]
        result[arm] = {k: fmean(x[k] for x in group) for k in
                       ("alive", "seconds", "cpu", "searches", "sims", "sim_steps", "search_ms", "skipped")}
    positions = defaultdict(list)
    for c, row in rows:
        positions[c["stage"], c["index"]].append(row["arms"])
    strata = [[key for key in positions if key[0] == s] for s in q.STAGES]
    rng = random.Random(606)
    samples = [[k for group in strata for k in rng.choices(group, k=len(group))] for _ in range(draws)]
    for ref, arm in combinations(ARMS, 2):
        metrics = result[arm+"-"+ref] = {}
        for metric in ("alive", "hp", "used", "left", "cpu"):
            values = {}
            for k, group in positions.items():
                deltas = [r[arm][metric]-r[ref][metric] for r in group
                          if metric in ("alive", "cpu") or (r[arm]["alive"] and r[ref]["alive"])]
                values[k] = (sum(deltas), len(deltas))

            def estimate(keys):
                n = sum(values[k][1] for k in keys)
                return sum(values[k][0] for k in keys)/n if n else None

            boot = sorted(x for keys in samples if (x := estimate(keys)) is not None)
            n = len(boot)
            metrics[metric] = dict(delta=estimate(positions), pairs=sum(v[1] for v in values.values()),
                                   positions=sum(v[1] > 0 for v in values.values()), valid_draws=n,
                                   ci=[boot[n//40], boot[39*n//40]] if n == draws else None)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("stage", "plan", "calibrate", "pilot", "report"))
    parser.add_argument("--until", type=datetime.fromisoformat)
    parser.add_argument("--pause")
    parser.add_argument("--host")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    if args.mode == "report":
        cfg = read(LAB/"plan.json")
        rows = []
        for path, key, c in tasks(cfg, "pilot"):
            row = read(path)
            validate(row, key)
            rows.append((c, row))
        print(json.dumps(summary(rows), indent=2))
        return
    require(args.until and args.until.tzinfo and args.pause, "Need a released window and STOP hash")
    args.deadline = args.until.timestamp()
    base.t.configure()
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for p in psutil.process_iter(["name", "cmdline"]):
        if (p.info["name"] or "").lower().startswith("python"):
            require(not any(k in " ".join(p.info["cmdline"] or []) for k in
                            ("ppo_long.py", "ppo_timed.py", "ppo_learner.py")), "Training active")
    guard(args.deadline, args.pause)
    if args.mode == "stage":
        return host.stage()
    require(args.host, "Need pinned isolated host")
    base.t.verify(host.BUILD/"runtime.json", args.host)
    cfg = panel()
    paths = [p for p in base.t.CODE.iterdir() if p.suffix in (".py", ".pyx", ".pyd", ".dll", ".json", ".gz")
             and not p.name.startswith("test_")]
    paths.extend(HERE/f"pimc_{s}.py" for s in ("budget_panel", "budget_variants", "quality",
                                               "scaling_host", "teacher_fast18b", "ticket_host"))
    paths.extend((HERE.parent/"src/sts2rl").glob("*.py"))
    cfg.update(host=args.host, python=sys.version, code={str(p.relative_to(HERE.parent)): base.t.digest(p)
                                                       for p in paths})
    LAB.mkdir(exist_ok=True)
    require(LAB.resolve() == LAB, "Unexpected lab path")
    lock = LAB/"active.lock"
    lock.mkdir()
    try:
        run(args, cfg)
    finally:
        lock.rmdir()


def run(args, cfg):
    plan = LAB/"plan.json"
    if args.mode == "plan" and not plan.exists():
        publish(plan, cfg)
    require(read(plan) == cfg, "Changed experiment")
    if args.mode == "plan":
        print(base.checksum(cfg), [c["screen"] for c in cfg["cases"]])
        return
    if args.mode == "pilot":
        verify_calibration(cfg)
    (LAB/args.mode).mkdir(exist_ok=True)
    pending = []
    for path, key, c in tasks(cfg, args.mode):
        if path.exists():
            validate(read(path), key)
        else:
            pending.append((path, key, c))
    if pending:
        dispatch(args, cfg, pending)
    completed = [(c, read(path)) for path, key, c in tasks(cfg, args.mode)]
    for (_, row), (_, key, _) in zip(completed, tasks(cfg, args.mode), strict=True):
        validate(row, key)
    print("Repeated public searches", audit_searches(completed))
    print("Mean worker seconds per paired world",
          fmean(sum(a["seconds"] for a in row["arms"].values()) for _, row in completed))
    if args.mode == "calibrate":
        verify_calibration(cfg)


def verify_calibration(cfg):
    later = False
    for path, key, _ in tasks(cfg, "calibrate"):
        row = read(path)
        validate(row, key)
        later |= any(a["searches"] > 1 for a in row["arms"].values())
    require(later, "Calibration did not cover later searches")


def dispatch(args, cfg, pending):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import Manager
    with Manager() as manager, ProcessPoolExecutor(max_workers=args.workers) as pool:
        cancel = manager.Event()
        try:
            size = 1 if args.mode == "calibrate" else 2
            jobs = []
            for i in range(0, len(pending), size):
                jobs.append(pool.submit(collect, args, pending[i:i+size], cfg, cancel))
            for job in as_completed(jobs):
                job.result()
        except BaseException:
            cancel.set()
            for job in jobs:
                job.cancel()
            raise


if __name__ == "__main__":
    main()
