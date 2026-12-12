"""Private PIMC-03 matched games. This runner measures decisions and terminal outcomes only."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
from dataclasses import asdict, replace
import json
import multiprocessing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_quality as q

base, require = q.base, q.require
LAB = base.t.ART / "pimc-boss-v22016-b"
STARTS = (6740000, 6750000)
N = 896
ARMS = ("policy", "standard", "boss")


def order(index):
    return ARMS if index % 2 == 0 else ("policy", "boss", "standard")


def indices():
    return [s+i for i in range(N) for s in STARTS]


def plan():
    standard = base.initialize()["default"]
    return dict(standard=standard, boss=replace(standard, rooms=("Boss",)))


def manifest():
    previous = json.loads(q.ARCHIVE.read_bytes())["design"]
    for name, spec in zip(("first", "second"), previous, strict=True):
        require(base.checksum(base.protocol(name, 8)) == spec["protocol_sha"], "PIMC-01 binding changed")
    return json.loads(base.encode(dict(id="PIMC-03", model=base.MODEL_SHA, runtime=base.t.PINS,
            arms={k: asdict(v) for k,v in plan().items()}, starts=STARTS, per_panel=N,
            sources={p.name:base.t.digest(p) for p in (Path(__file__), Path(q.__file__), q.ARCHIVE)},
            reference=[p["protocol_sha"] for p in previous])))


def verify(row):
    i = row["index"]
    require(row["order"] == list(order(i)) and set(row["arms"]) == set(ARMS), "Wrong search order")
    arms = row["arms"]
    for name, arm in arms.items():
        rec, roots = arm["receipt"], arm["roots"]
        require(rec["seed"] == f"TIME1129_EVAL_{i:07d}" and rec["status"] in ("terminal", "step_limit")
                and type(rec["win"]) is bool and type(rec["a2"]) is bool and (not rec["win"] or rec["a2"]),
                "Invalid terminal receipt")
        require(set(arm["skipped"]) <= {"remembered_draw_order"} and len(roots) <= 3,
                "Dropped search or excess budget")
        require(len({x["step"] for x in roots}) == len(roots) and
                [x["step"] for x in roots] == sorted(x["step"] for x in roots), "Duplicate or unordered decision")
        for r in roots:
            act, floor, room = r["fight"]
            require(name != "policy" and act in (2, 3) and floor > 0 and room in ("Elite","Boss")
                    and (name == "standard" or room == "Boss") and 0 <= r["step"] < rec["steps"]
                    and (r["choice"] != r["baseline"]) == (r["reason"] == "switch")
                    and r["reason"] in ("baseline_best", "switch", "insufficient_gain")
                    and len(r["digest"]) == 64, "Invalid search receipt")
        if not any(r["choice"] != r["baseline"] for r in roots):
            require(rec == arms["policy"]["receipt"], "Identical actions changed the game")
    a,b = (arms[k] for k in ("standard","boss"))
    early = [r for r in a["roots"] if r["fight"][2] == "Elite"]
    if not early:
        # An otherwise eligible elite can have remembered draws. Only the
        # standard arm records those skips, even though neither arm searches.
        require(a["roots"] == b["roots"] and a["receipt"] == b["receipt"]
                and a["skipped"].get("remembered_draw_order", 0) >= b["skipped"].get("remembered_draw_order", 0),
                "Search arms diverged without an elite opportunity")
    else:
        t = early[0]["step"]
        require([r for r in a["roots"] if r["step"] < t] == [r for r in b["roots"] if r["step"] < t],
                "Before the first elite both arms must be identical")
    def changes(arm):
        return [(r["step"],r["choice"],r["digest"]) for r in arm["roots"] if r["choice"] != r["baseline"]]
    if changes(a) == changes(b):
        require(a["receipt"] == b["receipt"], "Unexplained terminal difference")


def play(worker, variants, i, pause):
    import pimc_v2 as v
    prefix = v.PairedPrefix()
    arms = {}
    for key in order(i):
        guard(pause)
        worker.profile.samples.clear()
        worker.budget = variants["standard" if key == "policy" else key]
        kwargs = dict(record=prefix) if key == "policy" else dict(match=prefix)
        receipt, roots, skipped, _ = worker.episode(i, **kwargs)
        summary = [dict(step=r["step"], fight=list(r["fight"]), stage=r["boss_stage"], digest=r["digest"],
                        baseline=int(r["baseline"]), choice=int(r["choice"]), reason=r["switch_gate"]["reason"],
                        trees=sum(len(x["candidates"])*len(x["world_indices"]) for x in r["rounds"]))
                   for r in roots]
        arms[key] = dict(receipt=receipt, roots=summary, skipped=skipped)
    row = dict(index=i, order=list(order(i)), arms=arms)
    verify(row)
    return row


def guard(pause, *, starting=False):
    if (LAB/"STOP").exists():
        raise q.Paused("Private stop")
    q.guard(pause, starting=starting)


def out(i):
    return LAB / f"game-{i}.z"


def block(items, pin, pause):
    variants = plan()
    import pimc_v2 as v
    done = 0
    try:
        guard(pause, starting=True)
        with TemporaryDirectory(dir=LAB) as tmp, closing(v.Worker(
                base.MODEL, variants["standard"], Path(tmp), "below_normal")) as w:
            base.open_hosts(w)
            for i in items:
                guard(pause, starting=True)
                try:
                    row = play(w, variants, i, pause)
                    q.atomic(out(i), dict(row, pin=pin))
                except q.Paused:
                    raise
                except Exception as e:
                    raise RuntimeError(f"Failed PIMC-03 game {i}") from e
                done += 1
    except q.Paused as e:
        return done, str(e)
    return done, None


def run(args, pause):
    cfg = manifest()
    path = LAB/"protocol.json"
    if not path.exists():
        require(not list(LAB.glob("game-*")), "Missing protocol")
        base.publish(path, cfg)
    require(json.loads(path.read_bytes()) == cfg, "Protocol mismatch")
    pin = base.checksum(cfg)
    todo = []
    for i in indices():
        if not out(i).exists():
            todo.append(i)
        else:
            row = q.read(out(i), pin)
            require(row["index"] == i, "Wrong game")
            verify(row)
    total = 2*N - len(todo)
    if args.take:
        todo = todo[:args.take]
    print(pin, total, "finished", len(todo), "scheduled", base.resources(), flush=True)
    jobs = iter([todo[j:j+12] for j in range(0,len(todo),12)])
    minimum = base.resources()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        active = set()
        try:
            while True:
                guard(pause, starting=True)
                while len(active) < args.workers and (batch := next(jobs, None)):
                    active.add(pool.submit(block,batch,pin,pause))
                if not active:
                    break
                finished, active = wait(active, timeout=2, return_when=FIRST_COMPLETED)
                minimum = list(map(min,minimum,base.resources()))
                for f in finished:
                    n, stopped = f.result()
                    total += n
                    if stopped:
                        raise q.Paused(stopped)
                    if total % 192 < 12:
                        print(total, "minimum free GiB", minimum, flush=True)
        except BaseException:
            (LAB/"STOP").touch(exist_ok=True)
            raise
    require(manifest() == cfg, "Changed bindings during panel")
    print("Completed",total,minimum, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=range(1,7),default=1)
    parser.add_argument("--take",type=int,choices=range(1,2*N+1))
    args = parser.parse_args()
    base.initialize()
    import psutil
    pause = base.PAUSE.read_bytes()
    require(pause.startswith(b"Manual pause requested at v21618") and q.capacity() == 6
            and not (q.LAB/"active.lock").exists(), "Wait for exclusive reservation")
    require(not any((p.info["name"] or "").lower() == "dotnet.exe"
                    for p in psutil.process_iter(["name"])), "Other host running")
    guard(pause, starting=True)
    LAB.mkdir(exist_ok=True)
    require(LAB.resolve() == LAB, "Unexpected path")
    lock = LAB/"active.lock"
    lock.mkdir()
    try:
        run(args,pause)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
