"""One private CPU allocation for PIMC-04 on the frozen PIMC-02 roots."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
from datetime import datetime
import json
import multiprocessing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_boss_panel as previous
import pimc_private_inputs as inputs
import pimc_repro_guard as shared

q = previous.q
base, require = q.base, q.require
LAB = base.t.ART / "pimc-sequence-v22016"
CAPTURE = "fdfd459ed572294705ebb01abb380d899a4fb83a202b58d4da092fcab0540f62"
SCORE = "4d0cdd3ebfd50b0dea3df8800e59b5426bef0b813adf337056e53a8aea0956f5"


def size_at(start, cutoff):
    # Keep the original three-minute exit margin outside the work window.
    for remaining, n in ((390, 256), (210, 128), (140, 64)):
        if cutoff - start > remaining:
            return n
    return 0


def verified_trace(folder):
    """The interrupted routing panel stays locked. Only the diagnostic is eligible."""
    import pimc_boss_repro as repro

    require(
        Path(folder).name == folder and folder not in ("", ".", ".."),
        "Use a diagnostic directory name",
    )
    path = repro.LAB / folder
    require(path.resolve(strict=True) == path, "Unexpected replay location")
    complete = json.loads((path / "complete.json").read_bytes())
    original = complete["inputs"]
    require(
        original["boss"] == inputs.BOSS and set(complete["modes"]) == {"cold", "warm"},
        "Require one complete cold and warm replay",
    )
    results = []
    for mode in ("cold", "warm"):
        f = path / (mode + ".json")
        base.t.verify(f, complete["modes"][mode])
        r = json.loads(f.read_bytes())
        require(
            r["mode"] == mode
            and r["seed"] == repro.TARGET
            and r["preceding"] == (repro.preceding() if mode == "warm" else [])
            and r["protocol"] == inputs.BOSS
            and r["inputs"] == original
            and r["result"] == "matched"
            and not r["limits"]
            and r["source"] == base.t.digest(Path(repro.__file__))
            and r["guard"] == base.t.digest(Path(shared.__file__)),
            "Prefix unresolved or replay code changed",
        )
        results.append(r)
    require(
        results[0]["checksum"] == results[1]["checksum"]
        and results[0]["frames"] == results[1]["frames"],
        "Replay changed with host history",
    )
    return dict(folder=folder, sha=base.t.digest(path / "complete.json"), inputs=original)


def manifest(start, cutoff, workers=1, *, trace=None):
    require(type(workers) is int and 1 <= workers <= 6, "Invalid CPU allocation")
    binding = inputs.binding()
    import pimc_quality_eval as study
    import pimc_public_sequence as seq

    n = size_at(start, cutoff)
    require(n, "No time for the preset pilot")
    capture = json.loads((q.LAB / "capture.json").read_bytes())
    # This file holds input hashes and settings. It has no scored outcomes.
    score = json.loads((q.LAB / "score.json").read_bytes())
    require(
        base.checksum(capture) == CAPTURE
        and base.checksum(score) == SCORE
        and score["source"] == CAPTURE
        and score["comparison"] == base.t.digest(Path(study.__file__))
        and capture["collector"] == base.t.digest(Path(q.__file__))
        and capture["host"] == base.t.PINS
        and capture["model"] == base.MODEL_SHA
        and capture["archive"] == base.t.digest(q.ARCHIVE),
        "Changed public inputs",
    )
    cfg = dict(
        id="PIMC-04",
        binding=binding,
        workers=workers,
        size=n,
        reservation=start,
        cutoff=cutoff,
        model=base.MODEL_SHA,
        runtime=base.t.PINS,
        capture=CAPTURE,
        input_manifest=SCORE,
        inputs=score["files"][:n],
        sources={p.name: base.t.digest(p) for p in (Path(__file__), Path(seq.__file__))},
        worlds=seq.WORLDS,
        screen=seq.GAIN,
        salt=seq.SALT,
    )
    if trace is not None:
        require(workers == 1, "Only one worker may share the machine with training")
        proof = verified_trace(trace)
        require(proof["inputs"] == binding, "Different player between diagnostic and pilot")
        cfg["trace"] = {k: proof[k] for k in ("folder", "sha")}
        cfg["sources"][Path(shared.__file__).name] = base.t.digest(Path(shared.__file__))
    return cfg


def out(i):
    return LAB / f"case-{i:03d}.z"


def input_row(i, cfg):
    p = q.outfile("capture", i)
    require(base.t.digest(p) == cfg["inputs"][i], "Changed private root")
    return q.read(p, CAPTURE)


def guard(pause, cutoff, starting=False, *, temporary=None, force=False):
    if (
        time.time() >= cutoff - (60 if starting else 0)
        or (LAB / "STOP").exists()
        or (q.LAB / "STOP").exists()
    ):
        raise q.Paused("Reservation ended or state changed")
    if isinstance(pause, shared.Live):
        return shared.check(pause, temporary, starting=starting, force=force)
    if base.PAUSE.read_bytes() != pause:
        raise q.Paused("Manual pause changed")
    disk, ram, commit = base.resources()
    if disk < 23.59 or min(ram, commit) < 7.45:
        raise q.Paused("Insufficient headroom")


def block(batch, cfg, pause, *, end=None):
    inputs.isolate()
    budget = base.initialize()["default"]
    import pimc_public_sequence as seq
    import pimc_v2 as v

    cutoff = cfg["cutoff"] if end is None else end

    def check():
        guard(pause, cutoff, temporary=Path(tmp))

    pin = base.checksum(cfg)
    guard(pause, cutoff, True)
    with (
        TemporaryDirectory(dir=LAB) as tmp,
        closing(v.Worker(base.MODEL, budget, Path(tmp), "below_normal")) as w,
    ):
        guard(pause, cutoff, True)
        base.open_hosts(w)
        guard(pause, cutoff, temporary=Path(tmp), force=True)
        for i in batch:
            check()
            if time.time() >= cutoff - 60:
                raise q.Paused("No time for another root")
            job = input_row(i, cfg)
            w.profile.samples.clear()
            root, _ = q.load_root(w, job)
            try:
                result = seq.score(w, root, job, check)
            except q.Paused:
                raise
            except Exception as exc:
                raise RuntimeError(f"Case {i} failed") from exc
            check()
            q.atomic(out(i), dict(result, pin=pin, index=i))
    return len(batch)


def blocks(cfg, pause, chunks):
    if cfg["workers"] == 1:
        for batch in chunks:
            yield block(batch, cfg, pause)
        return
    with ProcessPoolExecutor(
        max_workers=cfg["workers"], mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        active = set()
        try:
            while True:
                guard(pause, cfg["cutoff"], True)
                while len(active) < cfg["workers"] and (batch := next(chunks, None)):
                    active.add(pool.submit(block, batch, cfg, pause))
                if not active:
                    break
                finished, active = wait(active, timeout=2, return_when=FIRST_COMPLETED)
                for f in finished:
                    yield f.result()
        except BaseException:
            (LAB / "STOP").touch(exist_ok=True)
            raise


def run(cfg, pause):
    base.publish(LAB / "protocol.json", cfg)
    n = cfg["size"]
    count = 0
    minimum = base.resources()
    chunks = (list(range(i, min(i + 8, n))) for i in range(0, n, 8))
    print("Selected", n, "roots", base.checksum(cfg), minimum, flush=True)
    try:
        for completed in blocks(cfg, pause, chunks):
            count += completed
            minimum = list(map(min, minimum, base.resources()))
            if count % 32 == 0:
                print("Verified", count, minimum, flush=True)
        guard(pause, cfg["cutoff"])
        require(
            count == n and cfg == manifest(cfg["reservation"], cfg["cutoff"], cfg["workers"]),
            "Incomplete or changed pilot",
        )
    except BaseException:
        (LAB / "STOP").touch(exist_ok=True)
        raise
    print("Complete", count, minimum, flush=True)


def verified_prefix(cfg):
    """Resume only a complete consecutive prefix after a resource deferral."""
    require(
        not (LAB / "STOP").exists() and not any(LAB.glob("*.partial")), "Private stop or torn file"
    )
    files = {p.name for p in LAB.glob("case-*.z")}
    count = len(files)
    require(
        count <= cfg["size"] and files == {out(i).name for i in range(count)},
        "Noncontiguous results",
    )
    pin = base.checksum(cfg)
    for i in range(count):
        row = q.read(out(i), pin)
        require(
            row["index"] == i and row["case"] == input_row(i, cfg)["case"], "Changed result prefix"
        )
    return count


def live_blocks(args, cutoff):
    require(args.workers == 1 and args.replay, "One worker and completed prefix replay required")
    if not shared.enough_history():
        return
    live = shared.acquire(args.live_pid)
    base.initialize()
    guard(live, cutoff, True)
    if args.resume:
        require(LAB.is_dir() and LAB.resolve() == LAB, "Missing private trial")
    else:
        LAB.mkdir()
    require(LAB.resolve() == LAB, "Unexpected output path")
    lock = LAB / "active.lock"
    lock.mkdir()
    try:
        path = LAB / "protocol.json"
        if args.resume:
            cfg = json.loads(path.read_bytes())
            require(
                not (LAB / "complete.json").exists()
                and cfg == manifest(cfg["reservation"], cfg["cutoff"], trace=args.replay),
                "Completed or changed run",
            )
        else:
            cfg = manifest(time.time(), cutoff, trace=args.replay)
            base.publish(path, cfg)
        count = verified_prefix(cfg)
        size = cfg["size"]
        print("Selected", size, "starting at", count, "protocol", base.checksum(cfg), flush=True)
        receipt = LAB / datetime.now().strftime("session-%Y%m%d-%H%M%S-%f.json")
        initial = count
        outcome = "error"
        try:
            while count < size:
                guard(live, cutoff, True)
                if not shared.enough_history():
                    raise q.Paused("Insufficient recent margin for next block")
                batch = range(count, min(count + 8, size))
                count += block(batch, cfg, live, end=cutoff)
                guard(live, cutoff, force=True)
                print("Verified", count, live.usage.summary(), flush=True)
            require(
                verified_prefix(cfg) == size
                and cfg == manifest(cfg["reservation"], cfg["cutoff"], trace=args.replay),
                "Changed pilot inputs or outputs",
            )
            base.publish(LAB / "complete.json", dict(pin=base.checksum(cfg), size=size))
            outcome = "complete"
        except q.Paused as exc:
            outcome = str(exc)
            print("Deferred", outcome, flush=True)
        except BaseException:
            (LAB / "STOP").touch(exist_ok=True)
            raise
        finally:
            base.publish(
                receipt,
                dict(
                    pin=base.checksum(cfg),
                    start=initial,
                    cutoff=cutoff,
                    count=len(list(LAB.glob("case-*.z"))),
                    outcome=outcome,
                    usage=live.usage.summary(),
                ),
            )
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--until",
        type=datetime.fromisoformat,
        required=True,
        help="End of a new, coordinated CPU reservation including the UTC offset",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--live-pid", type=int)
    parser.add_argument(
        "--replay", help="Directory name of the verified cold and warm reproduction"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue a deferred private live pilot"
    )
    args = parser.parse_args()
    end = args.until
    require(end.tzinfo is not None, "A timezone is required")
    cutoff = end.timestamp() - 180
    require(
        time.time() > q.LIMIT + 180
        and (size_at(time.time(), cutoff) or (args.resume and cutoff > time.time() + 60)),
        "The original PIMC slot was released to REG-08. Supply a new reservation.",
    )
    inputs.isolate()
    if args.live_pid is not None:
        live_blocks(args, cutoff)
        return
    require(not args.resume and not args.replay, "Live arguments require a supervisor")
    base.initialize()
    import psutil

    pause = base.PAUSE.read_bytes()
    require(
        pause.startswith(b"Manual pause requested") and q.capacity() == 6,
        "No exclusive reservation",
    )
    inputs.inactive_panel()
    require(
        not any(
            (p.info["name"] or "").lower() == "dotnet.exe" for p in psutil.process_iter(["name"])
        ),
        "Machine busy",
    )
    guard(pause, cutoff, True)
    cfg = manifest(time.time(), cutoff, args.workers)
    LAB.mkdir()
    require(LAB.resolve() == LAB, "Unexpected lab directory")
    lock = LAB / "active.lock"
    lock.mkdir()
    try:
        run(cfg, pause)
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
