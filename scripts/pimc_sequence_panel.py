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


def manifest(start, cutoff, workers=1):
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
    return dict(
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


def out(i):
    return LAB / f"case-{i:03d}.z"


def input_row(i, cfg):
    p = q.outfile("capture", i)
    require(base.t.digest(p) == cfg["inputs"][i], "Changed private root")
    return q.read(p, CAPTURE)


def guard(pause, cutoff, starting=False):
    if (
        time.time() >= cutoff - (60 if starting else 0)
        or (LAB / "STOP").exists()
        or (q.LAB / "STOP").exists()
        or base.PAUSE.read_bytes() != pause
    ):
        raise q.Paused("Reservation ended or state changed")
    disk, ram, commit = base.resources()
    if disk < 23.59 or min(ram, commit) < 7.45:
        raise q.Paused("Insufficient headroom")


def block(batch, cfg, pause):
    inputs.isolate()
    budget = base.initialize()["default"]
    import pimc_public_sequence as seq
    import pimc_v2 as v

    def check():
        guard(pause, cfg["cutoff"])

    pin = base.checksum(cfg)
    guard(pause, cfg["cutoff"], True)
    with (
        TemporaryDirectory(dir=LAB) as tmp,
        closing(v.Worker(base.MODEL, budget, Path(tmp), "below_normal")) as w,
    ):
        base.open_hosts(w)
        for i in batch:
            guard(pause, cfg["cutoff"], True)
            job = input_row(i, cfg)
            w.profile.samples.clear()
            root, _ = q.load_root(w, job)
            try:
                result = seq.score(w, root, job, check)
            except Exception as exc:
                raise RuntimeError(f"Case {i} failed") from exc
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--until",
        type=datetime.fromisoformat,
        required=True,
        help="End of a new, coordinated CPU reservation including the UTC offset",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    args = parser.parse_args()
    end = args.until
    require(end.tzinfo is not None, "A timezone is required")
    cutoff = end.timestamp() - 180
    require(
        time.time() > q.LIMIT + 180 and size_at(time.time(), cutoff),
        "The original PIMC slot was released to REG-08. Supply a new reservation.",
    )
    inputs.isolate()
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
