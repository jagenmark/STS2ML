"""One precommitted paired greedy screen with an optional second look. No PPO launch."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
from pathlib import Path

import numpy as np
import torch

from . import distill_shards as ds
from .distill_collect import NAME, Dual, Teacher, Worker
from .distill_train import DOMAINS, HEADS, SHAPES_BY_NAME, student_path
from .dual_menu import Addresses
from .native_actor import NativeActor, Staged
from .trace import guard


def lower(k, n):
    """Exact one-sided 98.75% binomial lower limit, including zero discordances."""
    if k == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    coefficients = [math.comb(n, i) for i in range(k, n + 1)]
    for _ in range(55):
        x = (lo + hi) / 2
        tail = math.fsum(c * x**i * (1 - x) ** (n - i) for i, c in enumerate(coefficients, k))
        if tail < 0.0125:
            lo = x
        else:
            hi = x
    return lo


def decision(pairs):
    """Use integer inequalities at both boundaries. Intervals are descriptive per look."""
    n = len(pairs)
    if n not in (192, 384) or any(type(t) is not bool or type(s) is not bool for t, s in pairs):
        raise ValueError("Expected 192 or 384 paired full-game results")
    gain = sum(s and not t for t, s in pairs)
    loss = sum(t and not s for t, s in pairs)
    wins = sum(s for _, s in pairs)
    delta = gain - loss
    verdict = "stop"
    if 100 * wins >= 45 * n:
        if 100 * delta >= -5 * n:
            verdict = "pass"
        elif n == 192 and 100 * delta >= -8 * n:
            verdict = "expand"
    # Project simultaneous Clopper-Pearson bounds for the two discordant cells.
    ci = (lower(gain, n) - (1 - lower(n - loss, n)), (1 - lower(n - gain, n)) - lower(loss, n))
    return dict(
        n=n,
        student=wins / n,
        teacher=(wins - delta) / n,
        delta=delta / n,
        delta_pp=100 * delta / n,
        student_only=gain,
        teacher_only=loss,
        discordant=gain + loss,
        paired_95=ci,
        interval="Clopper-Pearson with Bonferroni for paired discordances",
        decision=verdict,
    )


def check_offline(metrics):
    if (
        not metrics["passed"]
        or any(
            not metrics["policy"][k]["count"] or not metrics["policy"][k]["kl"] <= 0.05
            for k in DOMAINS
        )
        or any(
            not c["count"] or not 0 <= c["rmse"] <= 0.25
            for group in ("public", "privileged")
            for k in HEADS
            for c in [metrics["values"][group][k]]
        )
    ):
        raise ValueError("Offline gates not satisfied")


def predict_student(dual, student, d):
    """Reuse the current Dual episode's projection cache for native staging."""
    if type(dual) is Dual and type(student) is NativeActor:
        cache = getattr(dual, "cache", None)
        if type(cache) is Addresses:
            return student.predict([Staged.accelerated(d, cache)])
    return student.predict([d])


def game(dual, student, seed, i):
    frame = dual.start(seed, i, evaluate=True)
    while not frame.done:
        if frame.steps % 128 == 0:
            guard()
        _, batch, d = dual.observe(frame)
        if student is None:
            logits = dual.teacher.actor.forward(batch)["logits"] + np.asarray(d.event_bias, "f")
        else:
            result = predict_student(dual, student, d)
            if not result.legal.all():
                raise ValueError("Native mask drift")
            logits = result.logits[0]
        if logits.shape != (len(d.menu),) or not np.isfinite(logits).all():
            raise ValueError("Invalid greedy logits")
        frame = dual.step(d.bindings[int(np.argmax(logits))])
    if frame.step_limit or frame.state["decision"] != "game_over":
        raise ValueError("Incomplete paired game")
    return bool(frame.won)


def initialize(root, teachers, path, checksum, dll):
    global worker, student
    worker = Worker(root, teachers)
    if ds.sha(path) != checksum:
        raise ValueError("Student changed during screen")
    student = NativeActor(path.read_bytes())
    if ds.sha(Path(student.dll._name)) != dll:
        raise ValueError("Student DLL changed during screen")


def paired(task):
    i, seed = task
    t, _ = worker.run(game, None, seed, 2 * i)
    s, _ = worker.run(game, student, seed, 2 * i + 1)
    return t, s


def block(pool, out, lock, seeds, offset):
    paths = [(out / f"pair-{i:03d}.json", seed) for i, seed in enumerate(seeds, offset)]
    jobs = {}
    try:
        for i, (path, seed) in enumerate(paths, offset):
            if not path.exists():
                jobs[pool.submit(paired, (i, seed))] = path, seed
        # Commit completed games immediately even if an earlier pair is slow.
        for future in as_completed(jobs):
            path, seed = jobs[future]
            t, s = future.result()
            ds.write_json(path, dict(lock=lock, seed=seed, teacher=t, student=s))
    finally:
        for future in jobs:
            future.cancel()
    for path, seed in paths:
        item = ds.read(path)
        if item["lock"] != lock or item["seed"] != seed:
            raise ValueError("Wrong paired result")
        yield item["teacher"], item["student"]


def screen(root, shape, precision, expand, workers=8, *, student_dir=None):
    root = root.resolve()
    torch.set_num_threads(1)
    guard()
    if torch.version.cuda or torch.version.hip:
        raise RuntimeError("Use CPU Python for the paired screen")
    folder = student_path(root, shape, student_dir)
    selected = ds.read(folder / "selected.json")
    diagnostic = selected.get("export_best") is True and selected["metrics"]["passed"] is False
    if not diagnostic:
        check_offline(selected["metrics"])
    else:
        print("Diagnostic games only. Offline gates failed.", flush=True)
    panels = ds.read(root / "seeds.json")
    if (
        selected != ds.read(folder / "rollback" / "selected.json")
        or panels != ds.seed_manifest()
        or ds.sha(root / "seeds.json") != selected["seeds"]
        or selected["shape"] != shape
        or selected["contract"] != ds.contract()
        or selected["trainer"] != ds.sha(Path(__file__).with_name("distill_train.py"))
        or selected["index"] != ds.sha(root / "fit" / "index.json")
        or set(selected["files"]) != {selected["checkpoint"], "actor-fp32.bin", "actor-bf16.bin"}
        or any(ds.sha(folder / name) != value for name, value in selected["files"].items())
    ):
        raise ValueError("Screen inputs changed after offline selection")
    teacher = Teacher(root / "teacher" / NAME)
    if teacher.teachers != selected["teachers"]:
        raise ValueError("Unmatched teacher")
    student = NativeActor((folder / f"actor-{precision}.bin").read_bytes())
    if student.shape != SHAPES_BY_NAME[shape] or student.bf16 != (precision == "bf16"):
        raise ValueError("Wrong student ABI")
    out = (folder if student_dir is not None or diagnostic else root) / "screen"
    out.mkdir(exist_ok=True)
    lock = dict(
        selection=ds.sha(folder / "selected.json"),
        precision=precision,
        dll=ds.sha(Path(student.dll._name)),
        seeds=selected["seeds"],
        rules=ds.sha(Path(__file__)),
    )
    if not (out / "lock.json").exists():
        ds.write_json(out / "lock.json", lock)
    if ds.read(out / "lock.json") != lock:
        raise ValueError("Screen already frozen for a different selection or precision")
    look = None
    pairs = []
    path = folder / f"actor-{precision}.bin"
    worker_args = (root, teacher.teachers, path, selected["files"][path.name], lock["dll"])
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=worker_args) as pool:
        for name in ("block1", "block2"):
            pairs.extend(block(pool, out, lock, panels["panels"][name], len(pairs)))
            look = decision(pairs)
            if diagnostic:
                look.update(diagnostic=True, offline_passed=False)
            report = out / f"look-{len(pairs)}.json"
            if not report.exists():
                ds.write_json(report, look)
            if ds.read(report) != dict(look, paired_95=list(look["paired_95"])):
                raise ValueError("Paired results changed")
            print(look, flush=True)
            if look["decision"] != "expand" or not expand:
                break
    return look


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--root", type=Path, default=ds.ROOT)
    parser.add_argument("--shape", choices=SHAPES_BY_NAME, default=ds.DEFAULT)
    parser.add_argument("--student-dir", help="Student subdirectory name under root")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument(
        "--expand", action="store_true", help="Allow block two only after a borderline first look"
    )
    args = parser.parse_args()
    options = {} if args.student_dir is None else dict(student_dir=args.student_dir)
    look = screen(args.root, args.shape, args.precision, args.expand, args.workers, **options)
    if look["decision"] == "expand":
        print("Borderline first look. Run with --expand for the second block.")
    return {"pass": 0, "stop": 1, "expand": 2}[look["decision"]]


if __name__ == "__main__":
    raise SystemExit(main())
