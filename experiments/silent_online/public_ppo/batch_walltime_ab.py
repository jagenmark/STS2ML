"""Timed, single-GPU batch-size comparison. With no arguments this only inspects the setup."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, closing
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import psutil

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[2]
ARTIFACTS = REPO / "artifacts"
MAIN = ARTIFACTS / "public-ppo-schema13-v114-main"
WORK = ARTIFACTS / "batch-walltime-ab"
RESERVATION = WORK / "gpu-reserved.json"
ARMS = {"control": (512, 512), "large": (1024, 1024)}
PANEL = 576
HOUR = 3600


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_lines(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.endswith(b"\n"):
                yield json.loads(line)


def latest(folder):
    return max(int(p.stem.split("-")[1]) for p in folder.glob("boundary-*.json"))


def event(run, name, **details):
    row = dict(time=time.time(), event=name, **details)
    print(json.dumps(row), flush=True)
    with (run / "events.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(row), file=stream)


def inspect_main():
    p = psutil.Process(int((MAIN / "supervisor.pid").read_text(encoding="utf-8-sig")))
    cmd = p.cmdline()
    if not any(Path(a).name == "ppo_long.py" for a in cmd) or str(MAIN) not in cmd or "--continue" not in cmd:
        raise RuntimeError("The recorded supervisor is not the active main continuation")
    return p, cmd


def settings():
    p, cmd = inspect_main()
    protocol = read(MAIN / "train/protocol.json")
    if (protocol["schema"], protocol["horizon"], protocol["minibatch"]) != (13, 512, 512):
        raise RuntimeError("The current main configuration no longer matches the planned control")
    return dict(
        main_pid=p.pid,
        boundary=latest(MAIN / "train"),
        half_speed="--half-speed" in cmd,
        gamma=protocol.get("gamma"),
        arms=ARMS,
        hours_per_arm=2,
        eval_seeds=PANEL,
        disk_free_gib=round(shutil.disk_usage(ARTIFACTS).free / 2**30, 2),
        reservations=[str(f) for f in ARTIFACTS.glob("*/gpu-reserved.json")],
    )


def idle():
    for proc in psutil.process_iter(["name", "cmdline"]):
        args = proc.info["cmdline"] or []
        if "python" not in (proc.info["name"] or "").lower():
            continue
        if any(Path(a).name == "ppo_long.py" for a in args) or (
            "learner" in args and any(Path(a).name == "ppo_timed.py" for a in args)
        ):
            raise RuntimeError(f"Training process {proc.pid} still active")


@contextmanager
def main_pause(run, main_proc, main_cmd, main_env):
    stop = MAIN / "STOP"
    tag = f"batch-walltime-ab {run.name} pid={os.getpid()}"
    if stop.exists() or any(ARTIFACTS.glob("*/gpu-reserved.json")):
        raise RuntimeError("An existing stop or GPU reservation owns the handoff")
    with RESERVATION.open("x", encoding="utf-8") as stream:
        json.dump(dict(pid=os.getpid(), run=str(run)), stream)
    owned = False
    try:
        with stop.open("x", encoding="utf-8") as stream:
            stream.write(tag)
        owned = True
        main_proc.wait(timeout=300)
        idle()
        yield
    finally:
        if owned:
            if main_proc.is_running() or stop.read_text(encoding="utf-8") != tag:
                raise RuntimeError("Main handoff needs inspection; reservation retained")
            idle()
            stop.unlink()
            launched_at = time.time()
            initial = latest(MAIN / "train")
            with (run / "main-resume.log").open("a") as out:
                p = subprocess.Popen(
                    main_cmd,
                    env=main_env,
                    cwd=REPO,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW | subprocess.NORMAL_PRIORITY_CLASS,
                )
            (MAIN / "supervisor.pid").write_text(str(p.pid))
            event(run, "main_restarted", pid=p.pid)
            until = time.monotonic() + 300
            while time.monotonic() < until:
                if p.poll() is not None:
                    raise RuntimeError("Main restart failed; inspect main-resume.log")
                metrics = max((MAIN / "train").glob("metrics-*.jsonl"), key=lambda f: f.stat().st_mtime)
                if metrics.stat().st_size:
                    rows = list(json_lines(metrics))
                    if rows and rows[-1]["version"] >= initial and metrics.stat().st_mtime >= launched_at:
                        break
                time.sleep(2)
            else:
                raise RuntimeError("Main progress not verified; reservation retained")
        RESERVATION.unlink()


def train_command(cmd, arm, base, start, duration, first):
    args = list(cmd)
    if "--half-speed" in args:
        args.remove("--half-speed")
    args[args.index(str(MAIN))] = str(arm)
    args[args.index("--seconds") + 1] = str(duration)
    if first:
        i = args.index("--continue")
        args[i : i + 1] = ["--resume-from", str(base), "--resume-generation", str(start)]
    return args


def measured_work(arm, start, end, horizon, minibatch):
    """Count only generations retained after possible emergency rollback."""
    journal = list(json_lines(arm / "segments.jsonl"))
    segments = {r["segment"]: r["generation"] for r in journal if r["event"] == "start"}
    ends = [r for r in journal if r["event"] == "end"]
    count = updates = peak_vram = 0
    cursor = start
    for segment in ends:
        lo = segments[segment["segment"]]
        hi = segment["end_generation"]
        if lo != cursor or hi < lo:
            raise RuntimeError("Discontinuous branch history")
        if hi == lo:
            continue
        file = arm / "train" / f"metrics-{lo}-{segment['segment']}.jsonl"
        for row in json_lines(file):
            if row["version"] >= hi:
                break
            if (
                row["version"],
                row["unique"],
                row["optimizer_steps"],
                row["horizon"],
                row["minibatch"],
                row["epochs"],
            ) != (cursor, 24 * horizon, 48, horizon, minibatch, 2):
                raise RuntimeError("Unexpected rollout or optimizer budget")
            if row.get("pacing_wait_seconds", 0):
                raise RuntimeError("Paced generation in full-speed arm")
            cursor += 1
            count += row["unique"]
            updates += row["optimizer_steps"]
            peak_vram = max(peak_vram, row["vram_peak_reserved"])
        if cursor != hi:
            raise RuntimeError("Missing retained generation")
    if cursor != end:
        raise RuntimeError("Missing final boundary")
    samples = list(json_lines(arm / "ram.jsonl"))
    return dict(
        decisions=count,
        adam_updates=updates,
        peak_reserved_vram_gib=peak_vram / 2**30,
        peak_training_private_gib=max(x["private"] for x in samples) / 2**30,
        min_available_gib=min(x["available"] for x in samples) / 2**30,
        memory_rotations=sum(r["reason"] == "memory" for r in ends),
    )


def timed_process(args, arm, env, out):
    with subprocess.Popen(
        args,
        cwd=REPO,
        env=env,
        stdout=out,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.NORMAL_PRIORITY_CLASS,
    ) as proc:
        try:
            while proc.poll() is None:
                time.sleep(3)
                # Repeated resets before the first durable update indicate the arm cannot fit.
                journal = arm / "segments.jsonl"
                if journal.exists():
                    ends = [r for r in json_lines(journal) if r["event"] == "end"][-2:]
                    if len(ends) == 2 and all(
                        r["reason"] == "memory" and r["start_generation"] == r["end_generation"] for r in ends
                    ):
                        raise RuntimeError("No generation retained across two consecutive memory rotations")
        except BaseException:
            (arm / "STOP").touch()
            proc.wait(timeout=300)
            raise
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, args)


def train_arm(run, name, cmd, env, start):
    h, m = ARMS[name]
    arm = run / name
    checkpoints = []
    origin = time.monotonic()
    for hour in (1, 2):
        idle()
        duration = int(origin + hour * HOUR - time.monotonic())
        if duration < 1:
            raise RuntimeError("No wall-time budget left")
        args = train_command(cmd, arm, run / "start", start, duration, hour == 1)
        event(run, "train", arm=name, hour=hour, seconds=duration)
        with (run / f"{name}-{hour}h.log").open("x") as out:
            timed_process(args, arm, {**env, "PUBLIC_HORIZON": str(h), "PUBLIC_MINIBATCH": str(m)}, out)
        elapsed = time.monotonic() - origin
        folder = arm / "train"
        v = latest(folder)
        previous = checkpoints[-1]["version"] if checkpoints else start
        journal = list(json_lines(arm / "segments.jsonl"))
        completion = [row for row in journal if row["event"] == "end"][-1]
        if (
            v <= previous
            or completion["end_generation"] != v
            or abs(elapsed - hour * HOUR) > 120
            or (arm / "STOP").exists()
        ):
            raise RuntimeError(f"Incomplete or mistimed arm {name} at {elapsed:.1f}s, v{v}")
        protocol = read(folder / "protocol.json")
        if (protocol["horizon"], protocol["minibatch"]) != (h, m):
            raise RuntimeError("Batch settings differ from plan")
        ck = folder / f"v{v}.npz"
        pinned = run / f"{name}-{hour}h-v{v}.npz"
        if ck.exists():
            pinned.hardlink_to(ck)
        point = dict(
            version=v,
            path=str(pinned),
            sha256=sha(ck),
            wall_seconds=elapsed,
            **measured_work(arm, start, v, h, m),
        )
        checkpoints.append(point)
        save(run / f"{name}-checkpoints.json", checkpoints)
    return checkpoints


def evaluate_batch(task):
    from ppo_timed import TimedActor
    from ppo_actor import evaluation_weights

    owner, indices, checkpoint = task
    with tempfile.TemporaryDirectory() as work:
        with closing(TimedActor(owner, Path(work) / "hosts", Path(work))) as actor:
            return actor.evaluate(evaluation_weights(checkpoint, "ema"), seed_indices=indices)


def panel(checkpoint, dest, workers=3):
    from pipeline_state import LANES, actor_lanes

    lanes = actor_lanes(13)
    identity = sha(checkpoint)
    data = read(dest) if dest.exists() else dict(sha256=identity, rows={})
    if data["sha256"] != identity:
        raise RuntimeError("Eval checkpoint identity changed")
    rows = data["rows"]
    for _ in range(3):
        assignments = {}
        for i in range(PANEL):
            seed = f"TIME1129_EVAL_{i:07d}"
            if seed not in rows:
                assignments.setdefault((i % LANES) // lanes, []).append(i)
        if not assignments:
            break
        tasks = [(o, ids, checkpoint) for o, ids in assignments.items()]
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for batch in pool.map(evaluate_batch, tasks):
                for row in batch:
                    if row["status"] == "terminal" or (
                        row["status"] == "step_limit" and row["steps"] == 3000 and not row["win"]
                    ):
                        rows[row["seed"]] = row
                save(dest, data)
    if set(rows) != {f"TIME1129_EVAL_{i:07d}" for i in range(PANEL)}:
        raise RuntimeError(f"Incomplete eval: {dest}")
    return rows


def compare(left, right):
    import numpy as np

    keys = sorted(left)
    if set(left) != set(right) or not keys:
        raise ValueError("Both arms must contain the same seeds")
    samples = np.random.default_rng(576).integers(len(keys), size=(10000, len(keys)))
    out = {}
    for key in ("win", "a1", "a2", "floor"):
        a, b = [np.array([rows[s][key] for s in keys], dtype=float) for rows in (left, right)]
        diff = b - a
        out[key] = dict(
            control_mean=a.mean(),
            large_mean=b.mean(),
            delta=diff.mean(),
            paired_ci95=np.quantile(diff[samples].mean(axis=1), [0.025, 0.975]).tolist(),
            improved=int((diff > 0).sum()),
            worsened=int((diff < 0).sum()),
        )
    return out


def evaluate_run(run):
    manifest = read(run / "manifest.json")
    os.environ.pop("PUBLIC_POISON_MASK", None)
    os.environ.update(manifest["eval_env"])
    start = Path(manifest["checkpoint"])
    if sha(start) != manifest["sha256"]:
        raise RuntimeError("Start checkpoint identity changed")
    baseline = panel(start, run / "start-panel.json")
    panels = {}
    checkpoints = {arm: read(run / f"{arm}-checkpoints.json") for arm in ARMS}
    for arm, points in checkpoints.items():
        if len(points) != 2:
            raise RuntimeError(f"Missing endpoint in {arm}")
        for hour, point in enumerate(points, 1):
            ck = Path(point["path"])
            if sha(ck) != point["sha256"]:
                raise RuntimeError("Endpoint checkpoint identity changed")
            panels[arm, hour] = panel(ck, run / f"{arm}-{hour}h-panel.json")
    results = {}
    for hour in (1, 2):
        left, right = [panels[arm, hour] for arm in ARMS]
        results[str(hour)] = dict(paired=compare(left, right))
        for arm, rows in zip(ARMS, (left, right)):
            point = checkpoints[arm][hour - 1]
            elapsed = point["wall_seconds"]
            gain = compare(baseline, rows)["win"]["delta"]
            results[str(hour)][arm] = dict(
                **point,
                win_pp_gain_per_hour=gain * 100 * 3600 / elapsed,
                decisions_per_second=point["decisions"] / elapsed,
                adam_updates_per_hour=point["adam_updates"] * 3600 / elapsed,
            )
    save(run / "report.json", results)


def promote(run, start, env, *, paused_generation=None):
    from ppo_long import check_boundary

    report = read(run / "report.json")["2"]
    winner = "large" if report["paired"]["win"]["paired_ci95"][0] > 0 else "control"
    source = run / winner / "train"
    target = MAIN / "train"
    end = report[winner]["version"]
    expected_main = start if paused_generation is None else paused_generation
    if latest(target) != expected_main or expected_main >= end or latest(source) != end:
        raise RuntimeError("Promotion boundaries changed")
    check_boundary(source, end)
    if sha(source / f"v{end}.npz") != report[winner]["sha256"]:
        raise RuntimeError("Winner identity changed")
    # Keep the main history and append only the selected branch's training receipts.
    marker = f"boundary-{end}.json"
    files = [source / f"v{end-1}.npz", source / f"v{end}.npz", source / f"opt-{end}.pt",
             *source.glob("metrics-*.jsonl"), *source.glob("episodes-*.jsonl")]
    for path in files:
        dest = target / path.name
        if dest.exists():
            if sha(dest) != sha(path):
                raise RuntimeError(f"Different main file already exists: {dest}")
        else:
            dest.hardlink_to(path)
    save(target / "protocol.json", read(source / "protocol.json"))
    (target / marker).hardlink_to(source / marker)
    check_boundary(target, end)
    h, m = ARMS[winner]
    env.update(PUBLIC_HORIZON=str(h), PUBLIC_MINIBATCH=str(m))
    event(run, "winner_promoted", arm=winner, version=end)


def recover_evaluation(run):
    manifest = read(run / "manifest.json")
    start = manifest["start"]
    supervisor, cmd = inspect_main()
    env = supervisor.environ()
    with main_pause(run, supervisor, cmd, env):
        paused = latest(MAIN / "train")
        evaluate_run(run)
        promote(run, start, env, paused_generation=paused)
        # Preserve the temporary fallback branch without double-counting its
        # episodes/updates on the live dashboard.
        journal = list(json_lines(MAIN / "segments.jsonl"))
        ids = {row["segment"] for row in journal if row["event"] == "start" and row["generation"] >= start}
        archive = run / "fallback-history"
        archive.mkdir(exist_ok=True)
        for segment in ids:
            for path in (MAIN / "train").glob(f"*-{segment}.jsonl"):
                path.rename(archive / path.name)
        event(run, "report_complete", archived_fallback_through=paused)


def run_experiment():
    from ppo_long import copy_boundary

    info = settings()
    if info["reservations"]:
        raise RuntimeError("GPU is reserved")
    main_proc, cmd = inspect_main()
    cmd = [arg for arg in cmd if arg != "--half-speed"]
    if "--private-gib" in cmd:
        cmd[cmd.index("--private-gib") + 1] = "16"
    else:
        cmd.extend(["--private-gib", "16"])
    env = main_proc.environ()
    if env.get("PUBLIC_POISON_MASK"):
        raise RuntimeError("Unexpected main training mask")
    run = WORK / datetime.now().strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True)
    eval_env = {
        k: env[k]
        for k in ("DOTNET_TieredCompilation", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        if k in env
    }
    eval_env.update(
        PUBLIC_MODEL_SCHEMA="13",
        PUBLIC_SCHEMA13_INFERENCE="native",
        PUBLIC_EVAL_SEEDS=str(PANEL),
        PUBLIC_ACTOR_LANES="4",
        PUBLIC_ACT_LIST="seeded",
        PUBLIC_MODEL_WIDTH="256",
        PUBLIC_MODEL_LAYERS="4",
        PUBLIC_MODEL_HEADS="8",
        PUBLIC_PATCH_RUNTIME=cmd[cmd.index("--runtime") + 1],
        PUBLIC_SCHEMA13_DLL=str(ARTIFACTS / "public-ppo-schema13-fp32/schema13_actor.dll"),
    )
    train_env = {
        **env,
        **eval_env,
        "PUBLIC_ROLLOUT_MODE": "overlap",
        "PUBLIC_LEARNER_BF16": "0",
        "PUBLIC_LINEAR_BF16": "0",
        "DOTNET_TieredCompilation": "0",
    }
    with main_pause(run, main_proc, cmd, env):
        start = latest(MAIN / "train")
        copy_boundary(MAIN / "train", run / "start", start)
        for f in (run / "start").iterdir():
            if sha(f) != sha(MAIN / "train" / f.name):
                raise RuntimeError(f"Start snapshot copy mismatch: {f.name}")
        ck = run / "start" / f"v{start}.npz"
        save(
            run / "manifest.json",
            dict(
                start=start,
                checkpoint=str(ck),
                sha256=sha(ck),
                eval_env=eval_env,
                primary="paired win rate at two hours",
                arms=ARMS,
                seeds=PANEL,
            ),
        )
        for arm in ("large", "control"):
            train_arm(run, arm, cmd, train_env, start)
        evaluate_run(run)
        event(run, "report_complete")
        promote(run, start, env)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", nargs="?", choices=("preflight", "run", "evaluate", "recover"), default="preflight")
    cli.add_argument("--folder", type=Path, help="Existing experiment folder for resuming eval")
    args = cli.parse_args()
    if args.action == "run":
        run_experiment()
    elif args.action in ("evaluate", "recover"):
        if args.folder is None:
            cli.error("evaluate requires --folder")
        if args.action == "recover":
            recover_evaluation(args.folder)
        else:
            evaluate_run(args.folder)
    else:
        print(json.dumps(settings(), indent=2))
