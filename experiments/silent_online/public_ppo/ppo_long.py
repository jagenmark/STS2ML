"""Run public PPO in supervised Windows segments with checkpoint recovery."""

import argparse
import ctypes
from ctypes import wintypes
from importlib import import_module
import json
import msvcrt
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, closing
from uuid import uuid4

import psutil
from encounter_replay import ReplayConfig, SeedReplayConfig, add_replay_arguments
from pipeline_state import (
    ACTORS, HALF_SPEED_DECISIONS_PER_SECOND, act1_elite_bonus_value, boundary_weights, resolve_act1_elite_bonus,
)


GIB = 1024**3
SAMPLE_SECONDS = 2
START_COMMAND = b"start\n"


class JobLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
        ("flags", wintypes.DWORD),
        ("min_working_set", ctypes.c_size_t), ("max_working_set", ctypes.c_size_t),
        ("active_process_limit", wintypes.DWORD), ("affinity", ctypes.c_size_t),
        ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD),
    ]


class ExtendedJobLimits(ctypes.Structure):
    _fields_ = [
        ("basic", JobLimits), ("io", ctypes.c_ulonglong * 6),
        ("memory", ctypes.c_size_t * 4),
    ]


class PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD),
        *((name, ctypes.c_size_t) for name in (
            "commit_total", "commit_limit", "commit_peak", "physical_total",
            "physical_available", "system_cache", "kernel_total", "kernel_paged",
            "kernel_nonpaged", "page_size",
        )),
        ("handles", wintypes.DWORD), ("processes", wintypes.DWORD), ("threads", wintypes.DWORD),
    ]


@contextmanager
def process_job(pid, *, half_speed=False):
    """Keep the entire subprocess tree in a kill-on-close Windows job."""
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    api.OpenProcess.restype = wintypes.HANDLE
    api.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = ExtendedJobLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if half_speed:
            limits.basic.flags |= 0x20  # JOB_OBJECT_LIMIT_PRIORITY_CLASS, including descendants
            limits.basic.priority = subprocess.BELOW_NORMAL_PRIORITY_CLASS
        if not api.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        process = api.OpenProcess(0x101, False, pid)  # PROCESS_TERMINATE | PROCESS_SET_QUOTA
        if not process:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            if not api.AssignProcessToJobObject(job, process):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            api.CloseHandle(process)
        yield
    finally:
        api.CloseHandle(job)


def system_memory():
    info = PerformanceInformation()
    api = ctypes.WinDLL("psapi", use_last_error=True)
    if not api.GetPerformanceInfo(ctypes.byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    return dict(available=info.physical_available * info.page_size,
                commit_free=(info.commit_limit - info.commit_total) * info.page_size)


def tree_memory(root):
    groups = {}
    try:
        children = root.children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for process in [root, *children]:
        try:
            with process.oneshot():
                memory = process.memory_info()
                name = process.name().lower()
                if name in {"dotnet.exe", "sts2headless.exe"}:
                    kind = "dotnet"
                elif name.startswith("python"):
                    cmd = process.cmdline()
                    if "learner" in cmd:
                        kind = "learner"
                    elif any("multiprocessing.spawn" in part for part in cmd):
                        kind = "actor"
                    else:
                        kind = "other"
                else:
                    kind = "other"
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        group = groups.setdefault(kind, dict(count=0, rss=0, private=0))
        group["count"] += 1
        group["rss"] += memory.rss
        group["private"] += memory.private
    return dict(groups=groups, private=sum(group["private"] for group in groups.values()), **system_memory())


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def boundary_files(folder, generation):
    return (
        folder / f"boundary-{generation}.json",
        folder / f"v{generation:03d}.npz",
        folder / f"opt-{generation}.pt",
    )


def check_boundary(folder, generation):
    marker, weights, optimizer = boundary_files(folder, generation)
    data = read(marker)
    if (data["version"] != generation or data["marks"][-1] != generation
            or len(data["actors"]) != ACTORS or not all(p.is_file() and p.stat().st_size for p in (weights, optimizer))):
        raise ValueError(f"Incomplete checkpoint at generation {generation} in {folder}")
    boundary_weights(folder, data, generation)
    return data


def latest_boundary(folder):
    generation = max((int(p.stem.removeprefix("boundary-")) for p in folder.glob("boundary-*.json")), default=0)
    if generation:
        check_boundary(folder, generation)
    return generation


def copy_boundary(source, destination, generation):
    boundary = check_boundary(source, generation)
    marker, weights, optimizer = boundary_files(source, generation)
    destination.mkdir()
    previous = (source / f"v{generation - 1:03d}.npz",) if "weights" in boundary else ()
    for file in (source / "protocol.json", weights, optimizer, *previous, marker):
        shutil.copyfile(file, destination / file.name)


def archive_prior_boundary(folder, generation):
    """Keep both pinned policies and the complete resume state outside training retention."""
    import tempfile
    from pipeline_state import sha

    destination = folder.parent / f"prior-backup-v{generation}"
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            staged = Path(tmp) / "train"
            copy_boundary(folder, staged, generation)
            check_boundary(staged, generation)
            staged.rename(destination)
    saved = check_boundary(destination, generation)
    files = [*boundary_files(folder, generation), folder / "protocol.json"]
    if "weights" in saved:
        files.append(folder / f"v{generation - 1:03d}.npz")
    if any(sha(p) != sha(destination / p.name) for p in files):
        raise ValueError("Existing withdrawal backup does not match the resume boundary")
    return destination


def record(stream, **data):
    print(json.dumps(data, allow_nan=False), file=stream, flush=True)


def stop_reason(user_stop, elapsed, seconds, segment_elapsed, restart_seconds, memory_pressure):
    if user_stop:
        return "user"
    if elapsed >= seconds:
        return "duration"
    if memory_pressure:
        return "memory"
    if restart_seconds and segment_elapsed >= restart_seconds:
        return "scheduled"
    return None


def wait_for_restart(available_gib, stalls, deadline, stopped, journal):
    """Wait outside the job so the 24 hosts do not keep taking RAM back."""
    backoff = min(300, 15 * 2**min(5, stalls)) if stalls else 0
    earliest = time.monotonic() + backoff
    ready = 0
    record(journal, event="memory_wait", backoff_seconds=backoff, stalls=stalls)
    while not stopped() and (now := time.monotonic()) < deadline:
        memory = system_memory()
        # A little headroom above the stop limits avoids restarting at the
        # same threshold. Repeated failures without a checkpoint back off.
        ok = memory["available"] >= (available_gib + 1) * GIB and memory["commit_free"] >= 6 * GIB
        ready = ready + 1 if ok else 0
        if ready >= 3 and now >= earliest:
            return True
        time.sleep(min(SAMPLE_SECONDS, deadline - now))
    return False


def segment(args, folder, generation, env, origin, stopped, journal, ram, *, replay, seed_replay, act1_elite_bonus):
    ident = uuid4().hex
    stop_file = args.output / f"segment-{ident}.stop"
    command = [
        sys.executable, "-u", "-B", __file__, "_segment", str(folder), str(generation),
        str(args.checkpoint_every), str(stop_file), ident,
        str(args.previous_runtime or "-"), str(args.warm_start_ema or "-"),
        str(int(args.half_speed)), str(args.warm_start_pair or "-"), args.learner_device, str(act1_elite_bonus),
    ]
    started = time.monotonic()
    reason = None
    emergency = False
    pressure_samples = 0
    private_limit = args.private_gib * GIB
    with (args.output / f"segment-{ident}.log").open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            with closing(proc.stdin), process_job(proc.pid, half_speed=args.half_speed):
                proc.stdin.write(START_COMMAND)
                proc.stdin.close()
                root = psutil.Process(proc.pid)
                record(journal, event="start", segment=ident, generation=generation, pid=proc.pid,
                       **replay.metadata(), **seed_replay.metadata())
                while proc.poll() is None:
                    now = time.monotonic()
                    memory = tree_memory(root)
                    record(ram, segment=ident, seconds=now - origin, **memory)
                    under_pressure = (memory["private"] >= private_limit
                                      or memory["available"] < args.available_gib * GIB
                                      or memory["commit_free"] < 5 * GIB)
                    pressure_samples = pressure_samples + 1 if under_pressure else 0
                    critical = (memory["available"] < 2 * GIB or memory["commit_free"] < GIB
                                or memory["private"] >= max(private_limit * 1.25, 15 * GIB))
                    if reason is None:
                        reason = stop_reason(stopped(), now - origin, args.seconds,
                                             now - started, args.restart_seconds,
                                             critical or pressure_samples >= 2)
                        if reason:
                            requested = now
                            stop_file.touch()
                            record(journal, event="boundary_requested", segment=ident, reason=reason,
                                   seconds=now - origin, **memory)
                    if reason and (now - requested >= args.grace_seconds or critical):
                        emergency = True
                        break
                    try:
                        proc.wait(timeout=SAMPLE_SECONDS)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
    generation_after = latest_boundary(folder)
    record(journal, event="end", segment=ident, reason=reason, emergency=emergency,
           start_generation=generation, end_generation=generation_after, returncode=proc.returncode,
           seconds=time.monotonic() - origin)
    if not emergency and proc.returncode:
        raise RuntimeError(f"Training exited with {proc.returncode}. See {log.name}")
    if not emergency and generation_after <= generation:
        raise RuntimeError("Training exited without publishing a new checkpoint")
    return generation_after, reason


def child_segment(folder, generation, checkpoint_every, stop_file, ident, previous_runtime, warm_start, half_speed="0",
                  warm_pair="-", learner_device="cuda", act1_elite_bonus=None):
    if sys.stdin.buffer.readline() != START_COMMAND:
        raise SystemExit("Training segment requires a supervisor")
    from ppo_timed import run

    run(Path(folder), resume=int(generation), checkpoint_every=int(checkpoint_every),
        half_speed=bool(int(half_speed)),
        boundary_stop=Path(stop_file).exists, log_suffix=f"-{ident}",
        previous_runtime=Path(previous_runtime) if previous_runtime != "-" else None,
        warm_start_pair=Path(warm_pair) if warm_pair != "-" and generation == "0" else None,
        learner_device=learner_device,
        act1_elite_bonus=act1_elite_bonus,
        warm_start_ema=Path(warm_start) if warm_start != "-" and generation == "0" else None)


def supervise(args):
    if sys.version_info[:2] != (3, 14) or os.name != "nt":
        raise ValueError("This pipeline requires the Windows Python 3.14 actor environment")
    if not args.continue_run:
        args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".train.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(f"Another supervisor owns {args.output}") from exc
        if not args.continue_run and any((args.output / name).exists() for name in ("train", "segments.jsonl")):
            raise ValueError(f"{args.output} already contains training data")
        supervise_training(args)


def checkpoint_architecture(args, protocol):
    env_schema = {"11": 11, "12": 12, "13": 13}.get(os.getenv("PUBLIC_MODEL_SCHEMA"), 10)
    schema = protocol.get("schema", args.schema or env_schema)
    if schema not in (10, 11, 12, 13) or args.schema not in (None, schema):
        raise ValueError("Incompatible PPO schema")
    saved = dict(protocol)
    if saved and schema == 10:
        saved.setdefault("layers", 3)
    for name in ("width", "heads", "layers"):
        requested = getattr(args, name)
        if requested is not None and name in saved and requested != saved[name]:
            raise ValueError(f"--{name}={requested} conflicts with checkpoint {name}={saved[name]}")
    width = saved.get("width", args.width or (256 if schema >= 12 else 128))
    heads = saved.get("heads", args.heads or (width // 32 if schema >= 11 else 4))
    if schema >= 11:
        model = import_module(f"schema{schema}_model")
        model.configuration(width, heads)
        layers = model.layer_count(saved.get("layers", args.layers))
    else:
        from schema10_model import DEFAULT_LAYERS, configuration

        if (not saved and width not in (64, 96, 128)) or args.layers not in (None, DEFAULT_LAYERS):
            raise ValueError("Invalid architecture for the schema 10 Windows pipeline")
        configuration(width, heads)
        layers = DEFAULT_LAYERS
    return schema, layers, width, heads


def supervise_training(args):
    from settings import act_list_mode

    folder = args.output / "train"
    if args.continue_run:
        generation = latest_boundary(folder)
        if not generation:
            raise ValueError("No published checkpoint to continue")
    else:
        generation = args.resume_generation or 0
        if args.resume_from:
            copy_boundary(args.resume_from, folder, generation)
    protocol = read(folder / "protocol.json") if generation else {}
    act1_elite_bonus = resolve_act1_elite_bonus(args.act1_elite_bonus, protocol)
    boundary = read(folder / f"boundary-{generation}.json") if generation else {}
    replay = ReplayConfig.resolve(args, boundary.get("encounter_replay", protocol.get("encounter_replay")))
    seed_replay = SeedReplayConfig.resolve(args, boundary.get("seed_replay", protocol.get("seed_replay")))
    seed_replay.validate_mix(replay)
    requested_act_list = args.act_list or os.getenv("PUBLIC_ACT_LIST")
    act_list = act_list_mode(protocol.get("act_list", "default") if generation else requested_act_list)
    if generation and requested_act_list not in (None, act_list):
        raise ValueError(f"Requested act list {requested_act_list!r} conflicts with checkpoint {act_list!r}")
    if not generation and (args.warm_start_ema or args.warm_start_pair):
        import numpy as np

        with np.load(args.warm_start_ema or args.warm_start_pair, allow_pickle=False) as checkpoint:
            if args.warm_start_pair and int(checkpoint["schema"]) != 13:
                raise ValueError("--warm-start-pair requires a Schema 13 pair")
            if int(checkpoint["schema"]) in (11, 12, 13):
                protocol = {key: int(checkpoint[key]) for key in ("schema", "width", "heads", "layers")}
    schema, layers, width, heads = checkpoint_architecture(args, protocol)
    if args.half_speed and schema < 11:
        raise ValueError("--half-speed requires PPO schema 11 or later")
    if args.half_speed:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    elif schema == 13 and psutil.Process().nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS:
        # A launcher running below normal passes that class on to all actors.
        psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
    if generation >= args.generations:
        raise ValueError("Generation target must exceed the checkpoint generation")
    env = dict(os.environ, PUBLIC_PATCH_RUNTIME=str(args.runtime), PUBLIC_MODEL_SCHEMA=str(schema),
               PUBLIC_GENERATIONS=str(args.generations), PUBLIC_EVAL_SEEDS="0", PYTHONUTF8="1",
               PUBLIC_MODEL_WIDTH=str(width), PUBLIC_MODEL_HEADS=str(heads), PUBLIC_ACT_LIST=act_list)
    if "poison_card_mask" in protocol:
        env.setdefault("PUBLIC_POISON_MASK", protocol["poison_card_mask"]["mode"])
    if protocol.get("commit_smith") is True:
        # A saved menu carries over at either speed. Only ppo_timed can
        # authorise the initial change using a matching checkpoint number.
        if env.setdefault("PUBLIC_COMMIT_SMITH", "1") != "1":
            raise ValueError("PUBLIC_COMMIT_SMITH conflicts with the saved upgrade menu")
    if args.lr is not None:
        env["PUBLIC_LR"] = str(args.lr)
    if args.gamma is not None:
        env["PUBLIC_GAMMA"] = str(args.gamma)
    env.update(replay.environment(), **seed_replay.environment())
    if schema >= 11:
        env["PUBLIC_MODEL_LAYERS"] = str(layers)
        dll = import_module(f"schema{schema}_native").library(args.runtime)
    else:
        from schema10_native import library

        dll = library()
    inference = "native" if dll is not None else "numpy"
    inference_library = str(dll._name) if dll is not None else None
    if schema == 13 and inference_library:
        env.update(PUBLIC_SCHEMA13_INFERENCE="native", PUBLIC_SCHEMA13_DLL=str(Path(inference_library).resolve()))
    speed = f"half ({HALF_SPEED_DECISIONS_PER_SECOND} unique decisions/s, BelowNormal)" if args.half_speed else "full"
    print(f"Schema {schema}: {layers} layers, width {width}, {heads} heads, inference={inference}, speed={speed}",
          flush=True)
    train_seed = protocol.get("train_seed") if generation else args.train_seed
    env.pop("PUBLIC_TRAIN_SEED", None)
    if train_seed is not None:
        env["PUBLIC_TRAIN_SEED"] = str(train_seed)
    user_stop = False

    def interrupt(*_):
        nonlocal user_stop
        user_stop = True

    def stopped():
        return user_stop or (args.output / "STOP").exists()

    previous_handler = signal.signal(signal.SIGINT, interrupt)
    try:
        origin = time.monotonic()
        with ((args.output / "segments.jsonl").open("a", encoding="utf-8") as journal,
              (args.output / "ram.jsonl").open("a", encoding="utf-8") as ram):
            record(journal, event="supervisor", generation=generation, target=args.generations,
                   target_unique_per_second=HALF_SPEED_DECISIONS_PER_SECOND if args.half_speed else None,
                   seconds=args.seconds, checkpoint_every=args.checkpoint_every,
                   schema=schema, layers=layers, width=width, heads=heads, inference=inference,
                   commit_smith=env.get("PUBLIC_COMMIT_SMITH") == "1",
                   inference_library=inference_library, act_list=act_list,
                   restart_seconds=args.restart_seconds, available_gib=args.available_gib,
                   private_gib=args.private_gib, runtime=str(args.runtime), act1_elite_bonus=act1_elite_bonus,
                   **replay.metadata(), **seed_replay.metadata())
            reason, stalls = None, 0
            for attempt in range(args.max_restarts + 1):
                if reason == "memory" and args.half_speed:
                    if not wait_for_restart(args.available_gib, stalls, origin + args.seconds, stopped, journal):
                        return
                if stopped() or time.monotonic() - origin >= args.seconds:
                    return
                memory = system_memory()
                if memory["available"] < args.available_gib * GIB or memory["commit_free"] < 5 * GIB:
                    raise RuntimeError(f"Insufficient system memory to start safely: {memory}")
                if shutil.disk_usage(args.output).free < 2 * GIB:
                    raise RuntimeError("Less than 2 GiB free for training checkpoints")
                # PowerShell can preserve an empty value. A copied launch may
                # also carry a real marker from the first menu migration. A
                # retry before the protocol was saved still needs that marker.
                if "PUBLIC_COMMIT_SMITH_FROM" in env:
                    saved = read(folder / "protocol.json") if attempt and generation else protocol
                    if not env["PUBLIC_COMMIT_SMITH_FROM"] or saved.get("commit_smith") is True:
                        env.pop("PUBLIC_COMMIT_SMITH_FROM")
                previous = generation
                generation, reason = segment(args, folder, generation, env, origin, stopped, journal, ram,
                                             replay=replay, seed_replay=seed_replay, act1_elite_bonus=act1_elite_bonus)
                stalls = stalls + 1 if reason == "memory" and generation == previous else 0
                if generation >= args.generations or reason in {"user", "duration"}:
                    return
                if not generation:
                    raise RuntimeError("Training stopped before a recoverable checkpoint")
            raise RuntimeError(f"Reached restart limit at generation {generation}")
    finally:
        signal.signal(signal.SIGINT, previous_handler)


def main():
    if sys.argv[1:2] == ["_segment"]:
        child_segment(*sys.argv[2:])
        return
    from settings import ACT_LISTS, discount_factor, positive_learning_rate

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Press Ctrl+C or create OUTPUT/STOP to save at the next generation boundary and stop.",
    )
    parser.add_argument("output", type=lambda p: Path(p).resolve())
    parser.add_argument("--runtime", required=True, type=lambda p: Path(p).resolve())
    parser.add_argument("--seconds", type=int, default=36_000)
    parser.add_argument("--generations", type=int, default=100_000)
    parser.add_argument("--checkpoint-every", type=int, default=128)
    parser.add_argument("--restart-seconds", type=int, default=2700)
    parser.add_argument("--private-gib", type=float, default=12)
    parser.add_argument("--available-gib", type=float, default=5)
    parser.add_argument("--grace-seconds", type=int, default=120)
    parser.add_argument("--max-restarts", type=int, default=24)
    parser.add_argument("--schema", type=int, choices=(10, 11, 12, 13))
    parser.add_argument("--half-speed", action="store_true",
                        help=f"Schema 11 and later: pace training at {HALF_SPEED_DECISIONS_PER_SECOND} unique decisions/s "
                             "with BelowNormal Windows priority (default: full speed)")
    parser.add_argument("--width", type=int, choices=(64, 96, 128, 192, 256))
    parser.add_argument("--heads", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--train-seed", type=int)
    parser.add_argument("--act-list", choices=ACT_LISTS)
    parser.add_argument("--gamma", type=discount_factor,
                        help="discount factor for combat and macro decisions (resume: saved value)")
    parser.add_argument("--lr", type=positive_learning_rate, default=os.getenv("PUBLIC_LR"),
                        help="override Adam's learning rate, including on resume (env: PUBLIC_LR)")
    parser.add_argument("--act1-elite-bonus", type=act1_elite_bonus_value,
                        help="reward per Act 1 elite cleared in a fresh run (default: 0.0, resume: saved value)")
    add_replay_arguments(parser)
    parser.add_argument("--learner-device", choices=("cpu", "cuda"), default="cuda")
    warm = parser.add_mutually_exclusive_group()
    warm.add_argument("--warm-start-pair", type=lambda p: Path(p).resolve())
    warm.add_argument("--warm-start-ema", type=lambda p: Path(p).resolve())
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument("--resume-from", type=lambda p: Path(p).resolve())
    recovery.add_argument("--continue", dest="continue_run", action="store_true")
    parser.add_argument("--resume-generation", type=int)
    parser.add_argument("--previous-runtime", type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    if min(args.seconds, args.generations, args.checkpoint_every, args.grace_seconds,
           1 if args.heads is None else args.heads, 1 if args.layers is None else args.layers) < 1:
        parser.error("Expected positive budgets, checkpoint interval and head count")
    if not 0 < args.private_gib < float("inf") or min(args.restart_seconds, args.max_restarts) < 0:
        parser.error("Invalid memory limit or restart parameters")
    if not 2 <= args.available_gib < float("inf"):
        parser.error("--available-gib must be at least 2")
    if ((args.resume_from is None) != (args.resume_generation is None)
            or args.resume_from and args.resume_generation <= 0):
        parser.error("--resume-from requires a positive --resume-generation")
    if args.previous_runtime and not (args.resume_from or args.continue_run):
        parser.error("--previous-runtime requires recovery")
    if (args.warm_start_ema or args.warm_start_pair) and (args.resume_from or args.continue_run):
        parser.error("Warm starts require a new run")
    if args.train_seed is not None and not 0 <= args.train_seed < 2**32:
        parser.error("Training seed must be a 32-bit unsigned integer")
    supervise(args)


if __name__ == "__main__":
    main()
