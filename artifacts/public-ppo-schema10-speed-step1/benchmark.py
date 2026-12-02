"""Paired Helmer benchmark from a read-only published v1755 boundary."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "artifacts/public-ppo-schema10-v114-10h"
BOUNDARY = 1755


def train(args):
    sys.path.insert(0, str(args.source / "experiments/silent_online/public_ppo"))
    import ppo_timed

    if args.profile:
        from actor_profile import profile_worker

        (args.folder / "shards").mkdir()
        ppo_timed.worker = profile_worker
    ppo_timed.run(args.folder / "train", resume=BOUNDARY, checkpoint_every=128,
                  previous_runtime=ORIGINAL / "runtime-a10" if args.runtime else None)


def benchmark(args):
    import psutil

    train_folder = args.folder / "train"
    train_folder.mkdir(parents=True)
    for name in ("protocol.json", "v1755.npz", "opt-1755.pt", "boundary-1755.json"):
        shutil.copyfile(ORIGINAL / "train" / name, train_folder / name)
    env = dict(os.environ, PUBLIC_PATCH_RUNTIME=str(args.runtime or ORIGINAL / "runtime-a10"),
               PUBLIC_GENERATIONS=str(BOUNDARY + args.count), PUBLIC_EVAL_SEEDS="0",
               PUBLIC_MODEL_SCHEMA="10", PUBLIC_MODEL_WIDTH="128", PUBLIC_MODEL_HEADS="4",
               PUBLIC_TRAIN_SEED="31129", PYTHONUTF8="1")
    command = [sys.executable, "-u", "-B", __file__, str(args.source), str(args.folder),
               "--child", "--count", str(args.count)]
    if args.runtime:
        command.extend(["--runtime", str(args.runtime)])
    if args.profile:
        command.append("--profile")
    started = time.perf_counter()
    with (args.folder / "train.log").open("w") as log, (args.folder / "ram.jsonl").open("w") as ram:
        with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
            process = psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    tree = [process, *process.children(recursive=True)]
                except psutil.NoSuchProcess:
                    break
                private = rss = hosts = 0
                for member in tree:
                    try:
                        memory = member.memory_info()
                        if member.name().lower() == "dotnet.exe":
                            hosts += memory.private
                        private += memory.private
                        rss += memory.rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                print(json.dumps(dict(perf_counter=time.perf_counter(), rss_bytes=rss,
                                      private_bytes=private, host_private_bytes=hosts,
                                      system_available_bytes=psutil.virtual_memory().available)),
                      file=ram, flush=True)
                try:
                    child.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
    (args.folder / "run.json").write_text(json.dumps(dict(
        wall_seconds=time.perf_counter() - started, source=str(args.source),
        runtime=env["PUBLIC_PATCH_RUNTIME"], returncode=child.returncode,
    ), indent=2))
    if child.returncode:
        raise SystemExit(child.returncode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=lambda p: Path(p).resolve())
    parser.add_argument("folder", type=lambda p: Path(p).resolve())
    parser.add_argument("--runtime", type=lambda p: Path(p).resolve())
    parser.add_argument("--count", type=int, default=13)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--profile", action="store_true")
    options = parser.parse_args()
    (train if options.child else benchmark)(options)
