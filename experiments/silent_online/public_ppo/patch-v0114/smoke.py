"""Run the six-generation Helmer smoke test and sample its process tree."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    command = [sys.executable, "-u", "-B", str(Path(__file__).resolve().parents[1] / "cli.py"),
               str(args.output / "train"), "--generations", "6", "--eval-seeds", "0",
               "--width", "128", "--heads", "4", "--train-seed", "31129", "--recycle-every", "3",
               "--patch-runtime", str(args.runtime), "--warm-start-ema", str(args.checkpoint)]
    with (args.output / "train.log").open("w") as log, (args.output / "ram.jsonl").open("w") as ram:
        started = time.monotonic()
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as child:
            parent = psutil.Process(child.pid)
            while child.poll() is None:
                records = []
                try:
                    children = [parent, *parent.children(recursive=True)]
                except psutil.NoSuchProcess:
                    break
                for process in children:
                    try:
                        records.append((process.name(), process.memory_info()))
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                print(json.dumps(dict(
                    seconds=time.monotonic() - started,
                    processes=len(records), rss_bytes=sum(m.rss for _, m in records),
                    private_bytes=sum(m.private for _, m in records),
                    host_private_bytes=sum(m.private for n, m in records if n.lower() == "dotnet.exe"),
                    system_available_bytes=psutil.virtual_memory().available,
                )), file=ram, flush=True)
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            code = child.wait()
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
