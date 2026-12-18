"""Private Windows x64 Rtools45 build for the Schema 14 CPU reference.

From the repo root, use .venv/cpu/Scripts/python.exe on this file with
--test to build and run only test_schema14_native.py under the same lock.
Use --offline --vector --mode --bf16 for the single-core ABI 6 candidate.
Requires the local single-thread SKYLAKEX archive used by the ARCH-11 probe.
No simulator, production actor, runtime or checkpoint is loaded.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / "artifacts"
TOOLS = Path("C:/rtools45/x86_64-w64-mingw32.static.posix")
BLAS = ART / "tools/schema10-actor-openblas/blas-build-SKYLAKEX/lib/libopenblas.a"
BLAS_SHA = "79f7695039e7f3140bb7b3c81e77c561d88e775dcf0142ef4473268193035303"


def _guard():
    main = ART / "public-ppo-schema13-v114-main"
    if (main / "STOP").exists():
        from schema14_pilot import check
        from schema14_speed import stopped
        stopped()
        free = check(hashlib.sha256((main / "STOP").read_bytes()).hexdigest(), retired=True)
        if free["ram"] < 5.5 or free["commit"] < 8:
            raise RuntimeError("Defer private build until memory has headroom")
        return
    for path in (main / "STOP", ART / "batch-walltime-ab/gpu-reserved.json",
                 ROOT / "perf04-runs/main01.lock"):
        if path.exists():
            raise RuntimeError(f"Yield to {path}")
    if shutil.disk_usage(ART).free < 15 * 2**30 or psutil.virtual_memory().available < 5.5 * 2**30:
        raise RuntimeError("Defer private build until disk and physical memory have headroom")
    journal = main / "ram.jsonl"
    if journal.exists():
        with journal.open("rb") as stream:
            stream.seek(max(0, journal.stat().st_size - 8192))
            sample = json.loads(stream.read().splitlines()[-1])
        if (time.time() - journal.stat().st_mtime > 30 or sample["groups"]["dotnet"]["count"] != 24
                or sample["commit_free"] < 8 * 2**30 or sample["available"] < 5.5 * 2**30):
            raise RuntimeError("Defer private build until main is stable with memory headroom")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--vector", action="store_true", help="Private AVX-512 build on compatible hosts")
    parser.add_argument("--mode", action="store_true", help="Build the two-mode AVX-512 panel ABI")
    parser.add_argument("--bf16", action="store_true", help="Publish the immutable ABI 6 mode candidate")
    parser.add_argument("--offline", action="store_true", help="Isolated single-core build without the learner lock")
    args = parser.parse_args()
    if args.bf16 and not args.mode:
        parser.error("--bf16 requires --mode --vector")
    if args.mode and (not args.vector or args.test):
        parser.error("--mode requires --vector and the separate mode parity suite")
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity([max(proc.cpu_affinity())])
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    # Windows deletes this exact file on close, including after an interrupted build.
    lock_name = "s14-native-build.lock" if args.offline else "s14-cpu.lock"
    lock = os.open(ART / lock_name, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_TEMPORARY)
    try:
        _guard()
        if hashlib.sha256(BLAS.read_bytes()).hexdigest() != BLAS_SHA:
            raise RuntimeError("Review the OpenBLAS archive before linking")
        if args.bf16:
            target = ART / "schema14-native-mode-bf16-v1"
            if target.exists():
                raise FileExistsError(target)
        folder = Path(tempfile.mkdtemp(prefix="schema14-native-", dir=ART))
        dll = folder / "schema14_native.dll"
        flags = ["-march=x86-64-v4", "-DS14_VECTOR"] if args.vector else ["-march=x86-64-v3"]
        if args.mode:
            flags.append("-DS14_MODE")
        if args.bf16:
            flags.extend(["-mavx512bf16", "-DS14_BF16"])
        subprocess.run([TOOLS / "bin/gcc.exe", "-std=c17", "-O3", *flags,
                        "-fno-math-errno", "-Wall", "-Wextra", "-Werror", "-s", "-I", TOOLS / "include",
                        "-shared", "-static", "-Wl,--no-insert-timestamp", "-o", dll,
                        HERE / "schema14_native.c", BLAS], cwd=folder, check=True, timeout=30,
                       creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        if args.bf16:
            folder.rename(target)  # Atomic, never replace an existing Windows bundle.
            dll = target / dll.name
        print(dll, flush=True)
        if args.test:
            _guard()
            os.environ["S14_TEST_DLL"] = str(dll)
            import pytest
            return pytest.main(["-q", "-s", str(HERE / "test_schema14_native.py")])
    finally:
        os.close(lock)


if __name__ == "__main__":
    raise SystemExit(main())
