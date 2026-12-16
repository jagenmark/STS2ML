"""Read-only Schema 13 policy panel. Offline by default, no engine or learner."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
TRAIN = ART / "public-ppo-schema13-v114-main/train"
LAB = ART / "schema13-pilots/run-trend-v205xx"
HISTORY = LAB / "critic-65-a"
SWITCH, END = 21618, 24704
EARLY = (21292, 21375, 21503, 21617)
LATE = tuple(sorted([*range(21631, END, 128), 22292, 23792, 24595, 24602]))
KINDS = ("raw", "ema")
sys.path.insert(0, str(ROOT / "experiments/silent_online/public_ppo"))


def configure():
    import psutil

    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    if "numpy" in sys.modules:
        raise RuntimeError("Set the thread budget before importing NumPy")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    if any(k.startswith("PUBLIC_") for k in os.environ):
        raise RuntimeError("Use a clean shell without training options")
    os.environ.update(PUBLIC_MODEL_SCHEMA="13", PUBLIC_COMMIT_SMITH="1", PUBLIC_ACT_LIST="seeded",
                      PUBLIC_ACTOR_LANES="2", PUBLIC_SCHEMA13_FASTWIRE="1", PUBLIC_SCHEMA13_INFERENCE="native",
                      PUBLIC_SCHEMA13_DLL=str(ART / "public-ppo-schema13-fp32/schema13_tokens7.dll"),
                      PUBLIC_PATCH_RUNTIME=str(ART / "public-ppo-schema13-v114-fast18b"))


def check_resources(*, scoring=True):
    import psutil
    from decision_panel import memory_pressure

    if (memory_pressure(5) or shutil.disk_usage(ART).free < 13.75 * 2**30
            or (ART / "batch-walltime-ab/gpu-reserved.json").exists()
            or (ROOT / "perf04-runs/main01.lock").exists()
            or (scoring and (TRAIN.parent / "STOP").exists())):
        raise RuntimeError("Defer for resources or maintenance")
    for proc in psutil.process_iter(["name", "cmdline"]):
        if (proc.info["name"] or "").lower().startswith(("python", "py.exe")):
            cmd = " ".join(proc.info["cmdline"] or []).lower()
            if any(k in cmd for k in ("eval", "pimc", "benchmark")):
                raise RuntimeError("Defer during evaluation")


@contextmanager
def exclusive(lock=ART / "refresh-offline-cpu.lock"):
    owner = f"REG-08 panel {os.getpid()}"
    stream = lock.open("x")
    try:
        with stream:
            stream.write(owner)
        yield
    finally:
        if lock.read_text() == owner:
            lock.unlink()


def read(path):
    return json.loads(path.read_bytes())


def fixture():
    import rollout  # noqa: F401  Configure the public encoder before fixture imports.
    from critic_stability import held_out

    rows, cfg = held_out()
    old = read(HISTORY / "manifest.json")
    if any(old[k] != value for k, value in cfg.items()):
        raise ValueError("Historical inputs, action counts or actor changed")
    return rows, cfg


def score(metric, rows, train=TRAIN):
    from critic_stability import predict, published_bytes
    from ppo_actor import evaluation_weights

    v = metric["version"] + 1
    data = published_bytes(train / f"v{v}.npz")
    if (hashlib.sha256(data).hexdigest() != metric["sha"] or metric["behavior_version"] != v-2
            or metric["optimizer_steps"] != 48 or metric["unique"] != 24576 or metric["gamma"] != 1):
        raise ValueError(f"Unverified publication v{v}")
    return dict(version=v, sha=metric["sha"], behavior=metric["behavior_sha"],
                **{k: predict(evaluation_weights(BytesIO(data), k), rows) for k in KINDS})


def save(folder, record):
    path = folder / f"v{record['version']}.json.gz"
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(record, allow_nan=False).encode(), compresslevel=1, mtime=0))


def capture(folder, rows, first, count, latest, *, timeout=900, train=TRAIN, guard=check_resources):
    """Keep predictions only. Abort on a gap, segment change, timeout or lost headroom."""
    deadline = time.monotonic() + timeout
    previous = {}
    for v in range(first, first+count):
        while True:
            guard()
            if time.monotonic() >= deadline:
                raise TimeoutError("No complete publication")
            m = latest()
            if m["version"] + 1 >= v:
                break
            time.sleep(.75)
        if (m["version"] + 1 != v or (v-2 in previous and m["behavior_sha"] != previous[v-2])
                or m.get("critic_refresh", {}).get("mode") != "local"):
            raise ValueError("Missed or inconsistent publication")
        save(folder, score(m, rows, train))
        previous[v] = m["sha"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New local directory directly under artifacts")
    parser.add_argument("--follow", type=int, help="Only when separately authorized, collect 17–65 future scores")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if folder.parent != ART.resolve() or folder.exists() or (
            args.follow is not None and not 17 <= args.follow <= 65):
        parser.error("Use a fresh artifacts subfolder and a bounded collection")
    configure()
    with exclusive():
        check_resources()
        rows, cfg = fixture()
        check_resources()
        folder.mkdir()
        if args.follow:
            from critic_stability import newest

            path = max(TRAIN.glob("metrics-*-*.jsonl"), key=lambda f: f.stat().st_mtime_ns)
            first = newest(path)["version"] + 2
            cfg.update(first=first, count=args.follow, metrics=path.name)
            (folder / "manifest.json").write_text(json.dumps(cfg))
            def latest():
                if max(TRAIN.glob("metrics-*-*.jsonl"), key=lambda f: f.stat().st_mtime_ns) != path:
                    raise ValueError("Changed training segment")
                return newest(path)

            capture(folder, rows, first, args.follow, latest)
        else:
            from reg08_policy import receipts

            metrics, _, _ = receipts()
            (folder / "manifest.json").write_text(json.dumps(cfg))
            for start in EARLY + LATE:
                for v in (start, start+1):
                    check_resources()
                    save(folder, score(metrics[v-1], rows))
                print("Verified through", start+1, flush=True)


if __name__ == "__main__":
    main()
