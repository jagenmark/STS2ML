"""REG-05 private CPU collection, limited to the assigned 12 December 2026 slot."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time


HERE = Path(__file__).resolve()
REPO = HERE.parents[1]
LAB = REPO / "artifacts/clip-reference-v21618"
BASE = LAB / "strength1"
OUT = REPO / "artifacts/reg04-ema-v22016"
ROOT = OUT / "eval"
MODEL = OUT / "selected-mid/v22016.npz"
EXPECTED = "38c07fbb42a5370f9a366d4aa0b5dade0edeeb67add93a61864db53047955a16"
OPEN = datetime.fromisoformat("2026-12-12T22:07:00+01:00").timestamp()
CLOSE = datetime.fromisoformat("2026-12-12T22:25:00+01:00").timestamp()
FIRST, N, GROUP, BLOCK = 8_347_000, 4096, 128, 16
GIB = 1 << 30


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def window(now):
    # The longest original start block took 25 seconds. Leave 90 seconds to close the hosts.
    return OPEN <= now < CLOSE-90


def space():
    return shutil.disk_usage(REPO).free/GIB


def inputs():
    require(__debug__ and sys.flags.dont_write_bytecode and sys.version_info[:2] == (3, 14),
            "Use Windows CPython 3.14 -B with assertions enabled")
    require(Path.cwd().resolve() == REPO and OUT.resolve() == OUT and ROOT.resolve() == ROOT
            and MODEL.resolve() == MODEL, "Unexpected workspace or output alias")
    sys.path.insert(0, str(LAB))
    from monitor26 import paused_guard, stop, processes, system_memory
    paused_guard()
    design = read(BASE / "start-eval/design.json")
    require(sha(stop) == read(BASE / "plan.json")["source"]["STOP"], "Main pause changed")
    require(not any((p / "STOP").exists() for p in (BASE, OUT, ROOT)), "Private stop")
    require(sha(LAB / "start_eval.py") == design["runner"] and
            sha(LAB / "start_sample.py") == design["wrapper"], "Template changed")
    return design, processes, system_memory


def freeze():
    design, processes, memory = inputs()
    from lab_clip import frozen, verify_sources, host, dll, manifest
    from strength_lab import checked_model
    verify_sources()
    original = frozen()
    proof = read(REPO / "docs/evidence/ppo-strength-v21618.json")
    recovery = read(REPO / "docs/evidence/ppo-recovery-v21618.json")
    require(design == read(REPO / "docs/evidence/ppo-start-v21618.json")["design"] and
            original == proof["plan"]["source"] and sha(BASE / "plan.json") == design["plan"],
            "REG-04 source changed")
    require(design["dll"] == sha(dll) and design["evaluator"] == sha(LAB / "A/decision_panel.py") and
            design["host"] == manifest["source"]["Sts2Headless.dll"], "Evaluator changed")
    require([design[k] for k in ("first", "n", "group", "block", "workers", "lanes", "weights")] ==
            [FIRST, N, GROUP, BLOCK, 8, 2, "ema"], "Unexpected panel")
    boundary = BASE / "A/train/boundary-22016.json"
    require(sha(boundary) == proof["A"]["boundaries"]["22016"]["marker"] and
            read(boundary)["weights"]["current"] == dict(version=22016, sha256=EXPECTED) and
            recovery["menus"]["models"]["A-22016"]["sha256"] == EXPECTED, "Wrong publication")
    source = boundary.parent / MODEL.name
    checked_model(source, 22016, EXPECTED)
    require(space() >= 23.65, "Insufficient disk headroom")
    OUT.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True)
    if not MODEL.exists():
        with source.open("rb") as src, MODEL.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    require(sha(MODEL) == EXPECTED, "Private weight copy mismatch")
    lock = dict(design, endpoints={"mid": dict(version=22016, current=EXPECTED)}, order=["mid"]*4,
                runner=sha(HERE), wrapper=sha(HERE))
    path = ROOT / "design.json"
    if not path.exists():
        require(not any(ROOT.iterdir()), "Unidentified partial panel")
        with path.open("x", encoding="utf-8") as stream:
            json.dump(lock, stream, indent=2)
    require(read(path) == lock, "Inconsistent private design")
    return lock, processes, memory


def group(index):
    require(0 <= index < N//GROUP and window(time.time()), "Outside approved group or time")
    _, processes, memory = inputs()
    design = read(ROOT / "design.json")
    require(sha(HERE) == design["wrapper"] and sha(MODEL) == EXPECTED, "Group pin changed")
    first = FIRST + GROUP*index
    folder = ROOT / f"mid-{first}"
    require(folder.resolve() == folder, "Group path alias")
    sys.path.insert(0, str(LAB / "A"))
    import decision_panel as dp
    from monitor26 import paused_guard, stop
    require(Path(dp.__file__).resolve() == LAB / "A/decision_panel.py" and
            sha(Path(dp.__file__)) == design["evaluator"], "Different evaluator")
    original_ready = dp.ready
    marker = read(BASE / "plan.json")["source"]["STOP"]

    def ready(path, min_gib):
        paused_guard()
        state = processes()
        return (window(time.time()) and sha(stop) == marker and space() >= 23.50
                and not any((p / "STOP").exists() for p in (OUT, ROOT, BASE))
                and memory()["commit_free"]/GIB >= min_gib and not state["learner"]
                and not state["game"] and not state["evaluations"] and original_ready(path, min_gib))

    dp.ready = ready
    sys.argv = [str(HERE), str(folder), str(MODEL), "--weights", "ema", "--runtime",
                str(REPO / "artifacts/public-ppo-schema13-v114-fast18b"), "--dll", str(LAB / "trial8.dll"),
                "--lanes", "2", "--first", str(first), "--seeds", str(GROUP), "--block", str(BLOCK),
                "--modes", "sample", "--min-gib", "5.5"]
    dp.main()


def collect():
    require(window(time.time()), "Outside CPU assignment")
    lock, processes, memory = freeze()
    guard = threading.Event()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PUBLIC_", "STS2_", "SILENT_", "PIMC_", "DOTNET_"))}
    env.update(PYTHONPATH=str(LAB / "A"), PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PUBLIC_MODEL_SCHEMA="13", PUBLIC_SCHEMA13_INFERENCE="native", PUBLIC_SCHEMA13_FASTWIRE="1",
               PUBLIC_ACTOR_LANES="2", PUBLIC_ACT_LIST="seeded", PUBLIC_COMMIT_SMITH="1",
               PUBLIC_SCHEMA13_DLL=str(LAB / "trial8.dll"),
               PUBLIC_PATCH_RUNTIME=str(REPO / "artifacts/public-ppo-schema13-v114-fast18b"),
               DOTNET_TIEREDCOMPILATION="0")

    def worker(i):
        first = FIRST + GROUP*i
        folder = ROOT / f"mid-{first}"
        expected = {folder / f"sample-{n}.json" for n in range(first, first+GROUP, BLOCK)}
        if not all(path.is_file() for path in expected):
            require(window(time.time()) and space() >= 23.55 and not guard.is_set(), "Group guard")
            job = subprocess.run([sys.executable, "-u", "-B", str(HERE), "--group", str(i)],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            if job.returncode:
                guard.set()
                raise RuntimeError((i, job.returncode, job.stdout.decode(errors="replace")[-1400:]))
        require(set(folder.glob("sample-*.json")) == expected, f"Incomplete group {i}")
        cfg = read(BASE / f"start-eval/start-{first}/manifest.json")
        require(read(folder / "manifest.json") == dict(cfg, checkpoint=str(MODEL), checkpoint_sha256=EXPECTED),
                f"Different group protocol {i}")
        identity = sha(folder / "manifest.json")
        for path in expected:
            item = read(path)
            require(item["manifest"] == identity and len(item["rows"]) == BLOCK and
                    all(g["status"] in ("terminal", "step_limit") for g in item["rows"]), "Invalid block")

    for wave in range(4):
        state = processes()
        available = min(memory().values())/GIB
        require(not any(state[k] for k in ("learner", "game", "dotnet", "evaluations"))
                and available >= 8 and window(time.time()), f"Concurrent work or resource guard {state}")
        slots = 8 if available > 10.5 else 4
        print(datetime.now(), "wave", wave+1, "workers", slots, "disk GiB", round(space(), 3), flush=True)
        with ThreadPoolExecutor(max_workers=slots) as pool:
            list(pool.map(worker, range(wave*8, wave*8+8)))
        print(datetime.now(), "verified groups", (wave+1)*8, flush=True)
    require(freeze()[0] == lock, "Postflight integrity failure")
    print(datetime.now(), "collection complete", round(space(), 3), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        lock, processes, memory = freeze()
        print(lock, processes(), {k: round(v/GIB, 2) for k, v in memory().items()}, round(space(), 2))
    elif sys.argv[1:] == ["--collect"]:
        collect()
    elif len(sys.argv) == 3 and sys.argv[1] == "--group":
        group(int(sys.argv[2]))
    else:
        raise SystemExit("Use --preflight or --collect from the repository root")
