"""Plan or explicitly run a private, bounded RL-01 pair on Windows."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from checkpoint_files import check_boundary, check_copy_protocol, dependencies, linked
from combat_practice import Allocation, validate_boundary
from combat_practice_report import compare, read_arm, rows
from pipeline_state import sha


CODE = Path(__file__).resolve().parent
REPO = CODE.parents[2]
ART = REPO / "artifacts"
BASE = REPO / "combat_practice_runs"
MAIN = ART / "public-ppo-schema13-v114-main"
HOST = ART / "public-ppo-schema13-v114-fast18b"
DLL = ART / "public-ppo-schema13-fp32/schema13_tokens7.dll"
START = 21618
UPDATES = 8
# Exact manual pause receipt in docs/evidence/ppo-cost-v21618.json, including its full note.
PAUSE_SHA = "66acb0bb0005fc0cd2885921b21c178bff79e2ce5ad384a6e4d57a185b862bc2"
GIB = 1 << 30
BUDGET = dict(reserve=10, copies_and_endpoints=1, sources_and_logs=.25, hosts=2,
              disk_shards=1.75, publication=.5, stop_margin=.75)
ENV = dict(PUBLIC_MODEL_SCHEMA="13", PUBLIC_SCHEMA13_FASTWIRE="1", PUBLIC_SCHEMA13_ROW_REFS="1",
           PUBLIC_SCHEMA13_INFERENCE="native", PUBLIC_SCHEMA13_DLL=str(DLL), PUBLIC_PATCH_RUNTIME=str(HOST),
           PUBLIC_SCHEMA13_GPU_FAST="1", PUBLIC_PREFIGHT_HEAD="1", PUBLIC_COMMIT_SMITH="1",
           PUBLIC_MINIBATCH="1024", PUBLIC_HORIZON="1024", PUBLIC_ACTOR_LANES="3",
           PUBLIC_ROLLOUT_MODE="overlap", PUBLIC_LEARNER_BF16="0", PUBLIC_LINEAR_BF16="0",
           DOTNET_ReadyToRun="0", DOTNET_TieredCompilation="0", PYTHONDONTWRITEBYTECODE="1",
           PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, allow_nan=False, indent=2)


def destination(name):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,24}", name):
        raise ValueError("Invalid trial identifier")
    root = BASE / ("pair-" + name)
    if linked(BASE) or linked(root) or root.resolve() != root:
        raise ValueError("Linked trial directory")
    return root


def instrument(text):
    # This is the only change in the private source snapshot. It also runs
    # when Windows imports the worker's module in a spawned interpreter.
    anchor = "\ndef worker(i, folder, pipe, panel,"
    if text.count(anchor) != 1 or text.count("actor = TimedActor(") != 1:
        raise ValueError("Review private actor integration after a worker change")
    injected = ("\nfrom combat_practice import practice_actor, PracticeManager as ReplayManager\n"
                "TimedActor = practice_actor(TimedActor)\n\n")
    result = text.replace(anchor, injected + anchor)
    compile(result, "private/ppo_timed.py", "exec")
    return result


def plan(phase, lanes, name, *, start=START, local_refresh=False):
    if phase not in ("volume", "selection"):
        raise ValueError("Choose volume or selection")
    root = destination(name)
    if start < START:
        raise ValueError("Expected a current Schema 13 boundary")
    end = start + UPDATES
    control = Allocation(0 if phase == "volume" else lanes)
    candidate = Allocation(lanes, "uniform" if phase == "volume" else "uncertainty")
    jobs = []
    for arm, allocation in (("control", control), ("candidate", candidate)):
        folder = root / arm
        temp = str(root / "tmp")
        env = dict(ENV, COMBAT_PRACTICE_ALLOCATION=json.dumps(asdict(allocation)), TEMP=temp, TMP=temp, TMPDIR=temp)
        if local_refresh or start > START:
            env.update(PUBLIC_CRITIC_REFRESH="local", PUBLIC_DETERMINISTIC_GPU="1")
        argv = [sys.executable, "-B", "-u", root / "code/ppo_long.py", folder,
                "--runtime", HOST, "--resume-from", MAIN / "train", "--resume-generation", start,
                "--generations", end, "--checkpoint-every", end,
                "--private-gib", 16, "--available-gib", 3, "--seconds", 360, "--restart-seconds", 7200,
                "--max-restarts", 0, "--learner-device", "cuda"]
        jobs.append(dict(arm=arm, allocation=asdict(allocation), reserved=list(allocation.reserved),
                         argv=list(map(str, argv)), env=env))
    private = instrument((CODE / "ppo_timed.py").read_text(encoding="utf-8")).encode()
    return dict(experiment="RL-01", phase=phase, lanes=lanes, root=str(root), start=start,
                updates=UPDATES, warmup=2, budget_gib=BUDGET, required_gib=sum(BUDGET.values()),
                private_timed_sha256=hashlib.sha256(private).hexdigest(), jobs=jobs)


def private_sources():
    files = [p for p in CODE.iterdir() if p.suffix in (".py", ".json", ".pyx")
             and not p.name.startswith("test_")]
    files.extend(CODE / (stem + ".cp314-win_amd64.pyd")
                 for stem in ("_schema12_wire_v4", "_root_roles_v3", "_response_canonical_v2"))
    if any(linked(p) for p in files) or sum(p.stat().st_size for p in files) >= .08 * GIB:
        raise ValueError("Unbudgeted or linked sources")
    return files


def freeze(root, expected):
    folder = root / "code"
    folder.mkdir()
    result = {}
    for p in private_sources():
        dest = folder / p.name
        data = (instrument(p.read_text(encoding="utf-8")).encode() if p.name == "ppo_timed.py" else p.read_bytes())
        dest.write_bytes(data)
        result[p.name] = hashlib.sha256(data).hexdigest()
    if result["ppo_timed.py"] != expected:
        raise ValueError("Private integration changed")
    return result


def paused():
    try:
        return sha(MAIN / "STOP") == PAUSE_SHA
    except OSError:
        return False


def verify_inputs():
    from settings import runtime_host

    if not paused():
        raise ValueError("Expected paused main")
    training = MAIN / "train"
    data = check_boundary(training, START)
    check_copy_protocol(read(training / "protocol.json"), data)
    evidence = REPO / "docs/evidence"
    pins = read(evidence / "ppo-cost-v21618.json")["frozen"]["source"]
    pins[DLL.name] = read(evidence / "shared-panels-v21618.json")["inputs"][DLL.name]
    files = dependencies(training, START, data)
    if sum(f.stat().st_size for f in files) >= .1875 * GIB:
        raise ValueError("Unbudgeted boundary")
    paths = (*files, DLL, MAIN / "STOP", HOST / "runtime.json", runtime_host(HOST))
    if {p.name: sha(p) for p in paths} != pins:
        raise ValueError("The launch requires the pinned v21618 files")
    commit = read(ART / "csv44dev-v92-certification/frozen-manifest.json")["arms"]["candidate"]["commit"]
    if not (ART / ("public-ppo-source-" + commit) / "src/sts2rl/native.py").is_file():
        raise ValueError("Stage the certified export before launching")
    return pins, validate_boundary(data)


def verify_plan(manifest):
    """Run the read-only part of launch validation. Never allocate a trial directory."""
    root = Path(manifest["root"])
    if root.exists():
        raise FileExistsError(root)
    if sys.version_info[:2] != (3, 14) or os.name != "nt":
        raise ValueError("Windows CPython 3.14 required")
    for path in (HOST / "client/artifacts/tools/dotnet/dotnet.exe", REPO / ".venv/rocm/Scripts/python.exe"):
        if not path.is_file():
            raise FileNotFoundError(path)
    private_sources()
    manifest["pins"], manifest["boundary"] = verify_inputs()


def idle():
    import psutil
    from ppo_long import system_memory

    if shutil.disk_usage(REPO).free < sum(BUDGET.values()) * GIB:
        raise ValueError("Insufficient disk space including the reserve")
    memory = system_memory()
    if memory["available"] < 11 * GIB or memory["commit_free"] < 20.5 * GIB:
        raise ValueError("Insufficient launch headroom")
    for proc in psutil.process_iter(["name", "pid"]):
        if proc.pid == os.getpid():
            continue
        name = (proc.info["name"] or "").lower()
        if name.startswith("python"):
            try:
                line = " ".join(proc.cmdline()).lower()
            except psutil.NoSuchProcess:
                continue
            if re.search(r"ppo_|pimc|eval|bench_|learner|clip_strength|combat_practice_run", line):
                raise ValueError(f"Possible concurrent job at PID {proc.pid}")
        if name in ("dotnet.exe", "sts2.exe", "sts2headless.exe", "pimcclone.exe"):
            raise ValueError(f"Possible concurrent host at PID {proc.pid}")


def run_job(root, job):
    folder = root / job["arm"]
    if folder.exists() or linked(folder) or (root / "STOP").exists() or not paused():
        raise ValueError("Need a fresh private arm and no pair stop")
    folder.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(
        ("PUBLIC_", "PIMC_", "SILENT_", "STS2_", "DOTNET_", "COMPLUS_", "PYTHON", "COMBAT_PRACTICE_"))}
    with subprocess.Popen(job["argv"], cwd=REPO, env={**env, **job["env"]}) as child:
        while child.poll() is None:
            try:
                if ((root / "STOP").exists() or not paused()
                        or shutil.disk_usage(root).free < 13 * GIB):
                    if not (folder / "STOP").exists():
                        (folder / "STOP").touch()
                time.sleep(1)
            except KeyboardInterrupt:
                (root / "STOP").touch(exist_ok=True)
    if child.returncode or (root / "STOP").exists() or (folder / "STOP").exists() or not paused():
        raise RuntimeError(f"Interrupted private trial in {folder}")
    end = rows(folder / "segments.jsonl")[-1]
    if (end["event"] != "end" or end["emergency"] or end["reason"] is not None
            or end["returncode"] or end["end_generation"] != START + UPDATES):
        raise RuntimeError("Incomplete supervised segment")
    train = folder / "train"
    data = check_boundary(train, START + UPDATES)
    check_copy_protocol(read(train / "protocol.json"), data)
    validate_boundary(data)
    return read_arm(train, Allocation(**job["allocation"]), START, UPDATES)


def execute(manifest, volume_run):
    if manifest["phase"] == "selection":
        if volume_run is None:
            raise ValueError("Supply the completed volume pair")
        evidence = destination(volume_run)
        prior = read(evidence / "report.json")
        if (prior["phase"] != "volume" or prior["exposure_gate"] != "pass"
                or read(evidence / "manifest.json")["lanes"] != manifest["lanes"]):
            raise ValueError("Volume comparison did not support this allocation")
        manifest["volume_run"] = volume_run
    root = Path(manifest["root"])
    idle()
    verify_plan(manifest)
    root.mkdir(parents=True)
    (root / "tmp").mkdir()
    manifest["sources"] = freeze(root, manifest["private_timed_sha256"])
    write(root / "manifest.json", manifest)
    summaries = []
    for job in manifest["jobs"]:
        idle()
        if verify_inputs() != (manifest["pins"], manifest["boundary"]) or {
                p.name: sha(p) for p in (root / "code").iterdir()} != manifest["sources"]:
            raise ValueError("Trial inputs changed")
        summaries.append(run_job(root, job))
        write(root / (job["arm"] + ".json"), summaries[-1])
    report = compare(*summaries, manifest["phase"])
    write(root / "report.json", report)
    print(root / "report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("volume", "selection"))
    parser.add_argument("--lanes", type=int, default=3)
    parser.add_argument("--name", required=True)
    parser.add_argument("--volume-run", help="Completed volume pair name, required to execute selection")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-inputs", action="store_true", help="Check pinned inputs and print a read-only plan")
    mode.add_argument("--execute", action="store_true", help="Launch two GPU jobs sequentially after approval")
    args = parser.parse_args()
    manifest = plan(args.phase, args.lanes, args.name)
    if args.execute:
        execute(manifest, args.volume_run)
    else:
        if args.verify_inputs:
            verify_plan(manifest)
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
