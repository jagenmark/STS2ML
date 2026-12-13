"""Private RL-01 or REG-07 pair. Default mode prints a plan without starting workers."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import reg07

sys.path.insert(0, str(reg07.CODE))
import combat_practice_run as practice
import perf04 as perf
from combat_practice_report import compare, read_arm, rows
from perf04_protocol import require, stamp


START = practice.START
END = START + practice.UPDATES
FAST = perf.BASE / "perf04_shared.dll"
PRESERVED = perf.BASE / "preserved-v21618"
PAUSE = perf.MAIN / "STOP"


def plan(name, mode, fast=False, preserved=False, start=None):
    require(mode in ("volume", "selection", "acc4", "acc8"), "Unknown trial")
    accumulation = mode.startswith("acc")
    require(start is None or (not preserved and not accumulation and start > START),
            "--start requires a newer main boundary and RL-01 without --preserved")
    spec = practice.plan("selection" if mode == "selection" else "volume", 3, name,
                         start=start if start is not None else START, local_refresh=fast and not accumulation)
    root = Path(spec["root"])
    if accumulation:
        spec.update(experiment="REG-07", phase=mode, lanes=0)
        del spec["private_timed_sha256"]
    spec.update(fast=fast, preserved=preserved)
    for job in spec["jobs"]:
        argv, env = job["argv"], job["env"]
        if preserved:
            argv[argv.index("--resume-from") + 1] = str(PRESERVED)
        if fast:
            env.update(perf.OPTIONS, PUBLIC_SCHEMA13_DLL=str(FAST))
        if accumulation:
            env["PUBLIC_FULL_DIAGNOSTICS_THROUGH"] = str(END)
            job["factor"] = 1 if job["arm"] == "control" else int(mode[-1])
            job.pop("allocation")
            job.pop("reserved")
            env.pop("COMBAT_PRACTICE_ALLOCATION")
            argv[3] = str(root / ("code-" + job["arm"]) / "ppo_long.py")
    return spec


def private_files(job):
    if "factor" in job:
        return reg07.sources(job["factor"])
    return {p.name: (practice.instrument(p.read_text(encoding="utf-8")).encode()
                     if p.name == "ppo_timed.py" else p.read_bytes()) for p in practice.private_sources()}


def _targets_main(cmdline):
    main_key = perf.MAIN.name.lower()
    for i, arg in enumerate(cmdline):
        if Path(arg).name.lower() == "ppo_long.py":
            rest = cmdline[i + 1 :]
            if not rest:
                return False
            target = rest[1] if rest[0] == "_segment" and len(rest) > 1 else rest[0]
            return main_key in target.lower()
    return False


def main_running():
    import psutil
    me = os.getpid()
    for proc in psutil.process_iter(["name"]):
        if proc.pid == me:
            continue
        if (proc.info["name"] or "").lower().startswith(("python", "py.exe")):
            try:
                cmdline = proc.cmdline()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            if _targets_main(cmdline):
                return True
    return False


def paused(spec):
    try:
        marker = PAUSE.read_bytes()
        note = marker.decode("utf-8-sig").strip()
        temporary = re.fullmatch(r"Manual pause requested for RL-01 by [^\r\n]+", note)
        return (not perf.linked(PAUSE) and reg07.sha(marker) == spec["pause_sha"]
                and "overnight safety hold" not in note.lower()
                and (temporary or (spec["start"] == START and note.startswith("Manual pause requested")))
                and not (perf.BASE / "main01.lock").exists()
                and not (perf.ART / "batch-walltime-ab/gpu-reserved.json").exists()
                and not main_running())
    except (OSError, UnicodeError):
        return False


def fast_receipt(*, reconstruct=False):
    trial = perf.output("refresh03")
    approved = perf.read(perf.REPO / "docs/evidence/refresh03.json")
    manifest = perf.read(trial / "manifest.json")
    report = perf.read(trial / "report.json")
    require(not (trial / "failure.json").exists() and not (trial / "STOP").exists()
            and report["decision"] == approved["decision"] == "candidate_checks_passed"
            and stamp(manifest) == report["manifest"] == approved["manifest"]
            and manifest["dlls"]["B"] == str(FAST) and manifest["critic_refresh"] == "local"
            and FAST.resolve() == FAST and perf.digest(FAST) == manifest["external"][str(FAST)],
            "Invalid refresh03 receipt or fast DLL")
    if reconstruct:
        require(perf.process(trial, manifest) == report, "Failed refresh03 reconstruction")
    return manifest["external"][str(FAST)]


def inputs(spec):
    require(paused(spec), "Expected an unchanged pause and exclusive access")
    start = spec["start"]
    if not spec["preserved"] and start == START:
        pins, boundary = practice.verify_inputs()
    else:
        train = PRESERVED if spec["preserved"] else perf.MAIN / "train"
        require(train.resolve() == train, "Linked checkpoint source")
        if not spec["preserved"]:
            from ppo_long import latest_boundary
            last = perf.rows(perf.MAIN / "segments.jsonl")[-1]
            require(last["event"] == "end" and last["reason"] == "user" and not last["emergency"]
                    and not last["returncode"] and last["end_generation"] == latest_boundary(train) == start,
                    "Expected the latest cleanly paused main checkpoint")
        pins = perf.boundary(train, start)
        historical = perf.read(perf.REPO / "docs/evidence/ppo-cost-v21618.json")["frozen"]["source"]
        from settings import runtime_host
        for path in (perf.HOST / "runtime.json", runtime_host(perf.HOST)):
            pins[path.name] = perf.digest(path)
        if spec["preserved"]:
            require(pins == {k: v for k, v in historical.items() if k != "STOP"}, "Archive mismatch")
        else:
            require(all(pins[k] == historical[k] for k in ("protocol.json", "runtime.json", "Sts2Headless.dll")),
                    "Main protocol or host changed")
        boundary = practice.validate_boundary(perf.read(train / f"boundary-{start}.json"))
        pins[perf.DLL.name] = perf.digest(perf.DLL)
        require(pins[perf.DLL.name] == perf.read(perf.REPO / "docs/evidence/shared-panels-v21618.json")
                ["inputs"][perf.DLL.name], "Saved DLL changed")
    if spec["fast"]:
        pins[FAST.name] = fast_receipt()
    return dict(pins=pins, boundary=boundary)


def verify(spec):
    require(sys.version_info[:2] == (3, 14) and os.name == "nt", "Windows CPython 3.14 required")
    root = Path(spec["root"])
    require(not root.exists(), "Use a fresh trial name")
    for path in (perf.HOST / "client/artifacts/tools/dotnet/dotnet.exe",
                 perf.REPO / ".venv/rocm/Scripts/python.exe"):
        require(path.is_file(), f"Missing runtime {path}")
    commit = perf.read(perf.CERT)["arms"]["candidate"]["commit"]
    require((perf.ART / ("public-ppo-source-" + commit) / "src/sts2rl/native.py").is_file(),
            "Missing certified export")
    practice.private_sources()
    spec["pause_sha"] = perf.digest(PAUSE)
    spec["inputs"] = inputs(spec)
    spec["launcher"] = perf.digest(Path(__file__))
    spec["sources"] = {}
    for job in spec["jobs"]:
        folder = Path(job["argv"][3]).parent.name
        if folder not in spec["sources"]:
            spec["sources"][folder] = {n: reg07.sha(b) for n, b in private_files(job).items()}
    return spec


def audit_metrics(metrics, job, fast, start=START, updates=practice.UPDATES):
    factor = job.get("factor", 1)
    require([m["version"] for m in metrics] == list(range(start, start + updates)), "Missing updates")
    for m in metrics:
        json.dumps(m, allow_nan=False)
        require(m["behavior_version"] == m["version"] - 1 and m["rollout_id"] == m["version"]
                and m["unique"] == 24576 and m["epochs"] == 2 and m["horizon"] == m["minibatch"] == 1024
                and m["optimizer_steps"] == 48 // factor and m["learning_rate"] == .00005
                and m["gamma"] == 1 and m["gae_lambda"] == .95 and m["learner_fast_packed"]
                and m["ema_steps"] == start * 48 + (m["version"] + 1 - start) * (48 // factor),
                "Unexpected optimizer or rollout protocol")
        require(not any(m[k] for k in ("segment_restore_resets", "replay_save_capture_failures",
                                       "replay_save_restore_failures")), "Invalid restore")
        require(sorted(m["actor_panel_status"]) == (["publisher"] + ["reader"] * 7 if fast else ["private"] * 8)
                and (m["learner_gather_plans"] >= 48 if fast else m["learner_gather_plans"] == 0),
                "Unexpected execution path")
        if "factor" in job:
            require(m["reg07_factor"] == factor and m["microbatches"] == 48
                    and m["ema_step_decay"] == .999 ** factor, "Accumulation mismatch")
        else:
            require("reg07_factor" not in m, "Mixed interventions")
            if fast or start > START:
                refresh = m.get("critic_refresh") or {}
                require(job["env"].get("PUBLIC_CRITIC_REFRESH") == "local"
                        and job["env"].get("PUBLIC_DETERMINISTIC_GPU") == "1"
                        and refresh.get("mode") == "local" and 0 < refresh.get("anchors", 0) <= m["unique"]
                        and refresh.get("successors") == 0, "Invalid local critic refresh")
    if fast:
        require(any("next_prefetch_ready" in m for m in metrics), "Early reading absent")


def arm_report(spec, job):
    start = spec["start"]
    target = start + practice.UPDATES
    folder = Path(spec["root"]) / job["arm"]
    journal = rows(folder / "segments.jsonl")
    require([r["event"] for r in journal] == ["supervisor", "start", "end"], "Unexpected restart")
    info, _, end = journal
    require(info["generation"] == start and info["target"] == target and info["commit_smith"]
            and info["inference_library"] == job["env"]["PUBLIC_SCHEMA13_DLL"]
            and info["runtime"] == str(perf.HOST) and not end["emergency"] and end["reason"] is None
            and not end["returncode"] and end["end_generation"] == target, "Invalid supervisor")
    train = folder / "train"
    perf.boundary(train, target)
    practice.validate_boundary(perf.read(train / f"boundary-{target}.json"))
    episodes, = train.glob("episodes-*.jsonl")
    perf.episodes(rows(episodes))
    path, = train.glob("metrics-*.jsonl")
    metrics = rows(path)
    audit_metrics(metrics, job, spec["fast"], start)
    hashes = {v: spec["inputs"]["pins"][f"v{v}.npz"] for v in (start-1, start)}
    for m in metrics:
        require(m["behavior_sha"] == hashes[m["version"] - 1], "Broken lagged weight chain")
        hashes[m["version"] + 1] = m["sha"]
    for v in (target-1, target):
        require(perf.digest(train / f"v{v}.npz") == hashes[v], "Endpoint mismatch")
    if "allocation" in job:
        result = read_arm(train, practice.Allocation(**job["allocation"]), start, practice.UPDATES)
    else:
        elapsed = metrics[-1]["seconds"] - metrics[1]["seconds"]
        require(elapsed > 0, "Invalid timing")
        result = dict(factor=job["factor"], decisions=6 * 24576, seconds=elapsed,
                      decisions_per_second=6 * 24576 / elapsed,
                      gradient_norm_max=max(m["gradient_norm_max"] for m in metrics),
                      loss=[m["loss_mean"] for m in metrics],
                      movement={str(m["version"]): m["reg07_movement"] for m in metrics
                                if "reg07_movement" in m},
                      actor_kl=[m.get("approximate_kl") for m in metrics])
        require(result["movement"], "Missing policy diagnostic")
    result["metrics_sha256"] = perf.digest(path)
    return result, [m["minibatch_order_sha256"] for m in metrics]


def result(spec):
    (control, first), (candidate, second) = [arm_report(spec, j) for j in spec["jobs"]]
    require(first == second, "Different minibatch order")
    if spec["experiment"] == "RL-01":
        return compare(control, candidate, spec["phase"])
    return dict(phase=spec["phase"], control=control, candidate=candidate, strength="unmeasured",
                relative_speed=candidate["decisions_per_second"] / control["decisions_per_second"])


def verify_sources(spec):
    for folder, pins in spec["sources"].items():
        actual = {p.name: perf.digest(p) for p in (Path(spec["root"]) / folder).iterdir()}
        require(actual == pins, "Private code changed")


def replay(name):
    root = practice.destination(name)
    spec = perf.read(root / "manifest.json")
    expected = plan(name, spec["phase"], spec["fast"], spec["preserved"],
                    spec["start"] if spec["start"] != START else None)
    require(all(spec[k] == v for k, v in expected.items()), "Unexpected plan")
    require(not (root / "STOP").exists() and not any((root / j["arm"] / "STOP").exists()
            for j in spec["jobs"]), "Interrupted pair")
    verify_sources(spec)
    report = result(spec)
    report["plan_sha256"] = stamp(spec)
    require(report == perf.read(root / "report.json"), "Report mismatch")
    return spec, report


def run_arm(root, spec, job, *, timed=None):
    import psutil
    practice.idle()
    require(not any((p.info["name"] or "").lower() == "league of legends.exe"
                    for p in psutil.process_iter(["name"])), "Game active")
    require(paused(spec), "Pause or exclusive access changed")
    sample = perf.sample(root)
    query = ("$ErrorActionPreference='Stop'; "
             "$g=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine; "
             "if (!$g) {throw 'No GPU counters'}; ($g | Measure-Object UtilizationPercentage -Maximum).Maximum")
    sample.update(graphics=float(subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-Command", query], timeout=15, text=True)),
        cpu=psutil.cpu_percent(interval=2))
    perf.resources(sample, initial=spec["budget_gib"])
    require(not (root / "STOP").exists() and inputs(spec) == spec["inputs"], "Stopped or changed inputs")
    verify_sources(spec)
    folder = root / job["arm"]
    folder.mkdir()
    env = {k: v for k, v in perf.environment({}).items() if not k.upper().startswith("COMBAT_PRACTICE_")}
    env.update(job["env"])
    with (root / (job["arm"] + ".log")).open("xb") as log:
        require(paused(spec) and not (root / "STOP").exists(), "Stopped before launch")
        proc = subprocess.Popen(job["argv"], cwd=perf.REPO, env=env, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            while proc.poll() is None:
                require(paused(spec) and not (root / "STOP").exists()
                        and shutil.disk_usage(root).free >= 13.75 * perf.GIB, "Safety stop")
                if timed is not None:
                    timed.observe(folder)
                time.sleep(1)
        except BaseException:
            try:
                (folder / "STOP").touch(exist_ok=False)
            except FileExistsError:
                pass
            proc.wait()
            raise
    require(proc.returncode == 0 and (timed is not None or not (folder / "STOP").exists()) and not (root / "STOP").exists()
            and inputs(spec) == spec["inputs"], "Incomplete arm")
    verify_sources(spec)
    if timed is None:
        arm_report(spec, job)
    else:
        timed.finish(folder, job)


def execute(spec, *, timed_factory=None):
    import msvcrt
    root = Path(spec["root"])
    practice.BASE.mkdir(exist_ok=True)
    with (practice.BASE / "learning.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        practice.idle()
        if spec["fast"]:
            require(fast_receipt(reconstruct=True) == spec["inputs"]["pins"][FAST.name], "Fast DLL changed")
        root.mkdir()
        (root / "tmp").mkdir()
        perf.save(root / "manifest.json", spec)
        for job in spec["jobs"]:
            folder = Path(job["argv"][3]).parent
            if not folder.exists():
                folder.mkdir()
                for name, data in private_files(job).items():
                    (folder / name).write_bytes(data)
        verify_sources(spec)
        for job in spec["jobs"]:
            run_arm(root, spec, job, timed=timed_factory(spec) if timed_factory else None)
        perf.save(root / "report.json", dict(result(spec), plan_sha256=stamp(spec)))
        return replay(root.name.removeprefix("pair-"))[1]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("volume", "selection", "acc4", "acc8", "report"))
    cli.add_argument("--name", required=True)
    cli.add_argument("--fast", action="store_true")
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--preserved", action="store_true")
    source.add_argument("--start", type=int, help="Latest paused main generation after v21618 (RL-01)")
    cli.add_argument("--volume-run")
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--verify-inputs", action="store_true")
    action.add_argument("--execute", metavar="PLAN_SHA256")
    args = cli.parse_args()
    if args.mode == "report":
        print(json.dumps(replay(args.name)[1], indent=2))
        return
    spec = plan(args.name, args.mode, args.fast, args.preserved, args.start)
    if args.verify_inputs or args.execute is not None:
        verify(spec)
        if args.mode == "selection":
            require(args.volume_run is not None, "A completed volume pair is required")
            prior, report = replay(args.volume_run)
            require(prior["phase"] == "volume" and prior["fast"] == spec["fast"]
                    and prior["jobs"][0]["env"].get("PUBLIC_CRITIC_REFRESH")
                    == spec["jobs"][0]["env"].get("PUBLIC_CRITIC_REFRESH")
                    and prior["sources"] == spec["sources"] and report["exposure_gate"] == "pass",
                    "Repeat volume verification before selection")
            spec["volume_run"] = args.volume_run
    if args.execute is not None:
        require(stamp(spec) == args.execute, "Changed plan")
        print(json.dumps(execute(spec), indent=2))
    else:
        print(json.dumps(dict(plan=spec, sha256=stamp(spec)), indent=2))


if __name__ == "__main__":
    main()
