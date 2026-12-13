"""Plan, authorize or independently audit the private Windows PERF-04 crossover."""

import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from checkpoint_files import check_boundary, check_copy_protocol, dependencies, linked
from perf04_probe import transform, GRAD_LIMIT
from perf04_protocol import (
    BATCH, CAP, Chain, GIB, INTERVAL, LIMITS, ORDER, RESUME, SECONDS, SMOKE, START,
    actor_gate, budget, crossover, digest, read, require, resources, rows, stamp,
)


CODE = Path(__file__).resolve().parent
REPO = CODE.parents[2]
ART = REPO / "artifacts"
MAIN = ART / "public-ppo-schema13-v114-main"
HOST = ART / "public-ppo-schema13-v114-fast18b"
DLL = ART / "public-ppo-schema13-fp32/schema13_tokens7.dll"
BASE = REPO / "perf04-runs"
DEPS = ART / "public-ppo-schema13-wire-deps"
CERT = ART / "csv44dev-v92-certification/frozen-manifest.json"
EXTENSIONS = ("_schema12_wire_v4", "_root_roles_v3", "_response_canonical_v2")
SCRUB = ("PUBLIC_", "PIMC_", "SILENT_", "STS2_", "DOTNET_", "COMPLUS_", "PYTHON", "PERF04_")
COMMON = dict(PUBLIC_MODEL_SCHEMA="13", PUBLIC_SCHEMA13_FASTWIRE="1", PUBLIC_SCHEMA13_ROW_REFS="1",
              PUBLIC_SCHEMA13_INFERENCE="native", PUBLIC_SCHEMA13_GPU_FAST="1", PUBLIC_PREFIGHT_HEAD="1",
              PUBLIC_COMMIT_SMITH="1", PUBLIC_MINIBATCH="1024", PUBLIC_HORIZON="1024",
              PUBLIC_ACTOR_LANES="3", PUBLIC_ROLLOUT_MODE="overlap", PUBLIC_LEARNER_BF16="0",
              PUBLIC_LINEAR_BF16="0", PUBLIC_PATCH_RUNTIME=str(HOST), DOTNET_ReadyToRun="0",
              DOTNET_TieredCompilation="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
              MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
OPTIONS = dict(PUBLIC_EARLY_READ="1", PUBLIC_SCHEMA13_DIRECT_PIPE="1", PUBLIC_SCHEMA13_GATHER_GRADIENT="1")
FLAGS = """--continue --schema 13 --layers 4 --width 256 --heads 8 --act-list seeded --lr 0.00005
--gamma 1.0 --replay-fraction 0.12 --replay-save-backed --no-replay-boss-only --replay-min-act 1
--seed-replay-fraction 0.05 --seed-replay-min-act 3 --seed-replay-max-uses 1 --seed-replay-window 8192
--seed-replay-min-visits 8 --act1-elite-bonus 0.0 --private-gib 16 --available-gib 3
--restart-seconds 7200 --max-restarts 0 --learner-device cuda""".split()


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def environment(overrides):
    return {**{k: v for k, v in os.environ.items() if not k.upper().startswith(SCRUB)}, **overrides}


def output(run_id):
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,23}", run_id), "Invalid run identifier")
    root = BASE / ("trial-" + run_id)
    require(not linked(BASE) and not linked(root) and root.resolve() == root, "Linked trial directory")
    return root


def plan(root, objective, shared):
    require(objective in ("actor", "learner"), "Select one objective for the entire crossover")
    shared = shared.resolve()
    require(shared.suffix.lower() == ".dll" and shared != DLL and not shared.is_relative_to(root),
            "Use an independent shared DLL")
    dlls = {"A": str(DLL), "B": str(shared)}
    code = root / "code"
    jobs = []
    temp = str(root / "tmp")
    common = dict(COMMON, TEMP=temp, TMP=temp, TMPDIR=temp)
    python = [sys.executable, "-B", "-u"]
    gate = [*python, code / "bench_schema13_actors.py", MAIN / "train/v21618.npz", root / "actors",
            "--actors", 8, "--lanes", 3, "--steps", 128, "--windows", 1,
            "--paused-run", MAIN, "--commit-smith", "--order", "A", "B"]
    for variant, dll in dlls.items():
        gate.extend(["--variant", variant, HOST, dll, "v4", "--no-ready-to-run", variant, "--row-refs",
                     variant, "--roles", variant, code, "--source", variant, code])
    jobs.append(dict(tag="actors", phase="gate", argv=list(map(str, gate)), env=common, budget=budget()))
    for i, tag in enumerate(("pilot", *ORDER)):
        variant = "B" if not i else tag[0]
        env = dict(common, PUBLIC_SCHEMA13_DLL=dlls[variant])
        if variant == "B":
            env.update(OPTIONS)
        for phase in (("pilot",) if not i else ("timed", "resume")):
            folder = code if i else root / "probe"
            target = {"timed": START + CAP, "resume": f"{{boundary+{RESUME}}}", "pilot": START + SMOKE}[phase]
            command = [*python, folder / "ppo_long.py", root / tag, "--runtime", HOST, *FLAGS,
                       "--checkpoint-every", INTERVAL, "--seconds", SECONDS if phase == "timed" else 360,
                       "--generations", target]
            remaining = budget(5-i if i else 4, pilot=not i)
            if phase == "resume":
                # The copy, timed checkpoints and timed logs already occupy the volume.
                remaining["retained"] -= 1.
            jobs.append(dict(tag=tag, phase=phase, env=env, argv=list(map(str, command)), budget=remaining))
    evidence = REPO / "docs/evidence"
    pins = read(evidence / "ppo-cost-v21618.json")["frozen"]["source"]
    pins[DLL.name] = read(evidence / "shared-panels-v21618.json")["inputs"][DLL.name]
    return dict(experiment="PERF-04", objective=objective, order=list(ORDER), root=str(root),
                source=str(MAIN / "train"), expected=pins, dlls=dlls, jobs=jobs, clear_prefixes=list(SCRUB),
                limits_gib=LIMITS, total_required_gib=sum(budget().values()), max_gradient_drift=GRAD_LIMIT,
                measured_seconds=SECONDS, checkpoint_every=INTERVAL, resume_updates=RESUME,
                generated={key: {name: sha256(transform(name, (CODE / name).read_bytes(), objective,
                                                       smoke=key == "probe")).hexdigest()
                                 for name in ("ppo_actor.py", "ppo_timed.py", "ppo_learner.py", "bench_schema13_actors.py")}
                           for key in ("code", "probe")})


def quick_plan(root, objective, shared, *, local_refresh=False, ordinary_gradient=False, deterministic=False):
    """Check B on a private boundary without estimating a speedup."""
    require(objective == "actor", "Quick handoff requires ordinary PPO")
    m = plan(root, objective, shared)
    gate, pilot = m["jobs"][:2]
    resume = next(j for j in m["jobs"] if j["tag"] == "B1" and j["phase"] == "resume")
    for job in (pilot, resume):
        old = str(root / job["tag"])
        job["argv"][job["argv"].index(old)] = str(root / "B0")
        job["tag"] = "B0"
    for job in (gate, pilot, resume):
        job["budget"] = budget(1)
    if deterministic:
        for job in (pilot, resume):
            job["env"]["PUBLIC_DETERMINISTIC_GPU"] = "1"
    if ordinary_gradient:
        m["ordinary_gradient"] = True
        for job in (pilot, resume):
            del job["env"]["PUBLIC_SCHEMA13_GATHER_GRADIENT"]
    if local_refresh:
        m["critic_refresh"] = "local"
        for job in (pilot, resume):
            job["env"]["PUBLIC_CRITIC_REFRESH"] = "local"
    m.update(mode="quick", jobs=[gate, pilot, resume], order=["B0"], measured_seconds=0,
             total_required_gib=sum(gate["budget"].values()))
    return m


def command(job, start):
    return [str(start + RESUME) if arg == f"{{boundary+{RESUME}}}" else arg for arg in job["argv"]]


def pause():
    marker = (MAIN / "STOP").read_bytes()
    require(sha256(marker).hexdigest() == "66acb0bb0005fc0cd2885921b21c178bff79e2ce5ad384a6e4d57a185b862bc2"
            or marker.decode("utf-8-sig").strip() == "Manual pause requested",
            "Main manual pause changed")


def boundary(train, version):
    marker = check_boundary(train, version)
    check_copy_protocol(read(train / "protocol.json"), marker)
    require("weights" in marker and (version == START or "optimizer_sha256" in marker)
            and all(len(a["lanes"]) == 2 for a in marker["actors"]), "Incomplete lagged checkpoint")
    files = dependencies(train, version, marker)
    require(sum(p.stat().st_size for p in files) <= .1875 * GIB, "Checkpoint exceeded storage allowance")
    return {p.name: digest(p) for p in files}


def inputs(manifest):
    pause()
    last = rows(MAIN / "segments.jsonl")[-1]
    require(last["event"] == "end" and last["end_generation"] == START and not last["returncode"]
            and not last["emergency"], "Main is not cleanly paused at v21618")
    pins = boundary(MAIN / "train", START)
    runtime = HOST / "runtime.json"
    host, = [HOST / f for f in read(runtime)["files"] if f.endswith("/Sts2Headless.dll")]
    for p in (MAIN / "STOP", runtime, host, DLL):
        pins[p.name] = digest(p)
    require(pins == manifest["expected"], "Historical input changed")
    shared = Path(manifest["dlls"]["B"])
    require(not shared.samefile(DLL) and digest(shared) != pins[DLL.name], "Identical DLLs")
    arm = read(CERT)["arms"]["candidate"]
    require((ART / ("public-ppo-source-" + arm["commit"]) / "src/sts2rl/native.py").is_file(),
            "Stage the certified export before PERF-04")
    codec, = (DEPS / "msgspec").glob("_core*.pyd")
    return {str(p): digest(p) for p in (shared, CERT, Path(sys.executable), codec, DEPS / "schema13_sparse2.dll",
                                         REPO / ".venv/rocm/Scripts/python.exe")}


def freeze(manifest, destination=None):
    names = [p for p in CODE.iterdir() if p.suffix in (".py", ".json", ".pyx")
             and not p.name.startswith("test_")]
    names.extend(CODE / f"{n}.cp314-win_amd64.pyd" for n in EXTENSIONS)
    require(sum(p.stat().st_size for p in names) < .08 * GIB, "Oversize source snapshot")
    result = {}
    for key in ("code", "probe"):
        if destination:
            (destination / key).mkdir()
        hashes = {}
        for path in names:
            data = transform(path.name, path.read_bytes(), manifest["objective"], smoke=key == "probe")
            hashes[path.name] = sha256(data).hexdigest()
            if destination:
                (destination / key / path.name).write_bytes(data)
        require(manifest["generated"][key].items() <= hashes.items(), "Source changed during preparation")
        result[key] = hashes
    return result


def verify_code(root, manifest):
    for name, hashes in manifest["snapshot"].items():
        require({p.name: digest(p) for p in (root / name).iterdir()} == hashes, "Private code changed")


def tmp_bytes(folder):
    total = 0
    if folder.exists():
        for directory, _, files in os.walk(folder):
            for name in files:
                try:
                    total += (Path(directory) / name).stat().st_size
                except FileNotFoundError:
                    pass
    return total


def sample(root, proc=None):
    import psutil
    from ppo_long import PerformanceInformation

    private = tree_cpu = 0
    owned = {os.getpid()}
    if proc:
        try:
            parent = psutil.Process(proc.pid)
            for child in [parent, *parent.children(recursive=True)]:
                owned.add(child.pid)
                try:
                    with child.oneshot():
                        times = child.cpu_times()
                        tree_cpu += times.user + times.system
                        private += child.memory_info().private
                except psutil.NoSuchProcess:
                    continue
        except psutil.NoSuchProcess:
            if proc.poll() is None:
                raise
    conflicts = []
    for other in psutil.process_iter(["name", "pid"]):
        if other.pid in owned:
            continue
        name = (other.info["name"] or "").lower()
        try:
            if name.startswith("python") or name == "py.exe":
                line = " ".join(other.cmdline()).lower()
                if not re.search(r"ppo_|pimc|ema_eval|eval_ema|evaluation|bench_schema|learner|clip_strength", line):
                    continue
            elif name not in ("dotnet.exe", "sts2.exe", "sts2headless.exe", "pimcclone.exe"):
                continue
            # A compiler or host can spawn after the tree sample.
            if not proc or not any(p.pid in owned for p in other.parents()):
                conflicts.append(other.pid)
        except psutil.NoSuchProcess:
            continue
    system = PerformanceInformation()
    require(ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(system), ctypes.sizeof(system)),
            "No Windows memory counters")
    page = system.page_size / GIB
    cpu = psutil.cpu_times()
    return dict(t=time.perf_counter(), tree_cpu=tree_cpu, busy_cpu=cpu.user + cpu.system,
                available=system.physical_available * page, committed=system.commit_total * page,
                commit=(system.commit_limit-system.commit_total)*page, private=private/GIB,
                temp=(tmp_bytes(root / "tmp")+tmp_bytes(root / "actors"))/GIB,
                disk=shutil.disk_usage(REPO).free/GIB, conflicts=conflicts)


def preflight(root, remaining):
    import psutil

    pause()
    require(not (root / "STOP").exists(), "Private stop requested")
    data = sample(root)
    resources(data)
    query = ("$ErrorActionPreference='Stop'; $g=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine; "
             "if (!$g) {throw 'No GPU counters'}; ($g | Measure-Object UtilizationPercentage -Maximum).Maximum")
    data.update(graphics=float(subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", query],
                                                       timeout=15, text=True)), cpu=psutil.cpu_percent(interval=2))
    resources(data, initial=remaining)
    return data


def new_chain(job, manifest, start, hashes):
    candidate = job["tag"].startswith("B") or job["phase"] == "pilot"
    return Chain(start, hashes, candidate, manifest["dlls"]["B" if candidate else "A"],
                 manifest["objective"], smoke=job["phase"] == "pilot",
                 ordinary_gradient=manifest.get("ordinary_gradient", False))


def incremental(path, offset):
    """Leave a partial last line for the next poll. Reject it in final audit."""
    if not path.exists():
        return [], offset
    with path.open("rb") as stream:
        stream.seek(offset)
        chunk = stream.read()
    end = chunk.rfind(b"\n") + 1
    return [json.loads(line) for line in chunk[:end].splitlines()], offset + end


def episodes(events):
    require(not any(e["status"] == "host_error" or e.get("phase") in ("recover", "segment_restore")
                    for e in events), "Host or recovery failure")


def monitor(root, job, manifest, start, hashes, stream):
    tag, phase = job["tag"], job["phase"]
    directory = root / tag
    gate = phase == "gate"
    argv = command(job, start)
    offsets = {"metrics": 0, "episodes": 0}
    chain = None if gate else new_chain(job, manifest, start, hashes)
    with (root / f"{tag}-{phase}.log").open("xb") as log:
        begin = time.perf_counter()
        proc = subprocess.Popen(argv, cwd=REPO, env=environment(job["env"]), stdout=log,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            while proc.poll() is None:
                pause()
                require(not (root / "STOP").exists() and not (directory / "STOP").exists(), "Operator stop")
                item = sample(root, proc)
                print(json.dumps(item, allow_nan=False), file=stream, flush=True)
                resources(item)
                require(item["t"] - begin < (SECONDS if phase == "timed" else 600) + 180, "Overrun")
                if chain:
                    for key in offsets:
                        for path in (directory / "train").glob(f"{key}-{start}-*.jsonl"):
                            batch, offsets[key] = incremental(path, offsets[key])
                            if key == "episodes":
                                episodes(batch)
                            else:
                                for row in batch:
                                    chain.append(row)
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            # A failed or interrupted experiment is never retried. Only the
            # private supervisor owns its children and their emergency limits.
            (root / "STOP").touch()
            if not gate:
                (directory / "STOP").touch()
            proc.wait()
            raise
        elapsed = time.perf_counter() - begin
        require(proc.returncode == 0, f"{tag} {phase} failed, see private logs")
        return elapsed


def check_segment(directory, job, manifest, start, hashes, wall, samples):
    phase = job["phase"]
    timed = phase == "timed"
    train = directory / "train"
    journal = rows(directory / "segments.jsonl")
    quick = manifest.get("mode") == "quick"
    index = (3 if quick else 4) if phase == "resume" else 0
    count = 4 if timed else 3
    section = journal[index:index+count]
    expected = ["supervisor", "start"] + (["boundary_requested"] if timed else []) + ["end"]
    require([e["event"] for e in section] == expected, "Unexpected stop or restart")
    info, first, *_, end = section
    require(first["segment"] == end["segment"] and not end["returncode"] and not end["emergency"]
            and info["generation"] == first["generation"] == end["start_generation"] == start
            and info["inference"] == "native" and info["commit_smith"] and info["target_unique_per_second"] is None
            and info["inference_library"] == job["env"]["PUBLIC_SCHEMA13_DLL"]
            and info["runtime"] == str(HOST) and info["checkpoint_every"] == INTERVAL
            and info["private_gib"] == 16 and info["available_gib"] == 3 and wall >= end["seconds"] > 0,
            "Supervisor or timing mismatch")
    version = end["end_generation"]
    if timed:
        require(info["seconds"] == SECONDS and info["target"] == START + CAP
                and section[2]["reason"] == end["reason"] == "duration"
                and SECONDS <= section[2]["seconds"] <= SECONDS + 5, "Invalid fixed duration")
    else:
        require(end["reason"] is None and version == start + (SMOKE if phase == "pilot" else RESUME)
                and (len(journal) == index + count or (quick and phase == "pilot" and len(journal) == 6)), "Incomplete pilot or resume")
    suffix = f"{start}-{first['segment']}.jsonl"
    metrics = train / ("metrics-" + suffix)
    events = train / ("episodes-" + suffix)
    episodes(rows(events))
    chain = new_chain(job, manifest, start, hashes)
    for row in rows(metrics):
        chain.append(row)
    loaded = read(train / f"perf04-loaded-{start}.json")
    chain.finish(version, loaded, timed=timed)
    if manifest.get("critic_refresh") == "local":
        require(job["env"]["PUBLIC_CRITIC_REFRESH"] == "local"
                and loaded["critic_refresh"] == ("local" if phase == "resume" else "behavior"),
                "Unexpected critic mode on load")
        for row in chain.data:
            refresh = row["critic_refresh"]
            require(refresh["mode"] == "local" and 0 < refresh["anchors"] <= row["unique"]
                    and refresh["successors"] == 0 and refresh["value_rms"] > 0
                    and refresh["continuation_rms"] > 0, "Missing local critic corrections")
    pins = {}
    for v in sorted({version, *range((start // INTERVAL + 1) * INTERVAL, version + 1, INTERVAL)}):
        published = boundary(train, v)
        require(published["protocol.json"] == hashes["protocol.json"] and
                all(published[f"v{i}.npz"] == chain.chain[i] for i in (v - 1, v)),
                f"Bad publication at {v}")
        pins[str(v)] = published
    receipt = dict(end=version, loaded=loaded, boundaries=pins, metrics=digest(metrics), episodes=digest(events))
    receipt.update(segment_sha256=stamp(section), peak_vram_reserved=max(r["vram_peak_reserved"] for r in chain.data),
                   peak_vram_allocated=max(r["vram_peak_allocated"] for r in chain.data))
    if phase == "pilot":
        receipt["gradient"] = [r["perf04_gradient"] for r in chain.data]
    return receipt, dict(metrics=chain.data, wall=wall, samples=samples)


def summarize_samples(samples, before):
    require(bool(samples), "No monitor coverage")
    for item in samples:
        resources(item)
    return dict(peak_private_gib=max(s["private"] for s in samples),
                peak_system_commit_gib=max(s["committed"] for s in samples),
                peak_temp_gib=max(s["temp"] for s in samples),
                peak_disk_consumed_gib=max(0., before["disk"] - min(s["disk"] for s in samples)),
                min_disk_gib=min(s["disk"] for s in samples), min_ram_gib=min(s["available"] for s in samples),
                min_commit_gib=min(s["commit"] for s in samples))


def process(root, manifest, *, live=False):
    """Reconstruct evidence from raw logs in order, even during the live handoff."""
    verify_code(root, manifest)
    blocks, results = {}, []
    initial = {k: v for k, v in manifest["expected"].items() if k.endswith((".npz", ".pt", ".json"))
               and k != "runtime.json"}
    for job in manifest["jobs"]:
        tag, phase = job["tag"], job["phase"]
        gate = phase == "gate"
        directory = root / tag
        label = f"{tag}-{phase}"
        proof = root / (label + ".json")
        timeline = root / (label + ".jsonl")
        if phase == "resume":
            previous = results[-1]["verification"]
            start, hashes = previous["end"], previous["boundaries"][str(previous["end"])]
        else:
            start, hashes = START, initial
        if live:
            require(inputs(manifest) == manifest["external"], "External inputs changed")
            verify_code(root, manifest)
            before = preflight(root, job["budget"])
            if not gate and phase != "resume":
                from ppo_long import copy_boundary
                directory.mkdir()
                copy_boundary(MAIN / "train", directory / "train", START)
        if not gate:
            require(boundary(directory / "train", start) == hashes, "Private start changed")
        if live:
            with timeline.open("x", encoding="utf-8") as stream:
                wall = monitor(root, job, manifest, start, hashes, stream)
            require(inputs(manifest) == manifest["external"], "External inputs changed")
            verify_code(root, manifest)
            require(not (root / "STOP").exists() and not (directory / "STOP").exists(), "Stop during drain")
            require(tmp_bytes(root / "tmp") < .125 * GIB, "Unexpected temporary log retention")
        else:
            recorded = read(proof)
            before, wall = recorded["before"], recorded["wall"]
        resources(before, initial=job["budget"])
        samples = rows(timeline)
        summary = summarize_samples(samples, before)
        if gate:
            verification = actor_gate(rows(directory / "rollouts.jsonl"), manifest["dlls"])
            verification["rollouts_sha256"] = digest(directory / "rollouts.jsonl")
        else:
            verification, block = check_segment(directory, job, manifest, start, hashes, wall, samples)
            if phase == "timed":
                for other in blocks.values():
                    require(all(a["minibatch_order_sha256"] == b["minibatch_order_sha256"]
                                for a, b in zip(block["metrics"], other["metrics"])), "Unmatched minibatches")
                blocks[tag] = block
            elif phase == "resume":
                require(verification["loaded"]["decisions"] == previous["loaded"]["decisions"] + (start-START)*BATCH,
                        "Decision counter changed on restart")
        result = dict(tag=tag, phase=phase, manifest=stamp(manifest), argv=command(job, start), before=before,
                      wall=wall, timeline=digest(timeline), resources=summary, verification=verification)
        if live:
            save(proof, result)
        else:
            require(result == recorded, f"Changed evidence in {label}")
        results.append(result)
    if manifest.get("mode") == "quick":
        require([(r["tag"], r["phase"]) for r in results] ==
                [("actors", "gate"), ("B0", "pilot"), ("B0", "resume")], "Incomplete quick check")
        return dict(manifest=stamp(manifest), objective=manifest["objective"], phases=results,
                    decision="candidate_checks_passed")
    return dict(manifest=stamp(manifest), objective=manifest["objective"], phases=results,
                **crossover(blocks))


def launch(root, manifest, approval):
    import msvcrt

    require(approval == stamp(manifest), "Approval does not match the preflight manifest")
    BASE.mkdir(exist_ok=True)
    require(not linked(BASE) and not linked(BASE / "perf04.lock"), "Linked output or lock")
    with (BASE / "perf04.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        root.mkdir()
        (root / ".gitignore").write_text("*\n")
        (root / "tmp").mkdir()
        save(root / "manifest.json", manifest)
        try:
            require(freeze(manifest, root) == manifest["snapshot"], "Snapshot changed")
            result = process(root, manifest, live=True)
            require(process(root, manifest) == result, "Independent log reconstruction failed")
            save(root / "report.json", result)
            return result
        except BaseException as error:
            save(root / "failure.json", dict(reason=str(error), decision="retain_saved_settings"))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True)
    parser.add_argument("--shared-dll", type=Path)
    parser.add_argument("--objective", choices=("actor", "learner"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Default. No writes or external checks.")
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--execute", metavar="APPROVED_MANIFEST_SHA256")
    action.add_argument("--report", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Actor parity, B pilot and B restart only")
    parser.add_argument("--local-refresh", action="store_true", help="Use local critic refresh in both quick segments")
    parser.add_argument("--ordinary-gradient", action="store_true", help="Keep the baseline GPU reduction in the quick check")
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic GPU algorithms")
    args = parser.parse_args()
    planner = quick_plan if args.quick else plan
    if args.local_refresh or args.ordinary_gradient or args.deterministic:
        if not args.quick:
            parser.error("Refresh and ordinary gradient options require --quick")
        from functools import partial
        planner = partial(quick_plan, local_refresh=args.local_refresh, ordinary_gradient=args.ordinary_gradient,
                          deterministic=args.deterministic)
    root = output(args.id)
    if args.report:
        require(not (root / "failure.json").exists(), "Failed trial, retain the saved settings")
        manifest = read(root / "manifest.json")
        expected = planner(root, manifest["objective"], Path(manifest["dlls"]["B"]))
        require(manifest == {**expected, "snapshot": manifest["snapshot"], "external": manifest["external"]},
                "Unrecognized plan or changed launcher")
        result = process(root, manifest)
        require(result == read(root / "report.json"), "Report differs from raw evidence")
    else:
        if not args.objective or not args.shared_dll:
            parser.error("Provide --objective and --shared-dll for every new plan")
        manifest = planner(root, args.objective, args.shared_dll)
        result = dict(dry_run=True, plan=manifest, plan_sha256=stamp(manifest))
        if args.preflight or args.execute is not None:
            require(os.name == "nt" and sys.version_info[:2] == (3, 14), "Windows CPython 3.14 required")
            require(not root.exists(), "Use a fresh private output")
            before = preflight(root, manifest["jobs"][0]["budget"])
            manifest.update(external=inputs(manifest), snapshot=freeze(manifest))
            result = dict(preflight=before, manifest=manifest, manifest_sha256=stamp(manifest))
            if args.execute is not None:
                result = launch(root, manifest, args.execute)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
