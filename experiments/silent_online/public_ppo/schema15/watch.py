"""Run controlled Helmer arms sequentially in fresh processes and audit the evidence."""

import gzip
import gc
import hashlib
import json
import shutil
import subprocess
import sys
from time import perf_counter
import numpy as np

from .overlap_runner import ROOT, ROWS, GIB, OPERATING, SHAPES, isolated, safe, write_json

ARMS = (*("x".join(map(str, s)) for s in SHAPES), "schema14-control")
ORDER = (0, 2, 1, 3)
FLOOR = 3500
TARGET = 4200


def summarize(run):
    rows = run["updates"]
    if "error" in run:
        raise ValueError(run["error"])
    for i, r in enumerate(rows):
        if (
            r["version"] != i + 1
            or r["rows"] != ROWS
            or r["epochs"] != 2
            or r["steps"] != 24
            or r["nonfinite"]
            or r["practice"] + r["seed_replay"] + r["fresh"] != ROWS
            or len(r["panel"]) != 3
            or r["lag"] != int(bool(i))
            or r["micro"] != run["micro"]
            or r["target"] != 2 * r["micro"]
            or sum(
                r["gap"].get("gap_" + x + "_rows", 0)
                for x in ("target", "elite", "human", "explore", "seed")
            )
            != ROWS // 4
        ):
            raise ValueError("Incomplete or unmatched workload")
    warm = rows[1:-1]
    if len(warm) < 32 or not all(r["overlap"] for r in rows[:-1]) or rows[-1]["overlap"]:
        raise ValueError("Missing consecutive warm overlap intervals")
    intervals = np.diff([r["start_time"] for r in rows[1:]])
    if not np.all(np.isfinite(intervals) & (intervals > 0)):
        raise ValueError("Invalid clock")
    rate = ROWS * len(warm) / intervals.sum()
    memory = run["memory"]
    fits = (
        safe(memory["min_ram_commit_disk_gib"], OPERATING)
        and memory["peak_private_bytes"] <= 7 * GIB
    )
    return dict(
        warm_intervals=len(warm),
        decisions=len(warm) * ROWS,
        wall_seconds=float(intervals.sum()),
        decisions_s=float(rate),
        p50_s=float(np.median(intervals)),
        p95_s=float(np.percentile(intervals, 95)),
        learner_last=sum(r["learner_last"] for r in warm) / len(warm),
        memory=memory,
        headroom_pass=bool(fits),
        floor_pass=bool(rate >= FLOOR and fits),
        target_pass=bool(rate >= TARGET and fits),
        **{
            k: float(np.mean([r[k] for r in warm]))
            for k in (
                "learner_s",
                "next_collect_s",
                "stage_and_target_s",
                "shard_bytes",
                "panel_bytes",
            )
        },
    )


def choose(results):
    passing = [i for i in ARMS[:3] if results[i]["floor_pass"]]
    if not passing:
        return None
    fastest = max(passing, key=lambda i: results[i]["decisions_s"])
    four = [
        i
        for i in passing
        if i.startswith("4x")
        and results[i]["decisions_s"] >= 0.95 * results[fastest]["decisions_s"]
    ]
    return max(four, key=lambda i: results[i]["decisions_s"]) if four else fastest


def launch(name, arm, micro, count, resume=False):
    isolated()
    gc.collect()
    argv = [
        sys.executable,
        "-u",
        "-m",
        "schema15.s15_main",
        "--arm",
        str(arm),
        "--name",
        name,
        "--micro",
        str(micro),
        "--updates",
        str(count),
    ]
    if resume:
        argv.append("--resume")
    started = perf_counter()
    with (ROOT / (name + ("-restart" if resume else "") + ".log")).open("xb") as log:
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)
    wall = perf_counter() - started
    path = ROOT / name / ("resume.json" if resume else "run.json")
    data = json.loads(path.read_bytes())
    if "error" in data or len(data["updates"]) != count:
        raise RuntimeError("Incomplete child process")
    return data, wall


def verify_restart(grid, resumed, grid_s, restart_s):
    from .manifest import execution_fingerprint

    publication = grid["publication"]
    contract = publication["contract"]
    restored = resumed["restore"]
    if (
        any(
            x.get("execution_fingerprint") != execution_fingerprint()
            for x in (grid, resumed, contract)
        )
        or grid["pid"] == resumed["pid"]
        or resumed["restored_streams"] != 24
        or restored["clock"] != contract["clock"]
        or restored["hashes"] != contract["hashes"]
        or contract["clock"]["version"] != 64
        or len(grid["updates"]) != 64
        or len(resumed["updates"]) != 1
        or resumed["updates"][0]["version"] != 65
        or resumed["updates"][0]["nonfinite"]
        or resumed["updates"][0]["steps"] != 24
    ):
        raise ValueError("Incomplete restart verification")
    inclusive = 64 * ROWS / grid_s
    return dict(
        publication=publication,
        restore=restored,
        verified=True,
        grid_seconds=grid_s,
        restart_through_update_s=restart_s,
        inclusive_decisions_s=inclusive,
        including_restart_decisions_s=65 * ROWS / (grid_s + restart_s),
        passed=inclusive >= FLOOR and summarize(grid)["floor_pass"],
    )


def archive_logs(folder):
    """Compress closed simulator logs between timed runs, verifying each copy."""
    if folder.resolve().parent != ROOT or folder.resolve() != folder:
        raise ValueError("Unexpected log folder")
    for path in folder.glob("lane-*/engine.log"):
        if path.resolve() != path:
            raise ValueError("Unexpected engine log link")
        dest = path.with_suffix(".log.gz")
        with path.open("rb") as src, gzip.open(dest, "xb", compresslevel=1) as out:
            shutil.copyfileobj(src, out, 1024 * 1024)
        with gzip.open(dest, "rb") as saved, path.open("rb") as original:
            if (
                hashlib.file_digest(saved, "sha256").digest()
                != hashlib.file_digest(original, "sha256").digest()
            ):
                raise ValueError("Engine log compression mismatch")
        path.unlink()


def previous(path, micro):
    from .manifest import execution_fingerprint
    from .manifest import manifest_hash
    from .bundle import SIGNATURE
    from .native_actor import DLL

    prior = json.loads(path.read_bytes())
    if (
        prior.get("execution_fingerprint") != execution_fingerprint()
        or prior["status"] not in ("running", "incomplete")
        or prior["micro"] != micro
        or prior["shape_order"] != [ARMS[i] for i in ORDER]
    ):
        raise ValueError("Cannot continue a different or completed gate")
    for key, entry in prior["runs"].items():
        run = entry["run"]
        i = ARMS.index(key)
        expected = list(SHAPES[i]) if i < 3 else None
        if (
            run["manifest"] != manifest_hash()
            or run.get("execution_fingerprint") != execution_fingerprint()
            or (expected and run.get("native") != hashlib.sha256(DLL.read_bytes()).hexdigest())
            or run["bundle"] != SIGNATURE
            or run["shape"] != expected
            or run["micro"] != micro
            or summarize(run) != prior["summary"][key]
        ):
            raise ValueError("Incompatible completed arm")
    return prior


def qualify(name, micro, resume=False):
    from .manifest import execution_fingerprint

    path = ROOT / "qualification.json"
    runs = {}
    evidence = dict(
        status="running",
        execution_fingerprint=execution_fingerprint(),
        shape_order=[ARMS[i] for i in ORDER],
        micro=micro,
        target=2 * micro,
        rows=ROWS,
        steps=24,
        epochs=2,
        groups=8,
        lanes_per_group=3,
        reserved_lanes=6,
        curriculum="gap-v4",
        runs=runs,
        summary={},
        production_shape=None,
        publication=None,
    )
    if resume:
        old = previous(path, micro)
        runs.update(old["runs"])
        evidence["summary"].update(old["summary"])
        evidence["interruptions"] = old.get("interruptions", []) + [
            dict(active=old.get("active"), error=old.get("error"), reason=old.get("reason"))
        ]
    elif path.exists():
        raise FileExistsError("Preserve prior evidence or use --resume")
    summary = evidence["summary"]
    try:
        for i in ORDER:
            key = ARMS[i]
            if key in summary:
                continue
            evidence["active"] = folder = f"{name}_arm{i}"
            write_json(path, evidence)
            print("Starting", folder, flush=True)
            data, wall = launch(folder, i, micro, 34)
            if data.get("execution_fingerprint") != evidence["execution_fingerprint"]:
                raise ValueError("Incompatible execution fingerprint")
            runs[key] = dict(run=data, wall_s=wall)
            summary[key] = summarize(data)
            print(key, summary[key], flush=True)
            write_json(path, evidence)
            archive_logs(ROOT / folder)
        winner = choose(summary)
        evidence["warm_winner"] = winner
        if winner:
            arm = ARMS.index(winner)
            evidence["active"] = folder = name + "_grid"
            write_json(path, evidence)
            grid, wall = launch(folder, arm, micro, 64)
            evidence["grid_run"] = grid
            evidence["grid_seconds"] = wall
            write_json(path, evidence)
            resumed, seconds = launch(folder, arm, micro, 1, resume=True)
            evidence["restart_run"] = resumed
            proof = verify_restart(grid, resumed, wall, seconds)
            evidence["publication"] = proof
            if proof["passed"]:
                evidence["production_shape"] = winner
        evidence["status"] = "passed" if evidence["production_shape"] else "failed_floor"
        evidence["active"] = None
    except BaseException as exc:
        evidence.update(status="incomplete", error=str(exc))
        if isinstance(exc, subprocess.CalledProcessError):
            logfile = ROOT / (folder + ("-restart" if "--resume" in exc.cmd else "") + ".log")
            log = logfile.read_text(encoding="utf8", errors="replace").rstrip()
            evidence["reason"] = log.splitlines()[-1] if log else str(exc)
        raise
    finally:
        write_json(path, evidence)
