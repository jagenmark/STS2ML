"""Replay frozen CSV43DEV v85 receipts and benchmark bounded worker pools on Helmer."""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import ctypes as ct
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from random import Random
from statistics import quantiles
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
FROZEN = ARTIFACTS / "v85-csv43dev-20261127"
HOST = ARTIFACTS / "a10-conversion-20261121/runtime/src/Sts2Headless/bin/Curriculum/net9.0/Sts2Headless.dll"
ARM = "v85_pass_guard"
V85_COMMIT = "e2347aaa2191e60d94be438d3a0f7d5c4b78c2a3"
SOURCE_ENV = "STS2ML_VERIFICATION_SOURCE"
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, os.environ.get(SOURCE_ENV, str(ROOT / "src")))

from sts2rl.combat_search_v2.integration import CombatSearchV2  # noqa: E402
from sts2rl.native import canonical_json  # noqa: E402
from sts2rl.run_bundle import load_bundle  # noqa: E402
from sts2rl.run_evaluation import play_episode  # noqa: E402
from sts2rl.run_policy import RunWeights  # noqa: E402


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_reference():
    manifest = json.loads((FROZEN / "manifest.json").read_bytes())
    if file_hash(HOST) != manifest["native_host_sha256"]:
        raise ValueError("Frozen native host hash differs")
    if file_hash(ARTIFACTS / "upstreams/sts2-cli/lib/sts2.dll") != manifest["game_sha256"]:
        raise ValueError("Frozen game assembly hash differs")
    for file, sha in manifest["native_host_files_sha256"].items():
        if file_hash(HOST.parent / file) != sha:
            raise ValueError(f"Frozen native dependency hash differs for {file}")
    for file, sha in manifest["bundles_sha256"][ARM].items():
        if file_hash(FROZEN / "bundles" / ARM / file) != sha:
            raise ValueError(f"Frozen policy file hash differs for {file}")
    rows = [json.loads(line) for line in (FROZEN / "paired_runs.jsonl").read_bytes().splitlines()]
    rows = {(r["index"], r["seed"], r["act_list"]): r[ARM] for r in rows}
    if len(rows) != 512 or len(manifest["cohort"]) != 512:
        raise ValueError("Frozen archive must contain 512 distinct lobby receipts")
    return [(tuple(key), rows[tuple(key)]) for key in manifest["cohort"]]


def episode(key, output):
    index, seed, mode = key
    role, options = load_bundle(FROZEN / "bundles" / ARM / "policy.json")
    commands = hashlib.sha256()
    steps, triggers, rest = 0, [], 0
    pending = None
    choose = CombatSearchV2.choose

    def inspect(controller, public, champion, *args, **kwargs):
        nonlocal pending
        action = choose(controller, public, champion, *args, **kwargs)
        if reason := controller.last_uncertified_pass:
            assert action is champion and action.kind == "play_card"
            pending = reason, action
        return action

    def log(state, action):
        nonlocal pending, steps, rest
        command = action.command()
        if state["decision"] == "rest_site" and action.kind == "choose_option":
            option = next(o for o in state["options"] if o["index"] == action.args["option_index"])
            rest += int(option.get("option_id") != "SMITH")
        if pending is not None:
            reason, proposal = pending
            assert action == proposal
            context = state["context"]
            card = next(c for c in state["hand"] if c["index"] == action.args["card_index"])
            triggers.append({"step": steps, "reason": reason, "card": card["id"],
                             "act": context["act"], "room": context["room_type"],
                             "floor": context["floor"], "round": state["round"],
                             "prefix_sha256": commands.hexdigest(), "command": command})
            pending = None
        steps += 1
        commands.update(canonical_json(command) + b"\n")
        return action

    with TemporaryDirectory(dir=output, prefix="episode-") as folder, patch.object(CombatSearchV2, "choose", inspect):
        row = play_episode((ROOT, HOST, Path(folder) / "run", seed, index, role,
                            asdict(RunWeights.load(options["weights"])), None,
                            {**options, "seeded_acts": mode == "seeded", "compact_combat_summary": True,
                             "audit_compact": True}), decision_hook=log)
    if (row["status"] != "complete" or row.get("error") or row.get("abandoned")
            or row["steps"] != steps or row["ascension"] != 10 or row["start_act"] != 1):
        return {"seed": seed, "status": row["status"], "error": row.get("error"), "seconds": row["seconds"]}, rest
    keys = ("seed", "act_list", "act_names", "status", "act", "floor", "steps", "a1_clear", "a2_clear",
            "boss_fights", "win", "death", "native", "seconds")
    receipt = {**{field: row[field] for field in keys}, "global_floor": 17 * (row["act"] - 1) + row["floor"],
               "commands_sha256": commands.hexdigest(), "mismatches": len(row["mismatches"]), "triggers": triggers,
               "boss_results": [fight for fight in row["late_fights"] if fight[2] == "Boss"]}
    return receipt, rest


def commit_headroom():
    if os.name != "nt":
        return 0

    class PerformanceInfo(ct.Structure):
        _fields_ = [("size", ct.c_ulong), *((name, ct.c_size_t) for name in (
            "commit", "limit", "peak", "physical", "available", "cache", "kernel", "paged",
            "nonpaged", "page_size")), ("handles", ct.c_ulong), ("processes", ct.c_ulong),
            ("threads", ct.c_ulong)]

    stats = PerformanceInfo()
    if not ct.windll.psapi.GetPerformanceInfo(ct.byref(stats), ct.sizeof(stats)):
        raise ct.WinError()
    return (stats.limit - stats.commit) * stats.page_size


def panel(rows, workers, output, label):
    started = monotonic()
    durations, failures = [], []
    minimum_headroom = commit_headroom()
    rest_count = 0
    with (output / f"{label}.jsonl").open("x", encoding="utf-8") as stream, ProcessPoolExecutor(workers) as pool:
        pending = {pool.submit(episode, key, output): (key, expected) for key, expected in rows}
        while pending:
            done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            minimum_headroom = min(minimum_headroom, commit_headroom())
            for future in done:
                key, expected = pending.pop(future)
                receipt, rest = future.result()
                rest_count += rest
                durations.append(receipt["seconds"])
                normalized = json.loads(canonical_json(receipt))
                mismatch = [f for f in (normalized.keys() | expected.keys()) - {"seconds"}
                            if normalized.get(f) != expected.get(f)]
                if mismatch:
                    failures.append({"key": key, "fields": sorted(mismatch), "error": receipt.get("error")})
                stream.write(json.dumps({"key": key, "receipt": receipt, "mismatch": sorted(mismatch),
                                         "non_smith_rest": rest}) + "\n")
                stream.flush()
                if len(durations) % 16 == 0 or mismatch:
                    print(f"{label}: {len(durations)}/{len(rows)}, {len(failures)} differences", flush=True)
    elapsed = monotonic() - started
    metrics = {"workers": workers, "lobbies": len(rows), "wall_seconds": elapsed,
               "lobbies_per_minute": 60 * (len(rows) - len(failures)) / elapsed,
               "worker_seconds": sum(durations), "archived_worker_seconds": sum(r["seconds"] for _, r in rows),
               "p95_seconds": quantiles(durations, n=100, method="inclusive")[94] if len(durations) > 1 else durations[0],
               "timeouts": sum(str(f["error"]).startswith("TimeoutError:") for f in failures),
               "minimum_commit_headroom_bytes": minimum_headroom, "non_smith_rest": rest_count, "failures": failures}
    (output / f"{label}.json").write_bytes(canonical_json(metrics) + b"\n")
    print(label, json.dumps(metrics), flush=True)
    if failures:
        raise SystemExit(f"Frozen receipt differences in {label}")


def sweep_sample(rows):
    sample = []
    for mode in ("default", "seeded"):
        ordered = sorted((r for r in rows if r[0][2] == mode), key=lambda r: r[1]["seconds"])
        sample.extend(ordered[::4])
    Random(85).shuffle(sample)
    return sample


def baseline(rows, workers, output):
    with TemporaryDirectory() as folder:
        source = Path(folder)
        archive = source / "baseline.zip"
        subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), V85_COMMIT, "src"], cwd=ROOT, check=True)
        with ZipFile(archive) as zipped:
            zipped.extractall(source)
        with patch.dict(os.environ, {SOURCE_ENV: str(source / "src")}):
            panel(sweep_sample(rows), workers, output, f"baseline-{workers}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "full", "sweep", "baseline", "all"))
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_reference()
    if args.mode == "baseline":
        baseline(rows, args.workers, args.output)
        return
    from sts2rl.combat_search_v2 import _kernels
    if not all(module.__name__.endswith("_cy") for module in (_kernels._state, _kernels._features)):
        parser.error("Build both compiled kernels first")
    if args.mode == "preflight":
        panel(rows[:4], min(args.workers, 4), args.output, "preflight")
    if args.mode in ("full", "all"):
        panel(rows, args.workers, args.output, "full")
    if args.mode in ("sweep", "all"):
        sample = sweep_sample(rows)
        for label, counts, selected in (("forward", (8, 14, 16, 20), sample),
                                        ("reverse", (20, 16, 14, 8), sample[::-1])):
            for workers in counts:
                panel(selected, workers, args.output, f"{label}-{workers}")


if __name__ == "__main__":
    main()
