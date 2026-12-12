"""Verify CPU learner initialization on short-lived, private copies only.

Use a separately audited source and matching game restoration receipts. Try
the published overlap state where complete. Try an explicit alignment reset
as a separate experiment, with no pending older actor policy. Never run the
training driver, create a rollout, dispatch a decision or apply a gradient.
"""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

from boss_switch import paused_at
from decision_panel import ready
from policy_pilot import MAIN, digest, read
from resume_lanes import prepare


def check_receipt(source, receipt, origin=None):
    if (source["version"] != receipt["version"] or source["marker"] != receipt["marker"]
            or source["same_runtime"] == receipt["migration"] or not source["same_replay_settings"]
            or not source["present"]["current"]):
        raise ValueError("Mismatched or unsupported restoration receipt")
    cpu = source["cpu_restore"]
    if (receipt["lanes"] != 24 or receipt["live"] != cpu["open"] or receipt["save"] != cpu["save_backed"]
            or receipt["replay"] != cpu["replay"] or receipt["choices"] < receipt["live"]):
        raise ValueError("Incomplete restoration")
    if receipt["migration"]:
        keys = ("version", "marker", "fingerprint", "original_entries", "lanes", "live", "save", "replay",
                "choices", "pending")
        if (not origin or origin["migration"] or any(origin[k] != receipt[k] for k in keys)
                or origin["retained_entries"] != receipt["original_entries"] or receipt["retained_entries"]):
            raise ValueError("Migration needs matching original menus and seed counts")
    elif receipt["retained_entries"] != receipt["original_entries"]:
        raise ValueError("Unexplained seed pool reset")


def aligned_marker(data, source, receipt, protocol):
    """Build a different, current-policy start in memory. Keep the old pins in its provenance."""
    from copy import deepcopy

    trial = deepcopy(data)
    if (trial["version"] != source["version"] or trial.pop("weights") != source["weights"]
            or trial.get("optimizer_sha256", source["optimizer"]) != source["optimizer"]):
        raise ValueError("Invalid source identity")
    trial["probe_source"] = dict(boundary=source["marker"], weights=source["weights"],
                                 reason="temporary aligned first rollout", runtime_change=receipt["migration"])
    trial["optimizer_sha256"] = source["optimizer"]
    trial["protocol_snapshot"] = protocol
    if prepare(trial, receipt["migration"]) != receipt["cleared_fresh"]:
        raise ValueError("Fresh replay state differs from rehearsal")
    target = [protocol["host"], protocol["runtime_sha256"]]
    if receipt["migration"]:
        trial["seed_replay_state"] = dict(version=1, runtime=target, entries=[])
    pool = trial["seed_replay_state"]
    if pool["runtime"] != target or len(pool["entries"]) != receipt["retained_entries"]:
        raise ValueError("Unexpected trial seed pool")
    return trial


def copy_checked(source, folder, expected):
    target = folder/source.name
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    if digest(target) != expected:
        raise ValueError(f"Changed input {source.name}")
    return target


def check_files(folder, hashes):
    if {p.name for p in folder.iterdir()} != set(hashes) or any(
            digest(folder/name) != h for name, h in hashes.items()):
        raise ValueError("Unexpected write during initialization")


def load_and_finish(folder, source, lagged, aligned):
    """Capture the real Rollout descriptor, passing the constructor arguments through unchanged."""
    import ppo_timed
    from pipeline_state import Rollout
    from ppo_long import check_boundary

    v = source["version"]
    data = check_boundary(folder, v)
    if ("weights" in data) == aligned or not lagged and not aligned:
        raise ValueError("A published lagged start requires its previous policy")
    groups = ppo_timed.regroup_actors(data["actors"], 3)
    if len(groups) != 8 or ppo_timed.regroup_actors(groups, 2) != data["actors"]:
        raise ValueError("Lane order changed in three-lane groups")
    out = StringIO()
    with (patch.object(ppo_timed, "Rollout", wraps=Rollout) as recorder,
          patch.object(sys, "stdin", StringIO('{"mode":"done"}\n')), redirect_stdout(out)):
        ppo_timed.learner(folder, v, device="cpu", lagged=lagged, bf16=False, act1_elite_bonus=0.)
    status = json.loads(out.getvalue())
    pins, cpu = source["weights"], source["cpu_restore"]
    expected = pins["current" if aligned else "previous"]
    if (recorder.call_count != 1 or recorder.call_args.args != (v, expected["version"], expected["sha256"])
            or recorder.call_args.kwargs or status["sha"] != pins["current"]["sha256"]
            or status["behavior_view"] is not None or status["ema_steps"] != cpu["ema_steps"]
            or status["adam_states"] != cpu["adam"]["parameters"] or status["learning_rate"] != cpu["learning_rate"]):
        raise ValueError("Unexpected restored learner or first actor policy")
    return dict(first_actor=expected["version"], learner=v, **status)


def try_load(parent, source, receipt, protocol, protocol_sha, aligned):
    from prior_withdrawal import read as prior, scales
    import numpy as np

    v = source["version"]
    if not aligned and (receipt["migration"] or not source["present"]["previous"]
                        or source["same_protocol"] is False):
        raise ValueError("Incomplete overlap or migration required")
    with tempfile.TemporaryDirectory(prefix="loader-probe-", dir=parent) as tmp:
        folder = Path(tmp)
        copy_checked(MAIN/"protocol.json", folder, protocol_sha)
        copy_checked(MAIN/f"opt-{v}.pt", folder, source["optimizer"])
        for role in (["current"] if aligned else ["current", "previous"]):
            pin = source["weights"][role]
            model = copy_checked(MAIN/f"v{pin['version']:03d}.npz", folder, pin["sha256"])
            with np.load(model, allow_pickle=False) as archive:
                if prior(archive) != scales(protocol.get("prior_withdrawal", {}), pin["version"]):
                    raise ValueError("Unexpected prior schedule")
        marker = MAIN/f"boundary-{v}.json"
        if aligned:
            raw = marker.read_bytes()
            from hashlib import sha256
            if sha256(raw).hexdigest() != source["marker"]:
                raise ValueError("Source marker changed")
            trial = aligned_marker(json.loads(raw), source, receipt, protocol)
            with (folder/marker.name).open("x", encoding="utf-8") as f:
                json.dump(trial, f, allow_nan=False)
            del trial, raw
        else:
            copy_checked(marker, folder, source["marker"])
        hashes = {p.name: digest(p) for p in folder.iterdir()}
        modes = {}
        for mode in (["sync", "lagged"] if aligned else ["lagged"]):
            modes[mode] = load_and_finish(folder, source, mode == "lagged", aligned)
            check_files(folder, hashes)
        if aligned and modes["sync"] != modes["lagged"]:
            raise ValueError("Aligned arms disagree at initialization")
        return modes


def run(args):
    import torch

    if (torch.version.cuda is not None or torch.version.hip is not None
            or os.environ.get("PUBLIC_ACTOR_LANES") != "3" or os.environ.get("PUBLIC_PREFIGHT_HEAD") != "1"
            or os.environ.get("PUBLIC_MODEL_SCHEMA") != "13" or os.environ.get("PUBLIC_COMMIT_SMITH") != "1"
            or any(os.getenv(k) for k in ("PUBLIC_LR", "PUBLIC_TRAIN_SEED", "PUBLIC_POISON_MASK"))):
        raise RuntimeError("Use the designated CPU-only environment")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parent = args.out.parent.resolve()

    def guard():
        if not paused_at(21618) or not ready(parent, 5.5) or shutil.disk_usage(parent).free < 10.5 * 2**30:
            raise RuntimeError("Maintenance or resource guard")

    guard()
    protocol = read(MAIN/"protocol.json")
    audit = read(args.audit)
    audit_sha = digest(args.audit)
    if digest(MAIN/"protocol.json") != audit["protocol"] or protocol.get("act1_elite_bonus") != 0.:
        raise ValueError("Changed protocol")
    sources = {r["version"]: r for r in audit["records"]}
    current = [protocol["host"], protocol["runtime_sha256"]]
    receipts = {}
    for path in args.lanes:
        report = read(path)
        key = [report["runtime"]["host"], report["runtime"]["runtime_sha256"]]
        if (report["audit"] != audit_sha or report["protocol"] != audit["protocol"]
                or report["policy_options"] != {"commit_smith": True}):
            raise ValueError("Different audit or policy rules")
        for r in report["records"]:
            v = r["version"]
            index = v, key == current
            if index in receipts or (key != current and key != sources[v]["recorded_replay_runtime"]):
                raise ValueError("Duplicate or unknown origin")
            receipts[index] = r
    results = []
    for v in args.versions:
        guard()
        source, receipt = sources[v], receipts[v, True]
        check_receipt(source, receipt, receipts.get((v, False)))
        original = None
        if source["present"]["previous"] and source["same_runtime"] and source["same_protocol"] is not False:
            original = try_load(parent, source, receipt, protocol, audit["protocol"], False)
        guard()
        staged = try_load(parent, source, receipt, protocol, audit["protocol"], True)
        results.append(dict(version=v, marker=source["marker"], migration=receipt["migration"],
                            published=original, aligned=staged))
        print("initialized", v, flush=True)
    guard()
    return dict(audit=audit_sha, protocol=audit["protocol"], lanes=[digest(p) for p in args.lanes],
                device="cpu", updates=0, records=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("audit", type=Path)
    cli.add_argument("versions", nargs="+", type=int)
    cli.add_argument("--lanes", nargs="+", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if (args.out.suffix != ".json" or args.out.exists() or not args.out.parent.is_dir()
            or args.out.resolve().is_relative_to(MAIN.parent) or len(set(args.versions)) != len(args.versions)):
        cli.error("Use a new private report file and distinct versions")
    result = run(args)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
