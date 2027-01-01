"""Read-only Schema 15 inputs for the PERF-18 standalone precision screen."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/silent_online/public_ppo"))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from schema15.kickstart import LIVE
from schema15.manifest import execution_fingerprint, manifest_hash
from schema15.native_actor import DLL
from schema15.overlap_runner import bundle, compatible_sources, digest, free, state_fingerprint

TRAIN = LIVE / "train"
SHAPE = (4, 256, 768)
VERSION = 4096
PIN = "eabbf5d54d04a5241d0994205c8f578520137432311579437c0916c57d629893"


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def guard():
    headroom = free()
    if any(v < m for v, m in zip(headroom, (5, 8.5, 16), strict=True)):
        raise RuntimeError(f"Insufficient benchmark headroom {headroom}")
    return headroom


def check_window():
    guard()
    state = json.loads((LIVE / "supervisor_state.json").read_bytes())
    marker = LIVE / "STOP"
    if not marker.is_file() or state["status"] != "stopped_by_user":
        raise RuntimeError("Requires coordinated S15 stop")
    if time.time() - marker.stat().st_mtime > 30 * 60:
        raise TimeoutError("Reserve the remaining window for recovery")


def checkpoint(latest=False):
    import torch

    torch.set_num_threads(1)
    pointer = json.loads((TRAIN / "latest.json").read_bytes())
    version = pointer["version"] if latest else VERSION
    path = TRAIN / f"v{version}.pt"
    receipt = path.with_suffix(".json")
    receipt_hash = digest(receipt)
    if latest and receipt_hash != pointer["receipt"]:
        raise ValueError("Invalid live receipt")
    info = json.loads(receipt.read_bytes())
    if (not latest and info["sha256"] != PIN) or digest(path) != info["sha256"]:
        raise ValueError("Unexpected checkpoint")
    c = info["contract"]
    if not (
        c["clock"]["version"] == version
        and c["clock"]["lr"] == c["clock"]["normuon_lr"] == 0.00015
        and c["manifest"] == manifest_hash() and c["bundle"] == bundle.SIGNATURE
        and c["native"] == digest(DLL) and c["execution_fingerprint"] == execution_fingerprint()
        and compatible_sources(c, receipt_hash, True) and c["optimizer"] == "normuon"
        and c["scratch"] == dict(shuffle_chunk=8, effective_rows=4096, practice_lanes=6)
        and c["micro"] == 512 and tuple(c["shape"]) == SHAPE
    ):
        raise ValueError("Unexpected live contract")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["contract"] != c or set(c["hashes"]) != {"raw", "optimizer", "controller", "ema", "ema5m"}:
        raise ValueError("Unexpected payload")
    for key, sha in c["hashes"].items():
        if state_fingerprint(payload[key]) != sha:
            raise ValueError(f"Invalid component {key}")
    print("verified", version, receipt_hash, info["sha256"], c["clock"], flush=True)
    return payload["raw"]


def model():
    from schema15.packed_model import PackedSchema15Model

    m = PackedSchema15Model(SHAPE, bf16=True)
    m.load_state_dict(checkpoint(), strict=True)
    return m


def decisions():
    """Use frozen public trajectories and their recorded history, excluding forced menus."""
    from schema14_env import _codec
    from schema15 import coverage_gate, routes
    from schema15.accelerated import kernels
    from schema15.calc import Facts
    from schema15.fast_search import Native
    from schema15.overlap_collect import project_student, student_event
    from schema15.route_odds import RouteRows
    from schema15.trace import SEEDS

    rows = coverage_gate.panel()
    scored = []
    total = 0
    for seed in SEEDS:
        history = routes.RouteHistory()
        cache = RouteRows(_codec().json.encode)
        search = Native(solve=kernels().solve)
        previous = None
        for step, r in enumerate(r for r in rows if r["seed"] == seed):
            if r["teacher"]["steps"] != step or (step and r["key"] != previous):
                raise ValueError("Broken trajectory")
            state = r["teacher"]["state"]
            phase = state["decision"]
            if phase != "combat_play":
                history.observe(state)
            facts = Facts(search=search)
            if phase in ("map_select", "rest_site"):
                facts = Facts(search=search, memory=history.memory, boss=history.boss)
            view = student_event(r["state"]) if phase == "event_choice" else r["state"]
            d = project_student(view, r["actions"], selection_source=r["source"],
                                calculate=True, facts=facts, cache=cache)
            if tuple(d.bindings) != r["actions"]:
                raise ValueError("Action order changed")
            if len(d.menu) > 1:
                scored.append(d)
            history.advance(state, r["actions"][r["pick"]], r["after"])
            previous = r["after_key"]
            total += 1
    if total != 405:
        raise ValueError("Incomplete pinned replay")
    return scored


def fidelity(ref, test, macro):
    """Use legal logits only. Compute KL in float64 without probability truncation."""
    if ref.shape != test.shape or not np.array_equal(np.isfinite(ref), np.isfinite(test)):
        raise ValueError("Mismatched policy support")
    legal = np.isfinite(ref)
    if np.isnan(test).any() or np.isposinf(test).any() or (legal.sum(1) < 2).any():
        raise ValueError("Invalid scores")

    def logp(x):
        x = x.astype(np.float64)
        x -= x.max(1, keepdims=True)
        return np.where(legal, x - np.log(np.exp(x).sum(1, keepdims=True)), 0)

    a, b = logp(ref), logp(test)
    p, q = np.exp(a) * legal, np.exp(b) * legal
    kl = (p * (a - b)).sum(1)
    delta = (p * a - q * b).sum(1)
    changed = ref.argmax(1) != test.argmax(1)
    tv = np.abs(p - q).sum(1) / 2
    tail = (p * (np.abs(b - a) > 0.1)).sum(1)
    out = {}
    for key, mask in (("all", np.ones(len(ref), bool)), ("combat", ~macro), ("macro", macro)):
        if mask.any():
            out[key] = dict(n=int(mask.sum()), mean_kl=float(kl[mask].mean()),
                            p99_kl=float(np.quantile(kl[mask], .99)), max_kl=float(kl[mask].max()),
                            greedy_changes=int(changed[mask].sum()), mean_tv=float(tv[mask].mean()),
                            entropy_delta=float(delta[mask].mean()),
                            prob_abs_logp_error_gt_01=float(tail[mask].mean()))
    return out


if __name__ == "__main__":
    guard()
    if "--latest" in sys.argv:
        checkpoint(latest=True)
    else:
        from schema15.native_actor import Prepared
        from schema15.packed_batch import collate
        from schema15.export import export_actor

        m = model()
        blob = export_actor(m.actor, bf16=True)
        d = decisions()
        b = Prepared(d)
        batch = collate([d[i % len(d)] for i in range(512)]).public
        print("actor", hashlib.sha256(blob).hexdigest(), "menus", len(d),
              "macro", sum(x.macro for x in d), "width", b.width,
              "board", batch.board.total, "menu", batch.menu.total, "free", free())
