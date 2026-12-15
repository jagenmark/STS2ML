"""HUM-02: isolated proof of compatible human loadouts at the first encounter.

The archive lacks map coordinates. A matching route is a simulator scenario,
never a claim that the person chose that exact node or drew this hand.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import human_decks as h

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/silent_online/public_ppo"))
from schema14_env import Lane
from schema14_human import _opening, read_snapshots


def scenarios(env, r, row):
    points = r["map_point_history"][0]
    if len(points) < 2 or points[1]["map_point_type"] != "monster":
        return
    stats = points[0]["player_stats"][0]
    options = stats.get("ancient_choice", [])
    chosen = [o["TextKey"] for o in options if o.get("was_chosen")]
    room, = points[1]["rooms"]
    expected = room.get("monster_ids")
    if len(chosen) != 1 or not expected or not r.get("seed"):
        return
    first = env.reset(r["seed"])
    if first.state["decision"] != "event_choice":
        return
    keys = [o["text_key"].split(".")[-1] for o in first.state["options"]]
    if keys != [o["TextKey"] for o in options]:
        return
    actions = [a for a in first.actions if a.kind == "choose_option"
               and keys[a.args["option_index"]] == chosen[0]]
    if len(actions) != 1:
        return
    anchor = env.step(actions[0])
    if anchor.state["decision"] != "map_select":
        return
    if anchor.state["player"]["gold"] != stats["current_gold"]:
        return
    checkpoint = env.snapshot()
    for i, a in enumerate(anchor.actions):
        if a.kind != "select_map_node":
            continue
        fresh = env.restore(checkpoint)
        frame = env.step(fresh.actions[i])
        board = frame.state.get("combat_state") or frame.state
        if [m["id"] for m in board.get("enemies", [])] != expected:
            continue
        proof = env.snapshot()
        try:
            _opening(env, row, proof)
        except ValueError as exc:
            if str(exc) != "Human map state mismatch":
                raise
            return
        yield proof
        return


def main():
    import psutil
    p = psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p.cpu_affinity([p.cpu_affinity()[-1]])
    base = h.ROOT
    raw = base / "v0.114.0.full.gz"
    report = json.loads((base / "v0.114.0.joint.report.json").read_bytes())
    with raw.open("rb") as f:
        h.require(hashlib.file_digest(f, "sha256").hexdigest() == report["sha256"] == h.SHA[h.CURRENT], "source")
    denied = set(report["quarantine"])
    run = Path("artifacts/public-ppo-schema14-v114-main")
    tag = json.loads((run / "watch-state.json").read_bytes())["tag"]
    def guard():
        watch = json.loads((run / "watch-state.json").read_bytes())
        h.require(watch["tag"] == tag and watch["status"] == "healthy" and not (run / "STOP").exists(), "run conflict")
        h.require(psutil.virtual_memory().available > 5 * 2**30 and shutil.disk_usage(base).free > 19 * 2**30, "resources")
    guard()
    counts = Counter()
    seen = set()
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as work, tempfile.NamedTemporaryFile(
            mode="w", dir=base, delete=False, suffix=".partial") as output:
        env = Lane.fast18b(work, combat_v2=True, desktop=True)
        try:
            for line in h.lines(raw, False):
                if counts["examined"] >= 100 or time.monotonic() - started > 45:
                    break
                if b"CHARACTER.SILENT" not in line:
                    continue
                r = json.loads(line)
                try:
                    rid = h.cohort(r, h.CURRENT)[0]
                    if rid in denied or rid in seen:
                        continue
                    seen.add(rid)
                    row = next(h.snapshots(r))
                    if row["floor"] != 1:
                        continue
                    row.update(patch=h.CURRENT, run_id=rid)
                    read_snapshots([json.dumps(row)])
                except (KeyError, ValueError, StopIteration, IndexError, TypeError):
                    continue
                guard()
                counts["examined"] += 1
                for proof in scenarios(env, r, row):
                    counts["matched"] += 1
                    output.write(json.dumps(dict(row=row, proof=proof, provenance="matched-opening-v1")) + "\n")
        finally:
            env.close()
    h.require(counts["matched"], "No verified opening")
    Path(output.name).replace(base / "v0.114.0.matched.jsonl")
    print(counts)


if __name__ == "__main__":
    main()
