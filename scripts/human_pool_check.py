"""Replay private generated-slot replacements against an isolated audited host."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import json
import math
import sys
import shutil
from collections import Counter
import tempfile
import time

import psutil

from perf06_helper import check_other_jobs
from schema14_curriculum import bank_practice
from schema14_env import Lane, _COMBAT_RUNTIME
from schema14_human_pool import HumanPool, replacement_report
from schema14_private import build_private_vocab
from schema14_save import SaveCache
from schema14_macro import vocabulary
from schema14_actions import encode_actions
from schema14_public import encode_public
from schema14_tensor import validate_vocab, _collate_validated

ROOT = Path("artifacts/human-decks")
MAIN = Path("artifacts/public-ppo-schema14-v114-main")


def sampled_picker(vocab):
    import hashlib
    import numpy as np
    import torch
    from schema14_eval import DLL, MACRO_MANIFEST, choose, load_ema
    from schema14_model import PublicTrunk
    from schema14_heads import PublicPolicy
    from schema14_native import NativeActor
    from schema14_packed import Encoder

    torch.set_num_threads(1)
    if torch.version.cuda or torch.version.hip:
        raise RuntimeError("CPU only")
    saved = load_ema(MAIN / "ema-archive/v11264.pt")
    c, t = saved["contract"], saved["training"]
    if (t["version"] != 11264 or t["manifest"] != MACRO_MANIFEST or vocab != c["vocab"]
            or hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest() != MACRO_MANIFEST
            or hashlib.sha256(DLL.read_bytes()).hexdigest() != c["dll"]):
        raise ValueError("Wrong EMA or runtime")
    with torch.device("meta"):
        trunk = PublicTrunk(len(vocab), **c["shape"])
        policy = PublicPolicy(trunk.width)
    weights = {k.removeprefix("actor."): v for k, v in t["ema"].items() if k.startswith("actor.")}
    actor = NativeActor(DLL, trunk, policy, behavior=weights)
    encoder = Encoder(vocab)
    rng = np.random.default_rng(11712)

    def pick(public, menu):
        _, logits = actor.encode_and_score(encoder, public, menu)
        return choose(logits, "sampled", rng)
    return pick


def main():
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity([proc.cpu_affinity()[-1]])
    started = time.monotonic()
    tag = json.loads((MAIN/"watch-state.json").read_bytes())["tag"]

    def guard():
        w = json.loads((MAIN/"watch-state.json").read_bytes())
        if (w["status"] != "healthy" or tag != w["tag"] or (MAIN/"STOP").exists()
                or psutil.virtual_memory().available < 5.5*2**30
                or shutil.disk_usage(ROOT).free < 19*2**30 or time.monotonic()-started > 40):
            raise RuntimeError("Yield to main")

    guard()
    check_other_jobs()
    pool = HumanPool.load(ROOT)
    shells = json.loads((ROOT/"shells-v11712.json").read_bytes())
    vocab = build_private_vocab(_COMBAT_RUNTIME, combat_v2=True)
    public_vocab, _ = vocabulary()
    pick = sampled_picker(public_vocab) if sys.argv[2:] == ["sampled"] else None
    guard()
    check_other_jobs()
    with tempfile.TemporaryDirectory() as work, closing(Lane.fast18b(
            work, combat_v2=True, save_bundle=Path("artifacts/perf06-map1").resolve(),
            audit=True, desktop=True)) as lane:
        c = SimpleNamespace(env=lane, lane=0, _trajectory=0, private_vocab=vocab)
        report = replacement_report(pool)
        practice = bank_practice()(c, [], report, openings=True, cache=SaveCache())
        validate_vocab(public_vocab)
        counts = Counter()
        seen = set()
        for i, (group, payload) in enumerate(shells * 6):
            guard()
            if len(sys.argv) > 1 and i // len(shells) != int(sys.argv[1]):
                continue
            kind = group[0] if group[1] == "Boss" else 0
            if kind == 3:
                continue  # never a planned mix draw
            report.reset_batch([(f"mix/11712/0/{i}", kind, payload, "mix", None, 0, 0, 0)])
            entry = practice.take()
            if "human_source" not in entry:
                counts["fallback"] += 1
                continue
            pin = entry["human_source"]
            expected, = json.loads(entry["synthetic_save"]["load"]["json"])["players"]
            if pin in seen:
                continue
            seen.add(pin)
            if not practice.start(entry):
                raise ValueError("Invalid opening")
            player = c._frame.state["player"]
            relics = [x["id"] for x in expected["relics"]]
            heal = 2*relics.count("RELIC.BLOOD_VIAL") + relics.count("RELIC.FAKE_BLOOD_VIAL")
            if group[1] == "Boss":
                heal += 25*relics.count("RELIC.PANTOGRAPH")
            hp = min(expected["max_hp"], expected["current_hp"] + heal)
            counts["healed"] += int(hp > expected["current_hp"])
            checks = {
                "deck": Counter((x["id"], bool(x.get("current_upgrade_level"))) for x in expected["deck"])
                        == Counter((x["id"], x["upgraded"]) for x in player["deck"]),
                "potions": [x["id"] for x in expected["potions"]] == [x["id"] for x in player["potions"]],
                "relics": [x["id"] for x in expected["relics"]] == [x["id"] for x in player["relics"]],
                "hp": (hp, expected["max_hp"]) == (player["hp"], player["max_hp"]),
            }
            counts["opened"] += 1
            if not all(checks.values()):
                raise ValueError((group, [k for k,v in checks.items() if not v], hp,player["hp"]))
            for _ in range(3):
                frame = c._frame
                public = encode_public(frame.state)
                menu = encode_actions(frame.state, frame.actions, public)
                _collate_validated([(public, menu)], public_vocab)
                counts["encoded"] += 1
                c._frame = practice.transition(frame, lane.step(frame.actions[pick(public, menu) if pick else 0]))
                if not practice.active:
                    break
            if not practice.active:
                counts["finished"] += 1
                continue
            snapshot = lane.snapshot()
            before = lane._host.request(dict(cmd="perf06_audit"))
            if before["type"] != "private_audit" or len(before["draw"]) != 64:
                raise ValueError("Missing audit")
            boundary = json.loads(json.dumps(practice.checkpoint()))
            if not practice.restore(boundary, snapshot) or before != lane._host.request(dict(cmd="perf06_audit")):
                raise ValueError("Restore mismatch")
            counts["replayed"] += 1
            if len(sys.argv) > 1:
                for step in range(512):
                    if step % 8 == 0:
                        guard()
                    frame = c._frame
                    public = encode_public(frame.state)
                    menu = encode_actions(frame.state, frame.actions, public)
                    _collate_validated([(public, menu)], public_vocab)
                    counts["encoded"] += 1
                    c._frame = practice.transition(frame, lane.step(frame.actions[pick(public, menu) if pick else 0]))
                    if not practice.active:
                        if not c._frame.done or c._frame.step_limit or not math.isfinite(c._frame.reward):
                            raise ValueError("Invalid terminal")
                        counts["finished"] += 1
                        counts["wins"] += int(c._frame.won)
                        break
                else:
                    raise ValueError("Unfinished combat")
            guard()
        if not counts["opened"]:
            raise ValueError("No matching starts")
        print(counts)


if __name__ == "__main__":
    main()
