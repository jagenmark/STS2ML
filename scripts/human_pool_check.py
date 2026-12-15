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
from schema14_curriculum import bank_practice, Report
from schema14_env import Lane, _COMBAT_RUNTIME
from schema14_human_pool import HumanPool, live_pool, replacement_report
from schema14_private import build_private_vocab
from schema14_save import SaveCache
from schema14_macro import vocabulary
from schema14_actions import encode_actions
from schema14_public import encode_public
from schema14_tensor import validate_vocab, _collate_validated

ROOT = Path("artifacts/human-decks")
MAIN = Path("artifacts/public-ppo-schema14-v114-main")


def sampled_picker(vocab, *, worker=False):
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
    if worker:
        return actor, c, DLL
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
    reset = "reset" in sys.argv
    late = "late" in sys.argv or reset
    control = "control" in sys.argv
    bounded = "bounded" in sys.argv or "roster" in sys.argv or control
    pool = live_pool(ROOT) if "roster" in sys.argv else HumanPool.load(ROOT, bounded=bounded)
    shells = json.loads((ROOT/"shells-v11712.json").read_bytes())
    if late:
        from human_roster import accepted
        late_rows = [r for r in accepted(enchanted=True) if r["act"] == 3 and
                     r["room"] == "elite" and abs(r["floor"] - 42) <= 2 and
                     any("enchantment" in c for c in r["deck"])]
        shells = [x for x in shells if x[0][:2] == [3,"Elite"]]
        assert len(shells) == 1 and len(late_rows) == 4
        if reset:
            from schema14_human_pool import roster
            options = [r for i in range(6) for r in map(json.loads, roster(ROOT,i,reset=True).splitlines())
                       if r["act"] == 3 and r["room"] == "elite" and abs(r["floor"] - 42) <= 2]
            late_rows = []
            for name in ("WUPPY","PUMPKIN_CANDLE","LIZARD_TAIL","PAELS_TOOTH","ARCHAIC_TOOTH","PEN_NIB"):
                late_rows.append(next(r for r in options if "RELIC."+name in r["relics"] and r not in late_rows))
    vocab = build_private_vocab(_COMBAT_RUNTIME, combat_v2=True)
    public_vocab, _ = vocabulary()
    pick = sampled_picker(public_vocab) if "sampled" in sys.argv else None
    guard()
    check_other_jobs()
    with tempfile.TemporaryDirectory() as work, closing(Lane.fast18b(
            work, combat_v2=True, save_bundle=Path("artifacts/perf06-map1").resolve(),
            audit=True, desktop=True)) as lane:
        c = SimpleNamespace(env=lane, lane=0, _trajectory=0, private_vocab=vocab)
        report = Report() if control else replacement_report(pool)
        practice = bank_practice()(c, [], report, openings=True, cache=SaveCache())
        validate_vocab(public_vocab)
        counts = Counter()
        seen = set()
        elapsed = 0.
        for i, (group, payload) in enumerate(shells * 6):
            guard()
            if late:
                if i >= len(late_rows):
                    break
                row = late_rows[i]
                pool = HumanPool([row], [], reset=reset, static_ids={c["enchantment"]["id"] for c in row["deck"]
                                                        if "enchantment" in c})
                report = replacement_report(pool)
                practice = bank_practice()(c, [], report, openings=True, cache=SaveCache())
            elif len(sys.argv) > 1 and i // len(shells) != int(sys.argv[1]):
                continue
            kind = group[0] if group[1] == "Boss" else 0
            if kind == 3:
                continue  # never a planned mix draw
            nonce = f"mix/{11712+i//len(shells)}/{i%6}/{i}" if bounded else f"mix/11712/0/{i}"
            t0 = time.perf_counter()
            report.reset_batch([(nonce, kind, payload, "mix", None, 0, 0, 0)])
            entry = practice.take()
            if not control and "human_source" not in entry:
                counts["fallback"] += 1
                continue
            pin = entry.get("human_source", nonce)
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
            if reset:
                print([(x["id"],x.get("counter"),x.get("amount"),x.get("status")) for x in player["relics"]
                       if x["id"][6:] in ("WUPPY","PUMPKIN_CANDLE","LIZARD_TAIL","PAELS_TOOTH","ARCHAIC_TOOTH","PEN_NIB")])
            if late:
                def card_key(card, mod):
                    return (card["id"], bool(card.get("current_upgrade_level", card.get("upgraded"))),
                            mod.get("id"), mod.get("amount"))
                want = Counter(card_key(x, x.get("enchantment") or {}) for x in expected["deck"])
                got = Counter(card_key(x, x.get("enchantment_state") or {}) for x in player["deck"])
                if want != got:
                    print("Mismatch", want-got, got-want, next((x for x in player["deck"] if x.get("enchantment")), None))
                    raise ValueError("Enchanted loadout mismatch")
                counts["enchanted_cards"] += sum(x[2] is not None for x in want.elements())
            checks = {
                "deck": Counter((x["id"], bool(x.get("current_upgrade_level"))) for x in expected["deck"])
                        == Counter((x["id"], x["upgraded"]) for x in player["deck"]),
                "capacity": len(player["potion_slots"]) == expected["max_potion_slot_count"],
                "potions": [x["id"] for x in expected["potions"]] == [x["id"] for x in player["potions"]],
                "relics": [x["id"] for x in expected["relics"]] == [x["id"] for x in player["relics"]],
                "hp": (hp, expected["max_hp"]) == (player["hp"], player["max_hp"]),
            }
            counts["extra_slots"] += int(expected["max_potion_slot_count"] > 2)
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
            elapsed += time.perf_counter() - t0
            snapshot = lane.snapshot()
            before = lane._host.request(dict(cmd="perf06_audit"))
            if before["type"] != "private_audit" or len(before["draw"]) != 64:
                raise ValueError("Missing audit")
            boundary = json.loads(json.dumps(practice.checkpoint()))
            if not practice.restore(boundary, snapshot) or before != lane._host.request(dict(cmd="perf06_audit")):
                raise ValueError("Restore mismatch")
            counts["replayed"] += 1
            if len(sys.argv) > 1:
                t0 = time.perf_counter()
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
                elapsed += time.perf_counter()-t0
            guard()
        if not counts["opened"]:
            raise ValueError("No matching starts")
        print(counts, "seconds excluding replay", round(elapsed, 3))


if __name__ == "__main__":
    main()
