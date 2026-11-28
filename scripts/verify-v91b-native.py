"""Replay paired combat transitions against the pinned v0.111.0 headless host."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sts2rl.combat_search_v2.integration import _difference, _variant_key
from sts2rl.combat_search_v2.encounters_v91b import EGG, OVICOPTER
from sts2rl.combat_search_v2.state import Unsupported, project, root_move
from sts2rl.combat_search_v2.transitions import advance
from sts2rl.native import NativeSession, legal_actions

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "artifacts/a10-conversion-20261121/runtime/src/Sts2Headless/bin/Curriculum/net9.0/Sts2Headless.dll"
OUTPUT = ROOT / "artifacts/v91b-combat-panel-20261128"
FIXTURES = {
    "DECIMILLIPEDE_ELITE": ("elite", "segment", 6),
    "ENTOMANCER_ELITE": ("elite", "pass", 12),
    "INFESTED_PRISMS_ELITE": ("elite", "skill", 9),
    "SPINY_TOAD_NORMAL": ("monster", "shiv", 8),
    "SPINY_TOAD_SURVIVES": ("monster", "shiv", 8),
    "TEST_SUBJECT_BOSS": ("monster", "phases", 16),
    "SLUMBERING_BEETLE_NORMAL": ("monster", "wake", 7),
    "SLUMBERING_BEETLE_NATURAL": ("monster", "pass", 5),
    "OVICOPTER_NORMAL": ("monster", "pass", 12),
    "OVICOPTER_REPLACE_EGG": ("monster", "egg", 7),
    "BULLET_TIME": ("elite", "bullet_time", 3),
}


def choose(public, scenario):
    target = next((e for e in public["enemies"] if e["hp"] > 0), None)
    names = {"segment": ("BACKSTAB", "STRIKE_SILENT"), "phases": ("ACCURACY", "SHIV"), "egg": ("BACKSTAB",),
             "wake": ("BACKSTAB", "STRIKE_SILENT"), "skill": ("DEFEND_SILENT",),
             "shiv": ("SHIV",), "bullet_time": ("BULLET_TIME", "DEFEND_SILENT")}.get(scenario, ())
    for name in names:
        for action in legal_actions(public):
            if action.kind != "play_card":
                continue
            card = public["hand"][action.args["card_index"]]
            if card["id"] != "CARD." + name:
                continue
            if scenario == "segment" and (public["round"] != 1 or action.args.get("target_index") != 0):
                continue
            if scenario == "shiv" and public["round"] == 7:
                continue
            if scenario == "egg" and (public["round"] != 2 or action.args.get("target_index") != 0
                                       or sum(e["id"] == "MONSTER.TOUGH_EGG" for e in public["enemies"]) != 3):
                continue
            if scenario == "bullet_time" and name == "DEFEND_SILENT" and (
                public["round"] <= 2 and len(public["hand"]) <= 3
            ):
                continue
            if scenario == "phases" and target and target["max_hp"] == 212:
                hits = target["intents"][0].get("hits", 1)
                if hits < 5:
                    continue
            if scenario == "phases" and target and target["max_hp"] == 313:
                continue
            if target is None and card["type"] == "Attack":
                continue
            if scenario == "wake" and (target is None or target["id"] != "MONSTER.SLUMBERING_BEETLE"):
                if action.args.get("target_index") != 1:
                    continue
            return action
    return next(a for a in legal_actions(public) if a.kind == "end_turn")


def fixture(name, scenario, room, rounds, seed, folder, *, score=True):
    deck = ["DEFEND_SILENT"] * 6
    if scenario == "segment":
        deck = ["BACKSTAB"] * 5 + ["STRIKE_SILENT"] * 7
    if scenario == "wake":
        deck = ["BACKSTAB"] * 5 + ["STRIKE_SILENT"] * 7
    if scenario == "phases":
        deck = ["ACCURACY"] * 5 + ["SHIV"] * 38
    if scenario == "shiv":
        deck = ["SHIV"] * 32
    if scenario == "egg":
        deck = ["BACKSTAB"] * 5
    if scenario == "bullet_time":
        deck = ["BULLET_TIME"] + ["DEFEND_SILENT"] * 6
    with NativeSession(ROOT, folder, host_path=HOST) as game:
        game.reset(seed)
        hp = (144 if name == "SPINY_TOAD_SURVIVES" else 143) if scenario == "shiv" else 1000
        encounter = {"BULLET_TIME": "ENTOMANCER_ELITE", "SPINY_TOAD_SURVIVES": "SPINY_TOAD_NORMAL",
                     "SLUMBERING_BEETLE_NATURAL": "SLUMBERING_BEETLE_NORMAL",
                     "OVICOPTER_REPLACE_EGG": "OVICOPTER_NORMAL"}.get(name, name)
        game._request({"cmd": "set_player", "hp": hp, "max_hp": hp, "deck": deck, "relics": []})
        before, stamp = game._request_observation({"cmd": "enter_room", "type": room,
                                                   "encounter": encounter})
        game._install_observation(before, stamp)
        prior = dict.fromkeys(("before", "after"))
        while before["decision"] == "combat_play" and before["round"] <= rounds:
            action = choose(before, scenario)
            after = game.step(action)
            row = {"encounter": name, "seed": seed, "round": before["round"], "action": action.command(),
                   "root": before, "native": after}
            if score:
                for arm in ("before", "after"):
                    row[arm], prior[arm] = audit(before, action, after, enabled=arm == "after",
                                                 prior=prior[arm], costs=scenario == "bullet_time",
                                                 receipt=row if arm == "after" else None)
            yield row
            before = after


def audit(before, action, after, *, enabled, prior=None, costs=False, receipt=None):
    options = dict(late_prompts=True, resilient_v72=True, silent_cards_v67=True,
                   encounters_complete_v91=True, combat_bugs_v91b=enabled)
    try:
        root = project(before, **options)
        state = root.state
        if costs and prior and not prior.outcome and tuple(_variant_key(c.variant) for c in state.hand) == tuple(
            _variant_key(c.variant) for c in prior.hand
        ):
            state = replace(state, hand=tuple(replace(c, variant=replace(c.variant,
                            free_skill_cost=p.variant.free_skill_cost, bullet_time_free=p.variant.bullet_time_free))
                            for c, p in zip(state.hand, prior.hand, strict=True)))
        predicted = advance(state, root_move(root, action.kind, action.args))
        if predicted.outcome == "victory":
            reason = "outcome" if after.get("in_combat") or after.get("decision") == "game_over" and not after.get("victory") else ""
            if not reason and after.get("player", {}).get("hp") != predicted.hp:
                reason = "exit hp"
        elif predicted.outcome == "dead":
            reason = "" if after["decision"] == "game_over" and not after.get("victory") else "outcome"
        elif predicted.boundary and predicted.outcome != "completed":
            return ("unresolved", predicted.boundary.reason), predicted
        elif after.get("in_combat"):
            actual = project(after, **options).state
            reason = _difference(predicted, actual)
            if receipt is not None and predicted.outcome == "completed" and any(
                e.hp > 0 and e.name == OVICOPTER for e in actual.enemies
            ):
                receipt["next_intents"] = {
                    label: [{"enemy": e.name, "hp": e.hp, "min_hp": e.spawn_hp_min or e.hp,
                             "intents": [asdict(intent) for intent in e.intents]}
                            for e in board.enemies if e.hp > 0 and e.name in (OVICOPTER, EGG)]
                    for label, board in (("predicted", predicted), ("native", actual))
                }
            if costs and not reason:
                def cost_signature(board):
                    return Counter((v.name, v.cost) for v in (
                        *board.draw, *board.discard, *board.exhaust, *(c.variant for c in board.hand)
                    ))

                if cost_signature(predicted) != cost_signature(actual):
                    reason = "pile or turn cost expiry"
        else:
            reason = "outcome"
        return (("mismatch" if reason else "match"), reason), predicted
    except (Unsupported, ValueError, KeyError) as error:
        return ("unresolved", str(error)), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encounter", choices=FIXTURES, action="append")
    parser.add_argument("--seed", default="V91B_NATIVE")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    counts = {}
    suffix = "capture" if args.capture else "transitions"
    with TemporaryDirectory(dir=args.output, prefix="native-") as tmp:
        with (args.output / f"native-{suffix}.jsonl").open("w", encoding="utf-8") as stream:
            for name in args.encounter or FIXTURES:
                room, scenario, rounds = FIXTURES[name]
                counts[name] = {arm: Counter() for arm in ("before", "after")}
                for row in fixture(name, scenario, room, rounds, args.seed, Path(tmp) / name, score=not args.capture):
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                    if not args.capture:
                        for arm, counter in counts[name].items():
                            counter[row[arm][0]] += 1
                print(name, counts[name], flush=True)
    if not args.capture:
        (args.output / "native-summary.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
        if any(arms["after"]["mismatch"] for arms in counts.values()):
            raise SystemExit("Native fixture mismatches")


if __name__ == "__main__":
    main()
