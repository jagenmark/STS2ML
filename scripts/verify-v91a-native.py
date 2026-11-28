"""Compare both search rules with one-step live responses from the pinned native host."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from sts2rl.combat_search_v2 import encounters_v91
from sts2rl.combat_search_v2.integration import _difference, _normalized_legal
from sts2rl.combat_search_v2.state import Unsupported, project, root_move
from sts2rl.combat_search_v2.transitions import advance
from sts2rl.native import NativeSession, legal_actions

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
HOST = ARTIFACTS / "a10-conversion-20261121/runtime/src/Sts2Headless/bin/Curriculum/net9.0/Sts2Headless.dll"
OUTPUT = ARTIFACTS / "v91a-unmodeled-monsters-20261128"
ENCOUNTERS = (
    "BYGONE_EFFIGY_ELITE", "TERROR_EEL_ELITE", "SKULKING_COLONY_ELITE", "SOUL_NEXUS_ELITE",
    "PHANTASMAL_GARDENERS_ELITE", "FOSSIL_STALKER_NORMAL", "GREMLIN_MERC_NORMAL", "LIVING_FOG_NORMAL",
    "BATTLEWORN_DUMMY_EVENT_V1_ENCOUNTER", "BATTLEWORN_DUMMY_EVENT_V2_ENCOUNTER",
    "BATTLEWORN_DUMMY_EVENT_V3_ENCOUNTER", "MYSTERIOUS_KNIGHT_EVENT_ENCOUNTER",
    "FAKE_MERCHANT_EVENT_ENCOUNTER",
)
STATUSES = ("match", "mismatch", "unresolved")


def audit(before, action, after, *, enabled, prior=None):
    """Return the ordinary board/zone verdict and the projected encounter counters."""
    previous = None
    try:
        start = project(before, resilient_v72=True, silent_cards_v67=True, encounters_complete_v91=enabled)
        state = encounters_v91.carry_counters(start.state, prior) if enabled else start.state
        move = root_move(start, action.kind, action.args)
        predicted = advance(state, move)
        if enabled and after.get("in_combat"):
            previous = encounters_v91.observe_counters(state, predicted, move, after)
        if predicted.outcome in ("victory", "escaped"):
            reason = "outcome" if after.get("in_combat") else ""
        elif predicted.outcome == "dead":
            reason = "" if after["decision"] == "game_over" and not after.get("victory") else "outcome"
        elif predicted.boundary and predicted.outcome != "completed":
            return "unresolved", predicted.boundary.reason, previous
        elif not after.get("in_combat"):
            reason = "outcome"
        else:
            actual = project(after, resilient_v72=True, silent_cards_v67=True, encounters_complete_v91=enabled).state
            reason = _difference(predicted, actual)
            if not reason and not predicted.outcome and _normalized_legal(predicted) != _normalized_legal(actual):
                reason = "legality"
        return ("mismatch" if reason else "match"), reason, previous
    except (Unsupported, ValueError, KeyError) as error:
        return "unresolved", str(error), previous


def targets(public):
    return {e["id"].split(".")[-1] for e in public.get("combat_state", public).get("enemies") or () if e["hp"] > 0}


def choose(public, scenario):
    actions = legal_actions(public)
    if scenario == "thorns":
        for action in actions:
            if action.kind == "use_potion":
                return action
        scenario = "attack" if public["enemies"][0]["hp"] > 100 else "pass"
    if scenario == "chaos":
        for action in actions:
            if action.kind == "use_potion":
                return action
        scenario = "attack"
    if scenario == "poison":
        for action in actions:
            if action.kind == "play_card" and public["hand"][action.args["card_index"]]["id"] == "CARD.DEADLY_POISON":
                return action
    if scenario == "attack":
        for action in actions:
            if action.kind == "play_card" and public["hand"][action.args["card_index"]]["type"] == "Attack":
                return action
    if scenario == "block" or (scenario == "attack" and "LIVING_FOG" in targets(public)):
        for action in actions:
            if action.kind == "play_card" and public["hand"][action.args["card_index"]]["id"] == "CARD.DEFEND_SILENT":
                return action
    return next(a for a in actions if a.kind == "end_turn")


def fixture(encounter, seed, scenario, host, folder):
    with NativeSession(ROOT, folder, host_path=host) as game:
        game.reset(seed)
        deck = ["STRIKE_SILENT"] * 7 + ["DEFEND_SILENT"] * 4
        if scenario in ("attack", "chaos"):
            deck += ["DAGGER_SPRAY", "NEUTRALIZE"]
        elif scenario == "poison":
            deck = ["DEADLY_POISON"] * 5 + ["DEFEND_SILENT"] * 5
        potions = {"thorns": ["LIQUID_BRONZE"], "chaos": ["DISTILLED_CHAOS"]}.get(scenario, [])
        game._request({"cmd": "set_player", "hp": 1000, "max_hp": 1000, "gold": 99, "deck": deck,
                       "potions": potions})
        before, fingerprint = game._request_observation({"cmd": "enter_room", "type": "monster",
                                                         "encounter": encounter})
        game._install_observation(before, fingerprint)
        prior = None
        while before["decision"] == "combat_play" and before["round"] <= 10:
            action = choose(before, scenario)
            after = game.step(action)
            a, ar, _ = audit(before, action, after, enabled=False)
            b, br, prior = audit(before, action, after, enabled=True, prior=prior)
            yield {
                "monsters": sorted(targets(before) | targets(after)), "round": before["round"],
                "action": action.command(), "before": [a, ar], "after": [b, br],
                **({"root": before, "native": after} if b == "mismatch" else {}),
            }
            before = after


def run_fixture(task):
    encounter, seed, scenario, host, folder = task
    return [{**row, "encounter": encounter, "seed": seed, "scenario": scenario}
            for row in fixture(encounter, seed, scenario, host, folder)]


def main():
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", type=Path, default=HOST)
    p.add_argument("--encounter", choices=ENCOUNTERS, action="append")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS / "upstreams/sts2-cli/lib/sts2.dll").open("rb") as game:
        if hashlib.file_digest(game, "sha256").hexdigest() != (
                "14b57dbaee1b58cb919625a662831054fd714b3b75b13b7449eac0e95b98a3e4"):
            raise ValueError("Unexpected game assembly")
    rows = []
    counts = {name: defaultdict(Counter) for name in encounters_v91.PROFILES}
    with TemporaryDirectory(dir=args.output, prefix="native-") as folder:
        with ProcessPoolExecutor(args.workers) as pool:
            for encounter in args.encounter or ENCOUNTERS:
                scenarios = ["pass", "attack", "block"]
                if encounter == "GREMLIN_MERC_NORMAL":
                    scenarios.append("poison")
                if encounter == "BYGONE_EFFIGY_ELITE":
                    scenarios.append("chaos")
                if encounter == "TERROR_EEL_ELITE":
                    scenarios.append("thorns")
                jobs = [(encounter, f"V91A_NATIVE_{i:02d}", scenario, args.host, Path(folder) / f"{encounter}-{i}-{scenario}")
                        for i in range(args.seeds) for scenario in scenarios]
                for batch in pool.map(run_fixture, jobs):
                    for row in batch:
                        rows.append(row)
                        for monster in row["monsters"]:
                            for arm in ("before", "after"):
                                counts[monster][arm][row[arm][0]] += 1
                print(encounter, Counter(r["after"][0] for r in rows if r["encounter"] == encounter), flush=True)
    result = {"total": {arm: dict(Counter(r[arm][0] for r in rows)) for arm in ("before", "after")},
              "monsters": {name: {arm: {s: counts[name][arm][s] for s in STATUSES}
                                  for arm in ("before", "after")} for name in sorted(counts)}}
    (args.output / "native-summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (args.output / "native-transitions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(json.dumps(result["total"]), flush=True)
    if result["total"]["after"].get("mismatch") or any(
            not results["after"]["match"] for results in result["monsters"].values() if not args.encounter):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
