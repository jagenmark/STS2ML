"""Play fixed public hand estimates on one disposable v0.114 CPU host."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from hand_damage import estimate_hand


STRIKE = "STRIKE_SILENT"
CASES = (
    ("SHRINKER_BEETLE_WEAK", 0, [STRIKE] * 5),
    ("SEAPUNK_WEAK", 0, ["PREDATOR", "NEUTRALIZE", STRIKE, "DEFEND_SILENT", "SLICE"]),
    ("BOWLBUGS_WEAK", 1, ["DAGGER_SPRAY"] * 5),
    ("SLIMES_WEAK", 0, ["POISONED_STAB"] * 5),
    ("SLIMES_WEAK", 1, ["POISONED_STAB"] * 5),
    ("SLIMES_WEAK", 2, ["NEUTRALIZE", STRIKE, "SLICE", STRIKE, "DEFEND_SILENT"]),
    ("THIEVING_HOPPER_WEAK", 0, ["BACKSTAB", "SLICE", "NEUTRALIZE", "DASH", STRIKE]),
    ("NIBBITS_WEAK", 0, ["DEADLY_POISON"] * 5),
    ("MAWLER_NORMAL", 0, ["DASH", "DEFEND_SILENT", "SLICE", STRIKE, "SNAKEBITE"]),
)


def remaining(game, target_id):
    # Fixtures use unique monster IDs. A kill can renumber all later targets.
    if game.phase not in ("combat_play", "map_select", "card_reward"):
        raise ValueError(f"Unexpected follow-up prompt: {game.phase}")
    return next((e["hp"] for e in game._state.get("enemies", ()) if e["id"] == target_id), 0)


def check(game, fight, target, deck):
    from numeric import public_board
    from verify_schema11 import install, step

    game.reset("SCHEMA-HAND-FIXTURES")
    game._game._request(dict(cmd="set_player", relics=[], deck=deck))
    install(game, cmd="enter_room", type="monster", encounter=fight)
    state = public_board(game._state)
    enemy = next(e for e in state["enemies"] if e["index"] == target)
    ident = enemy["id"]
    if sum(e["id"] == ident for e in state["enemies"]) != 1:
        raise ValueError("This check requires a unique target ID")
    prediction = estimate_hand(state)[target]
    cards = {c["index"]: c["id"] for c in state["hand"]}
    original = list(cards)
    played = []
    for play in prediction.plays:
        hand = game._state["hand"]
        if [c["id"] for c in hand] != [cards[i] for i in original]:
            raise ValueError("Hand changed beyond removal of a played card")
        slot = original.index(play.card_index)
        args = {"card_index": hand[slot]["index"]}
        if play.target_index is not None:
            if play.target_index != target:
                raise ValueError("Unexpected focus target")
            args["target_index"] = next(e["index"] for e in game._state["enemies"] if e["id"] == ident)
        step(game, "play_card", **args)
        played.append(cards[original.pop(slot)])
        if not remaining(game, ident):
            break
    direct = remaining(game, ident)
    if direct and prediction.poison_hp_loss:
        # These fixtures have no regeneration or other end-of-turn HP effects.
        step(game, "end_turn")
    actual = remaining(game, ident)
    expected_direct = enemy["hp"] - prediction.direct_hp_loss
    return dict(fight=fight, target=ident, start=enemy["hp"], plays=played,
                predicted_direct_hp=expected_direct, observed_direct_hp=direct,
                predicted_hp=prediction.hp_left, observed_hp=actual,
                lethal=prediction.estimated_lethal, warnings=prediction.warnings,
                match=direct == expected_direct and actual == prediction.hp_left)


def main():
    if os.getenv("PUBLIC_MODEL_SCHEMA") != "13" or not os.getenv("PUBLIC_PATCH_RUNTIME"):
        raise SystemExit("Set PUBLIC_MODEL_SCHEMA=13 and PUBLIC_PATCH_RUNTIME to the v0.114 host")
    from rollout import Rollout

    with TemporaryDirectory(prefix="hand-damage-check-") as work:
        game = Rollout(Path(work) / "host", act_list="seeded")
        try:
            results = [check(game, *case) for case in CASES]
        finally:
            game.close()
    print(json.dumps(dict(cases=results, matched=sum(r["match"] for r in results),
                          lethal=sum(r["lethal"] for r in results),
                          false_lethal=sum(r["lethal"] and r["observed_hp"] > 0 for r in results)),
                     indent=2))


if __name__ == "__main__":
    main()
