"""Reproduce the v17535 Aeonglass Fairy discrepancy and isolate the EMA value contrast."""

from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from check_combat_branches import advance, snapshots
from policy_pilot import ART, MAIN, digest, read, write


ROOT_DIGEST = "8d4db839e4dbe1a1a122804b4d2d6f9a6d0e74f87334b292dc0798f05b9869af"


def observe(game, saved):
    from rollout import restore_game
    restore_game(game, deepcopy(saved))
    if not advance(game, "end_turn"):
        raise ValueError("No matching end_turn")
    player = game._state["player"]
    return [game.phase, player["hp"], len(player["potions"] or [])]


def values(game, saved):
    from ppo_actor import evaluation_weights
    from rollout import restore_game
    from schema13_model import infer
    restore_game(game, deepcopy(saved))
    state = game._state
    player = state["player"]
    if [p["id"] for p in player["potions"]] != ["POTION.FAIRY_IN_A_BOTTLE"]:
        raise ValueError("Unexpected potion belt")
    empty = dict(player, potions=[], potion_slots=[-1] * len(player["potion_slots"]))
    rows = []
    try:
        for board in (state, dict(state, player=empty)):
            game._state = board
            rows.append(game.features(include_teacher=False)[1])
    finally:
        game._state = state
        game._pending = None
    if rows[0][1] != rows[1][1]:
        raise ValueError("Legal alternatives changed")
    result = {}
    for version in (17304, 17535, 17664, 17719):
        path = MAIN / f"v{version}.npz"
        weights = evaluation_weights(path, "ema")
        _, value, macro = infer(weights, rows, with_value=True, all_values=True)
        result[version] = dict(value=list(map(float, value)), macro=list(map(float, macro)),
                               checkpoint=digest(path))
    return result


def main():
    from pimc_eval import build_clone_host, lower_priority
    from policy_options import ACTIVE
    from rollout import Rollout, PATCH_RUNTIME, host, restore_game
    if ACTIVE:
        raise ValueError("Use the original policy options")
    lower_priority()
    saved = next(s for _, s in snapshots(read(MAIN / "boundary-17535.json")) if s["expected_digest"] == ROOT_DIGEST)
    modes = ("fresh", "reset", "warm", "fresh", "warm", "reset", "fresh", "warm", "reset")
    cases = []
    with TemporaryDirectory() as work:
        helper = build_clone_host(Path(work), host, runtime=PATCH_RUNTIME)
        for i, mode in enumerate(modes):
            with closing(Rollout(Path(work)/f"case-{i}", act_list="seeded", process_host=helper)) as game:
                if mode == "reset":
                    game.reset("FAIRY-AUDIT")
                elif mode == "warm":
                    restore_game(game, deepcopy(saved))
                    if not advance(game, "play_card", card_index=2) or not advance(game, "end_turn"):
                        raise ValueError("Unexpected warm-up turn")
                cases.append(dict(mode=mode, attempts=[observe(game, saved) for _ in range(3)]))
                print(cases[-1], flush=True)
        with closing(Rollout(Path(work)/"valuation", act_list="seeded", process_host=helper)) as game:
            ema = values(game, saved)
            print(ema)
    path = ART / "schema13-pilots/fairy-host-check.json"
    path.parent.mkdir(exist_ok=True)
    write(path, dict(digest=ROOT_DIGEST, host=digest(PATCH_RUNTIME / "runtime.json"),
                     ema=ema, restore_repeats=cases))


if __name__ == "__main__":
    main()
