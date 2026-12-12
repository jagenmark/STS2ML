"""Verify the host's raw end-turn response before Python can backfill terminal HP."""

import json
from contextlib import closing

import pytest


CASES = ((2, 6), (0, 1), (0, 6), (0, 5), (0, 5), (1, 3), (2, 6), (1, 6))


def test_enemy_turn_waits_for_revives_and_final_defeat(tmp_path, monkeypatch):
    from settings import PATCH_RUNTIME

    flags = json.loads(
        (PATCH_RUNTIME / "runtime.json").read_text(encoding="utf-8-sig")
    ) if PATCH_RUNTIME else {}
    if not flags.get("settled_combat"):
        pytest.skip("Requires a host with synchronized combat endings")
    search = flags.get("pimc_v2") == 1
    monkeypatch.setenv("STS2_PIMC_V2", "1" if search else "0")
    from rollout import Rollout

    with closing(Rollout(tmp_path / "host", act_list="seeded")) as game:
        request = game._game._request

        def act(action, **args):
            return request(dict(cmd="action", action=action, args=args))

        for seed, (option, col) in enumerate(CASES, 1):
            for fairy, tail in ((False, False), (True, False), (False, True), (True, True)):
                request(dict(cmd="training_restore", seed=f"TIME1129_EVAL_{seed:07}", ascension=10,
                             act_list="seeded", history=[]))
                act("choose_option", option_index=option)
                if seed == 8:
                    act("select_cards", indices="2")
                request(dict(cmd="get_map"))
                extras = dict(relics=["RING_OF_THE_SNAKE", "LIZARD_TAIL"]) if tail else {}
                request(dict(cmd="set_player", hp=1, potions=["FAIRY_IN_A_BOTTLE"] if fairy else [], **extras))
                state = act("select_map_node", col=col, row=1)
                spent_fairy = spent_tail = False
                for _ in range(25):
                    assert state["decision"] == "combat_play"
                    state = act("end_turn")
                    player = state["player"]
                    if state["decision"] == "game_over":
                        assert not state["victory"] and player["hp"] == 0
                        # The search host deliberately withholds training-only labels.
                        if search:
                            assert "schema12_end_combat_hp" not in player
                        else:
                            assert player["schema12_end_combat_hp"] == 0
                        assert (spent_fairy, spent_tail) == (fairy, tail), (seed, fairy, tail)
                        break
                    assert player["hp"] > 0
                    spent_fairy |= fairy and not player["potions"]
                    spent_tail |= any(r["id"] == "RELIC.LIZARD_TAIL" and r["is_used_up"] for r in player["relics"])
                else:
                    pytest.fail(f"Expected a loss after exhausting all revives on seed {seed}")
