"""Consecutive transitions from pinned v0.111.0 native combat receipts."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from sts2rl.combat_search_v2.encounters_v91b import SEGMENTS
from sts2rl.combat_search_v2.integration import CombatSearchV2, _difference
from sts2rl.combat_search_v2.planner import Config
from sts2rl.combat_search_v2.state import END_TURN, Move, project, root_move
from sts2rl.combat_search_v2.transitions import advance
from sts2rl.native import legal_actions
from test_combat_search_v2 import card, enemy, view


FLAGS = dict(card_fidelity_v91b=True, draw_select_v91b_v2=True,
             combat_bugs_v91b=True, encounters_complete_v91=True)


@pytest.fixture(scope="module")
def sequences():
    return json.loads(Path(__file__).with_name("fixtures").joinpath("v91b_draw_v2_native_sequences.json").read_bytes())


@pytest.mark.parametrize("name,blocks", [("footwork", (0, 13)), ("vambrace", (18, 27))])
def test_ultimate_defend_refreshes_native_block_between_plays(sequences, name, blocks):
    first, second, last = sequences[name]["observations"]
    play_first, play_second = sequences[name]["actions"]
    board = project(first, resilient_v72=True, silent_cards_v67=True, **FLAGS)
    first_move = root_move(board, play_first["action"], play_first["args"])
    state = advance(board.state, first_move)
    remaining_slots = tuple(c.slot for c in board.state.hand if c.slot != first_move.slot)
    second_slot = remaining_slots[play_second["args"]["card_index"]]
    assert not state.boundary
    assert state.block == second["player"]["block"] == blocks[0]
    card = next(c for c in state.hand if c.slot == second_slot)
    assert dict(card.variant.stats)["block"] == (11 if name == "footwork" else 18)

    state = advance(state, Move("play_card", card.slot))
    assert not state.boundary
    assert state.block == last["player"]["block"] == blocks[1]
    if name == "vambrace":
        assert board.state.relics[0].status == "Active"
        assert state.relics[0].status == last["player"]["relics"][0]["status"] == "Normal"


@pytest.mark.parametrize("player,target", [((("STRENGTH", 2),), ()), ((("WEAK", 1),), ()),
                                           ((), (("VULNERABLE", 1),))])
def test_generic_attack_stops_when_the_native_damage_preview_is_stale(player, target):
    strike = card("FLASH_OF_STEEL", kind="Attack", target="AnyEnemy")
    strike.update(stats={"damage": 12}, damage_by_target=[{"target_index": 0, "damage": 12}])
    public = view(strike, enemies=[enemy("ENTOMANCER", hp=50)])
    state = project(public, resilient_v72=True, **FLAGS).state
    state = replace(state, powers=player, enemies=(replace(state.enemies[0], powers=target),))
    result = advance(state, Move("play_card", 0, 0))
    assert result.boundary.reason == "stale damage preview/FLASH_OF_STEEL"
    assert result.enemies[0].hp == 50


def test_seeded_0012_retains_hourglass_knockout_phase_across_native_actions(sequences):
    receipt = sequences["CSV41DEV_SEEDED_0012"]
    observations = receipt["observations"]
    bridge = CombatSearchV2(Config(resilient_search_v72=True, silent_cards_v67=True,
                                   v61_act2_hallways_act3=True, **FLAGS), record=True)
    for i, command in enumerate(receipt["actions"]):
        before, after = observations[i:i + 2]
        action = next(a for a in legal_actions(before) if a.command() == command)
        bridge.choose(before, action, legal_actions)
        board, _ = bridge._decision
        state = board.state
        if before["round"] == 3:
            front = next(e for e in state.enemies if e.name == SEGMENTS[0])
            assert (state.act, state.floor, front.hp, dict(front.powers)["POISON"]) == (2, 11, 11, 9)
            assert any(r.name == "MERCURY_HOURGLASS" and dict(r.stats)["damage"] == 3 for r in state.relics)
        else:
            front = next(e for e in state.enemies if e.name == SEGMENTS[0])
            assert (state.round, front.hp, front.reattach_due, state.reattach_pending) == (4, 0, False, False)
        bridge.observe(action, after, legal_actions)

    actual = project(after, late_prompts=True, silent_cards_v67=True, resilient_v72=True, **FLAGS).state
    predicted = advance(state, END_TURN)
    assert predicted.outcome == "completed" and predicted.round == actual.round == 5
    assert not _difference(predicted, actual)
    assert [(e.name, e.hp) for e in predicted.enemies if e.hp > 0] == list(zip(SEGMENTS[1:], (8, 10)))
    assert bridge.records[-1]["oracle"] == ["end_turn", "match", ""]

    unobserved = project(before, late_prompts=True, silent_cards_v67=True, resilient_v72=True, **FLAGS).state
    assert advance(unobserved, END_TURN).boundary.reason == "unwitnessed segment knockout"
