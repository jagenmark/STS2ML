"""Training cap diagnostics never modify the step limit or expose action parameters."""

import json
from io import StringIO

import pytest

from ppo_actor import step_limit_context
from ppo_timed import write_episode_receipts


def command(kind, index=0):
    return {"cmd": "action", "action": kind, "args": {"index": index}}


def test_trailing_loop_counts_full_commands_and_stays_out_of_action_parameters():
    menu = dict(context=dict(room_type="RestSite"), decision="rest_site")
    card = dict(context=dict(room_type="RestSite"), decision="card_select", card_selection=dict(kind="smith"))
    select, back = command("choose_option", 1), command("skip_select")
    history = [command("choose_option", 2), back] + [select, back] * 1200
    before = json.dumps(history)
    data = step_limit_context(card, menu, history)
    assert data == dict(room="RestSite", before="card_select", after="rest_site", selection="smith",
                        commands=2402, tail=["choose_option", "skip_select"]*4, period=2, repetitions=1200)
    assert step_limit_context(menu, card, history+[select])["selection"] == "smith"
    assert json.dumps(history) == before
    stream = StringIO()
    write_episode_receipts(stream, 42, [dict(episodes=[dict(status="step_limit", step_limit_context=data)])])
    payload = json.loads(stream.getvalue())
    assert payload["version"] == 42 and payload["step_limit_context"] == data
    assert "args" not in stream.getvalue() and len(stream.getvalue()) < 512


@pytest.mark.parametrize("history", [[], [command("end_turn")]*2,
                                      [command("play_card", n) for n in range(24)]])
def test_short_or_different_moves_are_not_reported_as_identical(history):
    data = step_limit_context({"decision": "combat_play"}, {"decision": "combat_play"}, history)
    assert data["period"] == data["repetitions"] == 0
    assert data["selection"] is None and data["commands"] == len(history)


def test_shop_removal_is_distinct_from_upgrading():
    history = [command("buy_remove"), command("skip_select")]*20
    state = dict(decision="card_select", context=dict(room_type="Shop"), card_selection=dict(kind="remove"))
    data = step_limit_context(state, dict(decision="shop"), history)
    assert (data["room"], data["selection"], data["period"], data["repetitions"]) == ("Shop", "remove", 2, 20)


def test_combat_cap_preserves_starting_encounter_with_one_survivor_but_no_hidden_order():
    state = dict(decision="combat_play", context=dict(room_type="Elite"), round=137,
                 player=dict(hp=45, block=3633), player_powers=[dict(id="POWER.HEX_POWER")],
                 enemies=[dict(id="MONSTER.SPECTRAL_KNIGHT", hp=16, block=0)],
                 hand=[dict(id="CARD.DEFLECT", type="Skill")],
                 draw_pile=[dict(id="CARD.DODGE_AND_ROLL", type="Skill"), dict(id="CARD.BLUR", type="Skill")],
                 draw_pile_count=2, discard_pile=[], play_pile=[], exhaust_pile_count=26,
                 exhaust_pile=[dict(id="CARD.NEUTRALIZE", type="Attack")])
    recorded = json.dumps(state)
    target = "MONSTER.FLAIL_KNIGHT+MONSTER.MAGI_KNIGHT+MONSTER.SPECTRAL_KNIGHT"
    info = step_limit_context({}, state, [], encounter=target)["combat"]
    assert recorded == json.dumps(state)
    assert (info["encounter"], info["turn"], info["hp"], info["block"]) == (target, 137, 45, 3633)
    assert info["enemies"] == [["MONSTER.SPECTRAL_KNIGHT", 16, 0]]
    assert info["powers"] == ["POWER.HEX_POWER"]
    assert info["attacks"] == 0 and info["exhausted"] == 26 and info["cards"] == 3
    assert dict(info["remaining"]) == {"CARD.DEFLECT": 1, "CARD.BLUR": 1, "CARD.DODGE_AND_ROLL": 1}
    state["draw_pile"].reverse()
    assert step_limit_context({"combat_state": state}, {}, [], encounter=target)["combat"] == info
    state["draw_pile_count"] = 3
    incomplete = step_limit_context({}, state, [])["combat"]
    assert "attacks" not in incomplete and "remaining" not in incomplete
    assert incomplete["encounter"] == "MONSTER.SPECTRAL_KNIGHT"


def test_combat_cap_counts_all_active_cards_but_bounds_identifiers():
    state = dict(round=19, player={}, enemies=[dict(id="MONSTER.DUMMY")], player_powers=None,
                 hand=[], draw_pile=[], play_pile=[dict(id="X", type="Attack")],
                 discard_pile=[dict(id=str(n), type="Attack") for n in range(24)])
    data = step_limit_context({}, state, [])["combat"]
    assert data["cards"] == data["attacks"] == 25
    assert data["omitted_kinds"] == 9 and len(data["remaining"]) == 16
