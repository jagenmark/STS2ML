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
