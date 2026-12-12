"""First-turn comparisons use actual policy inputs at the leaf only."""

import struct
from types import SimpleNamespace

import pytest

from check_expert_sequence import moves, signature, summarize, trace_arm


def test_signature_separates_history_from_every_other_policy_input():
    from schema13_features import DTYPE

    h = struct.pack("<BHHH", 1, 1, 1, 2)
    a, b = bytes(DTYPE.itemsize), b"1" + bytes(DTYPE.itemsize - 1)
    original = signature((h+a+a, [b"doc"], [0.]))
    order = signature((h+b+a, [b"doc"], [0.]))
    assert order["history"] != original["history"] and order["other"] == original["other"]
    for row in ((h+a+b, [b"doc"], [0.]), (h+a+a, [b"alt"], [0.]), (h+a+a, [b"doc"], [.1])):
        changed = signature(row)
        assert changed["history"] == original["history"] and changed["other"] != original["other"]


def test_sequence_resolves_each_card_before_its_command_and_keeps_targets():
    def hand(name):
        return dict(hand=[dict(index=1, id=name)])

    play = dict(action="play_card", args=dict(card_index=1, target_index=3))
    drink = dict(action="use_potion", args=dict(potion_index=0))
    inventory = dict(player=dict(potions=[dict(index=0, id="P")]))
    trace = [(1, hand("B")), (0, inventory), (0, {})]
    assert moves(hand("A"), [play, play, drink], trace) == ["A@3", "B@3", "P"]
    with pytest.raises(ValueError):
        moves(hand("A"), [play], trace)


def test_terminal_trace_never_reuses_previous_decision_as_a_leaf():
    def rollout(root, action, seed, one, trace):
        trace.append((action, {}))
        assert (yield "row") == "logits"
        trace.append((0, {"game_over": True}))
        return 2.

    host = SimpleNamespace(history=[dict(action="select_cards"), dict(action="end_turn")])
    lane = SimpleNamespace(rollout=rollout, game=SimpleNamespace(_game=host))
    trajectory = trace_arm(lane, 4, 7, SimpleNamespace(observation={}), None)
    assert next(trajectory) == "row"
    with pytest.raises(StopIteration) as done:
        trajectory.send("logits")
    last = done.value.value
    assert last["leaf"] is None and last["score"] == 2. and last["moves"] == ["select_cards", "end_turn"]


def test_same_visible_board_does_not_imply_history_is_the_only_difference():
    def move(board="x", other="p", history="a", score=3.):
        leaf = dict(other=other, history=history) if other else None
        return dict(board=board, leaf=leaf, moves=["end_turn"], score=score)

    cases = [move(history="b", score=2.), move(board="y"), move(other="q"), move(other=None), move()]
    rows = [{"4": move(), "9": rhs} for rhs in cases]
    result = summarize(rows, [4, 9])
    assert result["lines"]["4"]["unique"] == 1
    assert result["pairs"]["4-9"] == dict(same_board=4, same_nonhistory_inputs=2,
                                          only_history_differs=1, score_gap_if_history_differs=1.)
    with pytest.raises(ValueError):
        summarize(rows, [4])
    with pytest.raises(ValueError):
        summarize(rows, [4, 7])
