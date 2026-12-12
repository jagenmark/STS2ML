"""Regression checks for the matched starting EMA and cap diagnostics."""
from types import SimpleNamespace
import pytest

from clip_cap_report import observe, summarize
from clip_start_report import check_design


def test_identical_settings_allow_a_different_wrapper_only_for_the_initial_model():
    original = dict(plan="p", evaluator="e", host="h", dll="d", first=1, n=4096,
                    block=16, group=128, workers=8, lanes=2, weights="ema", wrapper="old")
    plan = {"source": {"v21618.npz": "initial"}}
    start = dict(original, wrapper="new", endpoints={"start": dict(version=21618, current="initial")})
    check_design(start, original, plan)
    for key in original.keys() - {"wrapper"}:
        with pytest.raises(ValueError, match=key):
            check_design(dict(start, **{key: None}), original, plan)
    with pytest.raises(ValueError, match="weights"):
        check_design(dict(start, endpoints={}), original, plan)


def test_trace_counts_offers_once_per_decision_and_only_on_final_floor():
    state = dict(hand=[dict(index=1, id="CARD.X")], player=dict(hp=7), enemies=[dict(id="M", hp=3)])
    card = SimpleNamespace(kind="play_card", args={"card_index": 1})
    actions = [card, card, SimpleNamespace(kind="end_turn")]
    game = SimpleNamespace(_state=state, _pending=(None, actions), phase="combat_play")
    ep = SimpleNamespace(steps=2999, floors=[17, 16, 11])
    last = observe(ep, game, [.1, .2, .7], 2, lambda _: "elite")
    earlier = dict(last, floor=41, step=600)
    before = dict(last, step=2998, picked="CARD.X", monsters=[("M", 4, 0)])
    out = summarize([earlier, before, last])
    assert out["tail_offers"] == {"CARD.X": 2, "end_turn": 2}
    assert out["tail_actions"] == {"CARD.X": 1, "end_turn": 1}
    assert out["tail_enemy_hp_changes"] == 1
    with pytest.raises(ValueError):
        summarize([last, last])
    with pytest.raises(ValueError):
        summarize([earlier, before])
    with pytest.raises(ValueError):
        observe(ep, game, [.5, .5], 0, lambda _: "elite")
