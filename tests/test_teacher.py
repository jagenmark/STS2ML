import pytest

from sts2rl import teacher
from sts2rl.native import NativeError, legal_actions


def selection(n=10, lo=0, hi=10):
    return {
        "decision": "card_select", "min_select": lo, "max_select": hi,
        "player": {"block": 3},
        "combat_state": {"enemies": [{"intents": [{"damage": 4, "hits": 2}]}] * 3,
                         "energy": 2},
        "cards": [{"index": j, "type": "Attack", "cost": 1, "stats": {"damage": j % 7}}
                  for j in range(n)],
    }


@pytest.mark.parametrize("source,power", [
    ("end_turn", "POWER.WELL_LAID_PLANS"), ("end_turn", "POWER.OTHER"),
    ("play_card", "POWER.WELL_LAID_PLANS"),
])
def test_selection_scores_in_legal_order(monkeypatch, source, power):
    state = selection()
    state["selection_source"] = {"kind": source}
    state["combat_state"]["player_powers"] = [{"id": power}]
    cards = state["cards"]
    cards[0].update(index=-7, stats={"damage": 1e16})
    cards[1].update(stats={"damage": 1.0})
    cards[2].update(stats={"damage": -1e16})
    cards[3].update(type="Curse", cost=9)
    cards[4].update(type="Status")
    cards[5].update(cost=3)
    cards[6].update(stats={"block": 40})
    cards[7].update(stats={"damage": -1.5, "block": -2})
    cards[8].update(stats=None)
    actions = legal_actions(state)
    expected = [teacher.heuristic_score(state, a) for a in actions]
    observed = []

    def observe_max(*args, **kwargs):
        if "key" in kwargs:
            observed.extend((a, kwargs["key"](a).hex()) for a in args[0])
        return max(*args, **kwargs)

    monkeypatch.setattr(teacher, "max", observe_max, raising=False)
    monkeypatch.setattr(teacher, "heuristic_score", lambda *_: pytest.fail("unexpected fallback"))
    assert teacher.heuristic(state) == actions[expected.index(max(expected))]
    assert observed == [(a, score.hex()) for a, score in zip(actions, expected)]


@pytest.fixture
def scalar_calls(monkeypatch):
    scalar = teacher.heuristic_score
    calls = []

    def record(state, action):
        calls.append(action)
        return scalar(state, action)

    monkeypatch.setattr(teacher, "heuristic_score", record)
    return calls


@pytest.mark.parametrize("n,lo,hi", [(2, 0, 1), (23, 0, 1), (24, 0, 1), (40, 0, 2),
                                     (1024, 1, 1)])
def test_first_tie_and_threshold(scalar_calls, n, lo, hi):
    state = selection(n, lo, hi)
    actions = legal_actions(state)
    assert teacher.heuristic(state) == actions[0]
    assert scalar_calls == (actions if len(actions) <= 24 else [])


def test_nonadjacent_duplicate_uses_first_card(scalar_calls):
    # Omitting any one card still produces 26 distinct legal actions.
    state = selection(26, 25, 25)
    state["cards"][-1].update(index=0, stats={"damage": 99})
    actions = legal_actions(state)
    # The first combination omitting a six-damage card leaves out index 20.
    assert teacher.heuristic(state) == actions[5]
    assert scalar_calls == actions


def test_unsupported_numeric_field_falls_back_even_when_scalar_accepts_it(scalar_calls):
    state = selection()
    state["cards"][0]["stats"]["damage"] = True
    actions = legal_actions(state)
    assert teacher.heuristic(state) == actions[0]
    assert scalar_calls == actions


def test_bad_power_does_not_mask_earlier_card_error():
    state = selection()
    state["selection_source"] = {"kind": "end_turn"}
    state["combat_state"]["player_powers"] = [{}]
    del state["cards"][0]["type"]
    with pytest.raises(KeyError, match="type"):
        teacher.heuristic(state)


def test_large_reward_stays_scalar(scalar_calls):
    state = selection(30)
    state["decision"] = "card_reward"
    actions = legal_actions(state)
    assert teacher.heuristic(state) == actions[6]
    assert scalar_calls == actions


@pytest.mark.parametrize("change", [
    {"index": True}, {"index": "12"}, {"index": 1.5}, {"cost": None},
    {"stats": {"damage": "bad"}}, {"stats": ["bad"]},
])
def test_malformed_selection_preserves_scalar_error(change):
    state = selection()
    state["cards"][0].update(change)
    with pytest.raises((ValueError, StopIteration, TypeError, AttributeError)) as error:
        max(legal_actions(state), key=lambda a: teacher.heuristic_score(state, a))
    with pytest.raises(type(error.value)) as actual:
        teacher.heuristic(state)
    assert actual.value.args == error.value.args


def test_selection_limit_still_validated():
    with pytest.raises(NativeError, match="no truncation"):
        teacher.heuristic(selection(11, 0, 11))
