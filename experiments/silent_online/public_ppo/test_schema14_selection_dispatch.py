"""Sequential card selection on an offline lane."""

from unittest.mock import Mock

import pytest

from schema14_env import Action, Lane


@pytest.mark.parametrize("include, command, args", [
    (True, "select_cards", {"indices": "9,4"}),
    (False, "skip_select", {}),
])
def test_selection_keeps_each_prefix_independent(include, command, args):
    host = Mock()
    host.reset.return_value = dict(decision="card_select", min_select=0, max_select=3,
                                   cards=[dict(index=i) for i in (9, 2, 4)])
    host.step.return_value = dict(decision="game_over", victory=False)
    lane = Lane(host)
    frame = lane.reset("selection")
    prefixes = []
    for take in (include, False, include):
        host.step.assert_not_called()
        prefixes.append(frame.state["subset_progress"])
        kind = "include_card" if take else "omit_card"
        frame = lane.step(next(a for a in frame.actions if a.kind == kind))

    assert prefixes == [dict(cursor=0, selected=[]),
                        dict(cursor=1, selected=[9] if include else []),
                        dict(cursor=2, selected=[9] if include else [])]
    assert len({id(p["selected"]) for p in prefixes}) == 3
    host.step.assert_called_once_with(dict(cmd="action", action=command, args=args))
    assert [kind for kind, _ in frame.state["observed_history"]] == [command]


@pytest.mark.parametrize("progress, field", [
    (dict(cursor=1, selected=[9], extra=[{}]), "extra"),
    (dict(cursor=1, selected=[{}]), "selected"),
])
def test_unexpected_progress_is_deep_copied(progress, field):
    # Exercise the fallback directly, before legal_actions validates the next menu.
    host = Mock()
    state = dict(cards=[{}, {}, {}], subset_progress=progress)
    transition = Lane(host)._dispatch(state, Action("omit_card", {"card_index": 1}))
    assert next(transition) is None
    with pytest.raises(StopIteration) as done:
        next(transition)
    after = done.value.value["subset_progress"]
    assert after == dict(progress, cursor=2)
    assert after[field][0] is not progress[field][0]
    host.step.assert_not_called()
