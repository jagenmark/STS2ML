import json
from types import SimpleNamespace

import pytest

import eval_macro_choices as macro
from schema14_actions import visit_actions
from schema14_env import Action


def record(state, actions):
    recorder, visit = macro.MacroChoices(), {}
    for _ in range(2):
        recorder.record(visit, state, actions, [1 / len(actions)] * len(actions), 0, .8, None)
        recorder.finish(.7)
    return vars(recorder), visit


@pytest.mark.parametrize("command", [Action, SimpleNamespace])
def test_indexed_menu_matches_individual_descriptions(command):
    state = dict(decision="card_select", min_select=1, max_select=2,
                 cards=[dict(index=9, id="A", name="É", upgraded=True),
                        dict(index=2, id="A", upgrades=0, upgraded=True), dict(index=6, id="B")])
    actions = []
    visit_actions(state, lambda kind, args, *refs, **kw: actions.append(command(kind=kind, args=args)),
                  potion_extension=True)
    expected = [macro.describe(state, a) for a in actions]
    assert macro._selection_options(state, actions) == expected
    data, visit = record(state, tuple(actions))
    menu = dict(phase="card_select", purpose=None, event=None, options=expected)
    key = json.dumps(menu, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert data == dict(menus=[menu], lookup={key: 0}, pending=None)
    assert visit == dict(steps=[dict(menu=0, pick=0, p=[.1666667] * 6, delta=-.1, count=2)])
    assert data["menus"][0]["options"][0]["args"] is actions[0].args
    state["cards"][0]["name"] = "changed"
    assert record(state, actions)[0]["menus"][0]["options"][0]["name"] == "changed"


class CustomCard(dict):
    pass


@pytest.mark.parametrize("cards,args,extra", [
    ([dict(index=1, id="A"), dict(index=1, id="B")], dict(indices="1"), {}),
    ([dict(index=1, id="A"), dict(index=True, id="B")], dict(indices="1"), {}),
    ([dict(index=1.0, id="A")], dict(indices="1"), {}),
    ([dict(index=[], id="A")], dict(indices="1"), {}),
    ([dict(id="A")], dict(indices="1"), {}),
    ([CustomCard(index=1, id="A")], dict(indices="1"), {}),
    ([dict(index=1, id="A")], dict(indices="01,+1"), {}),
    ([dict(index=1, id="A")], dict(indices="1,1"), {}),
    ([dict(index=1, id="A")], dict(indices="1,"), {}),
    ([dict(index=1, id="A")], dict(indices=1), {}),
    ([dict(index=1, id="A")], dict(indices="2"), {}),
    ([dict(index=1, id="A")], dict(indices="1", card_index=0), {}),
    ([dict(index=1, id="A")], dict(indices="1"), dict(macro_context=None)),
])
def test_unusual_bindings_keep_original_results_and_errors(cards, args, extra):
    state = dict(decision="card_select", cards=cards, **extra)
    action = Action("select_cards", args)
    assert macro._selection_options(state, [action]) is None
    try:
        expected = macro.describe(state, action)
    except (ValueError, KeyError, AttributeError) as error:
        with pytest.raises(type(error)) as actual:
            record(state, [action])
        assert actual.value.args == error.args
    else:
        assert record(state, [action])[0]["menus"][0]["options"] == [expected]


def test_custom_action_after_selection_is_read_only_by_original_binder():
    state = dict(decision="card_select", cards=[dict(index=1, id="A")])
    reads = []

    class CustomAction:
        args = {}

        @property
        def kind(self):
            reads.append(1)
            return "skip_select"

    actions = [Action("select_cards", dict(indices="1")), CustomAction()]
    expected = [macro.describe(state, a) for a in actions]
    original_reads = len(reads)
    reads.clear()
    assert record(state, actions)[0]["menus"][0]["options"] == expected
    assert len(reads) == 2 * original_reads
