"""Card-reward crossover safety and common action uniforms. CPU only."""
from types import SimpleNamespace

import numpy as np
import pytest

from decision_panel import Trace, choose
from draft_trial import MenuView, decide, split_decision


def fake(phase="card_reward"):
    ticket = object()
    row = b"board", (b"take", b"pass"), np.zeros(2, np.float32)
    menu = [SimpleNamespace(kind=x) for x in ("select_card_reward", "skip_card_reward")]
    game = SimpleNamespace(phase=phase, _pending=(ticket, menu))
    game.features = lambda *, include_teacher: (ticket, row)
    view = MenuView(game)
    tok, encoded = view.features(include_teacher=False)
    assert tok is ticket and encoded is row
    return view, row


@pytest.mark.parametrize("phase", ["card_select", "combat_play", "rest_site", "shop", "map_select"])
def test_other_phases_use_the_original_policy_and_no_extra_rng(phase):
    game, _ = fake(phase)
    p = np.array([.3, .7])
    left, right = np.random.default_rng(411), np.random.default_rng(411)
    a, used = decide(game, left, p, lambda _: pytest.fail("unexpected donor"), Trace())
    assert used is p and a == choose(p, 1., right)
    assert left.random() == right.random()


def test_only_reward_probabilities_change_without_touching_action_order():
    game, row = fake()
    a, b = np.array([1., 0.]), np.array([0., 1.])
    trace = Trace()
    left, right = np.random.default_rng(92), np.random.default_rng(92)
    before = game._pending

    def donor(x):
        assert x is row
        return b

    assert decide(game, left, a, None, Trace())[0] == 0
    choice, used = decide(game, right, a, donor, trace)
    assert choice == 1 and used is b and before is game._pending
    assert trace.choices["reward_top_changed"] == trace.choices["reward_skip"] == 1
    assert trace.choices["reward_skip_base_mass"] == 0 and trace.choices["reward_skip_mass"] == 1
    assert left.random() == right.random()


def test_wrong_or_stale_menu_is_rejected():
    game, _ = fake()
    p = np.array([.25, .75])
    rng = np.random.default_rng(998)
    with pytest.raises(ValueError, match="changed the menu"):
        decide(game, rng, p, lambda _: np.ones(3)/3, Trace())
    game.base._pending = (object(), game._pending[1])
    with pytest.raises(ValueError, match="Unbound"):
        decide(game, rng, p, lambda _: p, Trace())


@pytest.mark.parametrize("combat", [False, True])
def test_mixed_policy_routes_the_same_card_select_by_combat_flag(combat):
    view, row = fake("card_select")
    main = np.array([1., 0.])
    trace = Trace()
    left, right = np.random.default_rng(42), np.random.default_rng(42)

    def donor(x):
        assert x is row and not combat
        return np.array([0., 1.])

    i, used = split_decision(view, left, main, donor, trace, combat=combat)
    assert i == int(not combat) == choose(used, 1., right)
    assert left.random() == right.random()
    assert trace.choices["macro_from_donor"] == trace.choices["macro_top_changed"] == int(not combat)
