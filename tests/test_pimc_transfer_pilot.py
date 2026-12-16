import numpy as np
import pytest

from scripts.archive.pimc.pimc_transfer_pilot import Sample, agreement, gates, opportunity, pair_effect, transfer


def sample(seed, p=(.5, .25, .25), gain=.1):
    return Sample(str(seed), "boss", 0, 1, np.array(p), .05, gain)


def test_gradient_agreement_ignores_every_example_from_same_seed():
    x = np.array([[1., 0.], [1., 0.], [2., 1.]])
    y = np.array([3., 4., -1.])
    np.testing.assert_array_equal(agreement(x, y, ["a", "a", "b"]), [-6., -8., -14.])
    assert not agreement(x, y, ["a"] * 3).any()


def test_pair_effect_keeps_mass_outside_the_two_compared_actions():
    rows = [sample(1), sample(2, gain=-.3)]
    np.testing.assert_allclose(pair_effect(rows, np.zeros(2)), 0.)
    np.testing.assert_allclose(pair_effect(rows, np.log([2., 2.])), [.0125, -.0375])


def test_gate_cost_and_validation_are_separate():
    rows = [sample(1), sample(2, (.99, .01), gain=-.4)]
    result = gates(rows, .005)
    assert result["selected"] == 1
    assert result["rules"]["entropy"]["per_root"] == pytest.approx(.05)
    assert result["matched_random"] == pytest.approx(-.075)
    assert gates(rows, .1)["all"] == 0


def test_zero_transfer_does_not_invent_an_improvement():
    rows = [sample(i) for i in range(8)]
    result = transfer(rows, np.zeros((8, 2)), [sample(9)], np.ones((1, 2)))
    assert result["matched_random"] == 0 and result["selected"] == 2
    assert all(r["vs_random"]["mean"] == 0 for r in result["methods"].values())


def test_gain_prediction_is_independent_of_target_worlds_and_challenger():
    train = [sample(1), sample(2, (.99, .01), gain=-.4)]
    rows = [sample(5), sample(6, (.99, .01))]
    scores = opportunity(train, rows, .005)
    assert scores[0] > scores[1]
    rows[0].screen, rows[1].heldout, rows[0].challenger = 500, -100, 2
    np.testing.assert_array_equal(scores, opportunity(train, rows, .005))
