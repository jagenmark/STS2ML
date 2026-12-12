"""CPU checks for PIMC policy feedback. No simulator or project checkpoints."""

import numpy as np
import pytest

from expert_learning import DRIFT_LIMIT, PairBatch


torch = pytest.importorskip("torch")


def item(p, winner=1, margin=.05):
    return (b"public", [], []), np.array(p, dtype=np.float32), (winner, 0), margin


def test_only_confirmed_log_odds_move_and_scale_is_bounded():
    p = [.5, .3, .2]
    batch = PairBatch([item(p)], "cpu")
    scores = torch.tensor([p]).log().requires_grad_()
    loss = batch.loss(scores, 128)
    loss.backward()
    assert scores.grad[0, 0] > 0 and scores.grad[0, 1] < 0
    assert scores.grad[0, 2] == 0
    assert abs(float(scores.grad.sum())) < 1e-8
    assert scores.grad.abs().max().item() == pytest.approx(1/128)
    with pytest.raises(RuntimeError, match="epoch"):
        batch.metrics()
    batch.loss(scores, 128)
    assert batch.metrics()["expert_tv"] < 1e-6


def test_satisfied_pair_cannot_push_back_toward_old_teacher():
    # The low probability alternative already gained more than a nat.
    batch = PairBatch([item([.9, .05, .05])], "cpu")
    scores = torch.tensor([[.78, .17, .05]]).log().requires_grad_()
    loss = batch.loss(scores, 128)
    loss.backward()
    assert batch.stats[0][0, 1] < DRIFT_LIMIT
    assert loss.item() == 0 and not scores.grad.any()


def test_old_policy_drift_veto_does_not_create_gradient():
    batch = PairBatch([item([.4, .35, .25])], "cpu")
    scores = torch.tensor([[.85, .05, .10]]).log().requires_grad_()
    loss = batch.loss(scores, 128)
    loss.backward()
    assert batch.stats[0][0, 1] > DRIFT_LIMIT
    assert not scores.grad.any()


def test_padded_probabilities_and_logits_leave_other_actions_untouched():
    batch = PairBatch([item([.5, .5]), item([.6, .2, 0., .2], 3, margin=.01)], "cpu")
    scores = torch.tensor([[.5, .5, 0., 0., 0., 0.], [.6, .2, 0., .2, 0., 0.]]).log().requires_grad_()
    loss = batch.loss(scores, 8)
    loss.backward()
    assert scores.grad[0, 1].item() == pytest.approx(-1/8)
    assert scores.grad[1, 3].item() == pytest.approx(-.2/8)
    assert not scores.grad[1, [1, 2, 4, 5]].any()
