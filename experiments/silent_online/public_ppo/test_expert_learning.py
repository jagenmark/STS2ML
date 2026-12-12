"""CPU checks for PIMC policy feedback. No simulator or project checkpoints."""

import numpy as np
import pytest

from expert_learning import DRIFT_LIMIT, PairBatch


torch = pytest.importorskip("torch")


def item(p, winner=1, margin=.05):
    return (b"public", [], []), np.array(p, dtype=np.float32), (winner, 0), margin


@pytest.mark.parametrize(("teacher", "student", "ahead"), (
    ([.50, .30, .20], [.48, .29, .23], True),
    ([.90, .05, .05], [.78, .17, .05], False),
    ([.40, .35, .25], [.85, .05, .10], True),
    ([.53, .000094, .469906], [.54, .00001, .45999], False),
))
def test_offline_goal_matches_policy_gradient_gates(teacher, student, ahead):
    from expert_student import pair_goal
    pair = item(teacher)
    batch = PairBatch([pair], "cpu")
    scores = torch.tensor([student]).log().requires_grad_()
    probe = pair_goal(scores.detach().numpy()[0], pair[1], 1, 0)
    batch.loss(scores, 1024).backward()
    assert probe["target_gap"] == pytest.approx(batch.goal.item(), abs=1e-6)
    assert probe["target_ahead"] == ahead
    assert probe["actionable"] == bool(scores.grad.abs().max().item())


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


def test_student_favorite_is_telemetry_only_including_third_actions():
    batch = PairBatch([item([.4, .31, .29])] * 3, "cpu")
    # First epoch has all three kinds, second has two third choices. One of
    # the latter is far enough from the teacher to have no gradient.
    for third in ([.36, .34, .30], [.01, .01, .98]):
        logits = torch.tensor([third, [.3, .4, .3], [.36, .24, .4]]).log().requires_grad_()
        batch.loss(logits, 32).backward()
        assert logits.grad[2, 1] < 0 and logits.grad[2, 0] > 0
        assert not logits.grad[:, 2].any()
    stats = batch.metrics()
    assert stats["expert_top_original"] == pytest.approx(1/6)
    assert stats["expert_top_proposed"] == pytest.approx(2/6)
    assert stats["expert_top_other"] == pytest.approx(3/6)
    assert stats["expert_active_other"] == pytest.approx(2/6)


def test_padded_probabilities_and_logits_leave_other_actions_untouched():
    batch = PairBatch([item([.5, .5]), item([.6, .2, 0., .2], 3, margin=.01)], "cpu")
    scores = torch.tensor([[.5, .5, 0., 0., 0., 0.], [.6, .2, 0., .2, 0., 0.]]).log().requires_grad_()
    loss = batch.loss(scores, 8)
    loss.backward()
    assert scores.grad[0, 1].item() == pytest.approx(-1/8)
    assert scores.grad[1, 3].item() == pytest.approx(-.2/8)
    assert not scores.grad[1, [1, 2, 4, 5]].any()
