"""Credit already paid at entry must be excluded from saved-state return checks."""

import numpy as np
import pytest

from critic_outcomes import errors, finishing_policy, period, remaining


def sample(act, floor, paid=False):
    return dict(seed="s", act=act, state=dict(context=dict(act=act, floor=floor), act3_boss1_cleared=paid))


def outcome(floors, win=False, status="terminal"):
    return dict(seed="s", act=3 if floors[2] else 2 if floors[1] else 1, win=win, status=status,
                floor=sum(floors), floors=floors)


def test_reward_remaining_from_earlier_acts():
    e = outcome([17, 18, 16], win=True)
    assert remaining(sample(1, 1), e) == pytest.approx(50*.02 + .1 + .5 + 1.5 + 4)
    assert remaining(sample(2, 0), e) == pytest.approx(34*.02 + .5 + 1.5 + 4)
    assert remaining(sample(3, 0), e) == pytest.approx(16*.02 + 1.5 + 4)
    assert remaining(sample(3, 15, True), e) == pytest.approx(.02 + 4)
    assert remaining(sample(3, 15, True), outcome([17, 18, 16])) == pytest.approx(.02)
    assert remaining(sample(1, 16), outcome([17, 0, 0])) == pytest.approx(.02)
    assert remaining(sample(2, 11), outcome([17, 12, 0], status="step_limit")) == pytest.approx(-.98)


def test_rejects_mismatched_progress():
    e = outcome([17, 16, 15])
    with pytest.raises(ValueError):
        remaining(sample(3, 15, True), e)
    with pytest.raises(ValueError):
        remaining(sample(2, 17), e)
    with pytest.raises(ValueError):
        remaining(sample(3, 15), dict(e, seed="other"))
    with pytest.raises(ValueError):
        remaining(sample(1, 1), dict(e, status="host_error"))


def test_separates_common_bias_and_state_error():
    x = errors(np.arange(4.)+.4, np.arange(4.))
    assert x["bias"] == pytest.approx(.4)
    assert x["mse"] == pytest.approx(.16)
    assert x["centered_mse"] == pytest.approx(0.)


def test_reporting_uses_paired_diagnostics_and_all_updates_for_bias():
    metrics = [dict(version=i, behavior_version=i-1, gamma=1., gae_lambda=.95, reward=3.,
                    fresh_macro_value_minus_return=.1*(-1)**i)
               for i in range(256)]
    for m in metrics[15::16]:
        m.update(value_mse_before=.2, value_mse_after=.1)
    out = period(metrics)
    assert out["diagnostics"] == out["odd_updates"] == 16
    assert out["fresh_macro_bias_even_minus_odd_by_64"] == pytest.approx([.2]*4)
    metrics[15]["value_mse_after"] = None
    with pytest.raises(ValueError, match="Missing diagnostics"):
        period(metrics)


def test_finishing_policy_is_the_actor_used_for_the_last_move():
    m = [dict(version=31, behavior_version=30), dict(version=32, behavior_version=31)]
    ends = [dict(version=31, win=True), dict(version=32, win=False), dict(version=33, win=True)]
    assert finishing_policy(m, ends) == dict(even=dict(games=1, wins=1), odd=dict(games=1, wins=0))
    with pytest.raises(ValueError, match="fresh"):
        finishing_policy(m, [dict(ends[1], replayed=True)])
