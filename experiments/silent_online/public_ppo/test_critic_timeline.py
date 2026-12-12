"""Synthetic fixtures for time windows and adjacent publication pairs."""
import hashlib
import numpy as np
import pytest

from critic_timeline import check, movement, periods


def test_last_publication_needs_a_log_hash_even_with_no_future_actor():
    blob = b"checkpoint"
    sha = hashlib.sha256(blob).hexdigest()
    metrics = {2: dict(sha=sha)}
    assert check(metrics, 3, blob) == sha
    with pytest.raises(ValueError):
        check(metrics, 3, blob+b"x")
    metrics[4] = dict(behavior_version=3, behavior_sha="x")
    with pytest.raises(ValueError):
        check(metrics, 3, blob)
    metrics[4]["behavior_sha"] = sha
    assert check(metrics, 3, blob) == sha


def test_actor_kl_and_ratio_mass_are_forward_and_forced_menus_only_affect_values():
    cfg = dict(domains=[False, True, True], lengths=[2, 1, 2])
    a = dict(raw=dict(values=[[3, 3], [4, 3], [1, 3]], policies=[[.2, .8], [1.], [.8, .2]]))
    b = dict(raw=dict(values=[[3, 3], [3, 1], [2, 1]], policies=[[.8, .2], [1.], [.9, .1]]))
    d = movement([a, b], cfg, "raw")
    assert d["combat"]["menus"] == 1 and d["macro"]["changed_top"] == 1
    assert d["combat"]["n"] == 2 and d["combat"]["rms"] == d["combat"]["centered"] == 1
    assert d["combat"]["outside"] == pytest.approx(.2)
    assert d["combat"]["kl"] == pytest.approx(.8*np.log(.8/.9) + .2*np.log(2.))


def test_diagnostics_remain_separate_from_all_games():
    metrics = [dict(version=i, behavior_version=i-1, gradient_norm_max=2., macro_continuation_mse=.5,
                    reward=2., unique=1, **(dict(value_mse_before=.2, value_mse_after=.1) if i % 2 else {}))
               for i in range(10, 14)]
    games = [dict(version=i, status="terminal", a1=True, a2=True, win=i%2==0, act=3, act_floor=16,
                  floor=49, floors=[17, 16, 16], steps=12, act1_name="name") for i in range(10, 14)]
    out = periods(metrics, games, 10, 14)
    assert out["observations"] == 2 and out["before"] == .2
    assert out["parity"]["even"] == dict(games=2, wins=2, diagnostics=0, before=None, after=None)
    assert out["parity"]["odd"]["after"] == .1 and out["parity"]["odd"]["wins"] == 0
    metrics[-1]["behavior_version"] = 13
    with pytest.raises(ValueError):
        periods(metrics, games, 10, 14)
