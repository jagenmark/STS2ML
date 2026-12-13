"""Synthetic checks plus an optional offline replay of two retained publications."""
import gzip
import json
import os

import numpy as np
import pytest

import reg08_panel as panel
import reg08_policy as policy


def matrix(values):
    p = np.array(values)
    return np.stack((p, 1-p), axis=-1)[:, None, :]


@pytest.mark.parametrize("end,back,retained,net", [
    (.2, .5, 0., 0.), (.1, .5, 0., .1), (.6, .1, .4, .4), (.9, 0., .5, .7)])
def test_initial_motion(end, back, retained, net):
    data = policy.horizons(matrix([.2, .7, end]), [100, 101, 102])[2]
    assert data["returned"] == pytest.approx(back)
    assert data["retained"] == pytest.approx(retained)
    assert data["net"] == pytest.approx(net)
    assert data["top_returns"] == int(end < .5)


def test_lag_and_missingness():
    summary = policy.horizons(matrix([.6, .6, .1, .2]), [0, 1, 7, 8])
    assert summary[8]["n"] == 1 and summary[8]["fraction"] is None
    assert summary[2] == summary[4] == summary[16] == dict(n=0)
    p = matrix([.1, .9]*9)
    for lag in (2, 4, 8, 16):
        r = policy.horizons(p, list(range(len(p))))[lag]
        assert r["n"] == len(p)-lag and r["fraction"] == pytest.approx(1)
        if lag > 2:
            assert r["cross"]["same"] == 0
            assert r["cross"]["opposite"] == pytest.approx(.8)
    drift = policy.horizons(matrix([.1, .2, .8, .9]), [0, 1, 7, 8])[8]["cross"]
    assert drift["same"] == pytest.approx(drift["opposite"])


def test_parity_and_forced():
    p = matrix([.1, .9]*32)
    cfg = dict(domains=[False, True, True], lengths=[2, 2, 1])
    names = [[["test", "left", {}], ["test", "right", {}]]]*2 + [[["test", "forced", {}]]]
    rows = [dict(version=i, raw=dict(values=[[1., 1.]]*3, policies=[[.2, .8], row[0], [1.]]))
            for i, row in enumerate(p)]
    out = policy.describe(rows, cfg, names, "raw", "combat")
    assert out["menus"] == 1 and out["disjoint"] == 32
    assert out["parity"]["half_cosine"] == pytest.approx(1)
    assert out["parity"]["sign_tail_2"] < .01
    assert out["examples"][0]["first"] == pytest.approx(-.8)
    assert policy.describe(rows, cfg, names, "raw", "macro")["mean_tv"] == 0.
    noise = p[::2]-p[1::2]
    noise[::2] *= -1
    assert policy.repeatability(noise)["sign_tail_2"] == 1.


def test_lock_release(tmp_path):
    lock = tmp_path / "lock"
    with pytest.raises(RuntimeError):
        with panel.exclusive(lock):
            with pytest.raises(FileExistsError):
                with panel.exclusive(lock):
                    pytest.fail("double owner")
            raise RuntimeError()
    assert not lock.exists()


def test_capture(tmp_path, monkeypatch):
    def metric(v):
        return dict(version=v-1, sha=str(v), behavior_sha=str(v-2), critic_refresh=dict(mode="local"))

    monkeypatch.setattr(panel, "score", lambda m, rows, train: dict(version=m["version"]+1))
    feed = iter(map(metric, range(3, 20)))
    panel.capture(tmp_path, [], 3, 17, lambda: next(feed), guard=lambda: None)
    assert json.loads(gzip.decompress((tmp_path / "v19.json.gz").read_bytes())) == {"version": 19}
    with pytest.raises(ValueError, match="Missed"):
        panel.capture(tmp_path, [], 3, 17, lambda: metric(4), guard=lambda: None)
    with pytest.raises(TimeoutError):
        panel.capture(tmp_path, [], 3, 17, lambda: metric(3), guard=lambda: None, timeout=0)
    with pytest.raises(FileExistsError):
        panel.save(tmp_path, dict(version=3))


def test_offline_round_trip(tmp_path, monkeypatch):
    """Replay 17 mock receipts through the collector and the consecutive report."""
    manifest = dict(domains=[False, True], lengths=[2, 2], macro="m", combat="c",
                    actor="fixture", ema="ref", first=3, count=17, metrics="metrics-2-a.jsonl")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    metrics = [dict(version=v-1, sha=str(v), behavior_version=v-2, behavior_sha=str(v-2),
                    critic_refresh=dict(mode="local")) for v in range(3, 20)]
    path = tmp_path / manifest["metrics"]
    path.write_text("".join(json.dumps(m)+"\n" for m in metrics))

    def fake_score(m, rows, train):
        x = .8 if m["version"] % 2 else .2
        values = [[0., 0.]]*2
        return dict(version=m["version"]+1, sha=m["sha"], behavior=m["behavior_sha"],
                    raw=dict(values=values, policies=[[x, 1-x]]*2),
                    ema=dict(values=values, policies=[[.5, .5]]*2))

    monkeypatch.setattr(panel, "score", fake_score)
    monkeypatch.setattr(policy, "TRAIN", tmp_path)
    monkeypatch.setattr(policy, "HISTORY", tmp_path)
    monkeypatch.setattr(policy, "labels", lambda: [[["test", "a", {}], ["test", "b", {}]]]*2)
    feed = iter(metrics)
    panel.capture(tmp_path, [], 3, 17, lambda: next(feed), train=tmp_path, guard=lambda: None)
    out = policy.followed(tmp_path, manifest)["consecutive"]
    assert out["raw_combat"]["lags"][16]["fraction"] == pytest.approx(1.)
    assert out["ema_macro"]["lags"][16]["fraction"] is None
    path.write_text(path.read_text().replace('"sha": "3"', '"sha": "wrong"'))
    with pytest.raises(ValueError, match="Receipt"):
        policy.followed(tmp_path, manifest)


@pytest.mark.skipif("REG08_OFFLINE_PANEL" not in os.environ, reason="requires local panel and native fixtures")
def test_replay_collector(tmp_path):
    from pathlib import Path

    def offline():
        panel.check_resources(scoring=False)

    with panel.exclusive():
        offline()
        rows, _ = panel.fixture()
        with next(panel.TRAIN.glob("metrics-21618-*.jsonl")).open() as f:
            metrics = [json.loads(next(f)) for _ in range(14)]
        feed = iter(metrics[-2:])
        panel.capture(tmp_path, rows, 21631, 2, lambda: next(feed), guard=offline)
        for v in (21631, 21632):
            path = tmp_path / f"v{v}.json.gz"
            expected = Path(os.environ["REG08_OFFLINE_PANEL"]) / path.name
            assert path.read_bytes() == expected.read_bytes()
        with pytest.raises(ValueError, match="Unverified"):
            panel.score(dict(metrics[-1], sha="bad"), rows)
