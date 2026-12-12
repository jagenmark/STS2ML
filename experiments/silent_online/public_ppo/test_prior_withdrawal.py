"""CPU checks for gradual removal, pinned rollout metadata and rollback."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import prior_withdrawal as pw


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for stage in pw.STAGES:
        monkeypatch.delenv(f"PUBLIC_WITHDRAW_{stage.upper()}_FROM", raising=False)


def test_two_separate_boundaries(monkeypatch):
    original = dict(schema=13, commit_smith=True)
    expected = original.copy()
    assert not pw.transition(original, expected, 42)
    assert original == expected
    monkeypatch.setenv("PUBLIC_WITHDRAW_POSITION_FROM", "42")
    assert pw.transition(original, expected, 42)
    plan = expected["prior_withdrawal"]
    assert [pw.scales(plan, v) for v in (41, 42, 106, 170, 9999)] == [
        (1, 1), (1, 1), (.5, 1), (0, 1), (0, 1)]
    monkeypatch.delenv("PUBLIC_WITHDRAW_POSITION_FROM")
    resumed = original.copy()
    assert not pw.transition(expected, resumed, 200)
    assert resumed == expected
    monkeypatch.setenv("PUBLIC_WITHDRAW_TYPE_FROM", "425")
    with pytest.raises(ValueError):
        pw.transition(expected, original.copy(), 425)
    monkeypatch.setenv("PUBLIC_WITHDRAW_TYPE_FROM", "426")
    assert pw.transition(expected, resumed, 426)
    assert [pw.scales(resumed["prior_withdrawal"], v) for v in (426, 554, 682, 1194)] == [
        (0, 1), (0, .5), (0, 0), (0, 0)]


@pytest.mark.parametrize("change", [dict(schema=12), dict(no_type_prior=True), dict(host="new"),
                                    dict(pimc_feedback=True), dict(unordered_rewards=True)])
def test_reject_compound_change(monkeypatch, change):
    monkeypatch.setenv("PUBLIC_WITHDRAW_POSITION_FROM", "20")
    with pytest.raises(ValueError):
        pw.transition(dict(schema=13), {"schema": 13, **change}, 20)
    with pytest.raises(ValueError):
        pw.transition(dict(schema=13), dict(schema=13), 21)


def test_binding_and_permutation():
    actions = [SimpleNamespace(kind=k) for k in ("play_card", "use_potion", "end_turn", "select_cards")]
    def row(scales, legal):
        a = np.empty(len(legal), np.float32)
        pw.apply(a, legal, pw.bind(dict(schema=13, action_prior_scales=scales)))
        return a
    assert pw.bind({}) is None
    np.testing.assert_allclose(row((.5, 1), actions), [1.2, -.1575, -1.215, -.0225])
    np.testing.assert_array_equal(row((0, 0), actions), 0)
    np.testing.assert_array_equal(row((0, .5), actions), row((0, .5), actions[::-1])[::-1])
    for bad in ([1, 0], [0, -1], [float("nan"), 1], [1]):
        with pytest.raises(ValueError):
            pw.read(dict(schema=13, action_prior_scales=bad))


def test_published_view_raw_ema_and_manifest(tmp_path, monkeypatch):
    from behavior_weights import publish, read_view
    from ppo_actor import evaluation_weights
    import schema13_model
    from evaluation_protocol import describe
    path = tmp_path / "v106.npz"
    raw = dict(schema=np.array(13), action_prior_scales=np.array([.5, 1], np.float32))
    view = publish(path, raw, dict(ema_steps=np.array(1)))
    monkeypatch.setattr(schema13_model, "load_weights", lambda archive, ema: dict(schema=13))
    assert pw.read(read_view(path, view["sha"], view)) == (.5, 1)
    for mode in ("raw", "ema"):
        assert pw.read(evaluation_weights(path, mode)) == (.5, 1)
        assert describe(path, 13, mode, "seeded", 1, 3000)["policy_options"][pw.KEY] == [.5, 1]


def test_archive_lagged_boundary(tmp_path):
    from pipeline_state import ACTORS, sha
    from ppo_long import archive_prior_boundary
    root = tmp_path / "train"
    root.mkdir()
    (root / "protocol.json").write_text('{"schema":13}')
    (root / "opt-20.pt").write_bytes(b"optimizer")
    pins = {}
    for key, v in (("current", 20), ("previous", 19)):
        path = root / f"v{v:03d}.npz"
        np.savez(path, schema=13, v=v)
        pins[key] = dict(version=v, sha256=sha(path))
    (root / "boundary-20.json").write_text(json.dumps(dict(
        version=20, marks=[20], actors=[{}] * ACTORS, weights=pins)))
    saved = archive_prior_boundary(root, 20)
    assert saved == archive_prior_boundary(root, 20)
    assert sorted(p.name for p in root.iterdir()) == sorted(p.name for p in saved.iterdir())
    (root / "opt-20.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        archive_prior_boundary(root, 20)


def test_native_actor_overlap_and_final_permutation(tmp_path, monkeypatch):
    import os
    if os.getenv("PUBLIC_MODEL_SCHEMA") != "13" or not os.getenv("PUBLIC_SCHEMA13_DLL"):
        pytest.skip("Requires the local Schema 13 CPU environment")
    from audit_schema13 import MAIN, encode
    from check_policy_options import frozen
    import ppo_actor
    from pipeline_state import Rollout
    from ppo_timed import read_rollout_shard
    path = MAIN / "train/v20630.npz"
    if not path.exists():
        pytest.skip("Requires the archived v20630 policy")
    w = ppo_actor.evaluation_weights(path, "ema")
    monkeypatch.setattr(ppo_actor, "HORIZON", 16)
    actor = ppo_actor.Actor(0, tmp_path, tmp_path)
    try:
        for i, values in enumerate((None, (.5, 1.), (0., .5), (0., 0.)), 1):
            if values is not None:
                w[pw.KEY] = np.asarray(values)
            actor.collect(i, w, rollout=Rollout(i, i-1, "test"))
            shard = read_rollout_shard(tmp_path / f"g{i:03d}-actor00.npz")
            assert shard["behavior_version"] == i-1
            assert np.isfinite(shard["logp"]).all()
            assert np.any(shard["p"] != 0) == (i != 4)
            if i == 3:
                assert set(shard["p"]) <= set(np.asarray([0., .6, -.6, -.075], np.float32))
    finally:
        actor.close()
    state, actions = next((s, a) for s, a in frozen() if s["decision"] == "combat_play" and len(a) >= 4)
    board, docs, prior = encode(state, actions)
    pw.apply(prior, actions, pw.bind(w))
    logits = ppo_actor.infer_np(w, [(board, docs, prior), (board, docs[::-1], prior[::-1].copy())])
    np.testing.assert_allclose(logits[0, :len(actions)], logits[1, :len(actions)][::-1], atol=2e-5)
