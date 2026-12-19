"""Private-copy rehearsal invariants without access to a training run."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from schema14_collect import _digest
from schema14_pipeline import _factory, Shape
from schema14_sequence_lane import SequenceLane
from schema14_sequence_migrate import KEY, _extend, _streams
from schema14_sequencing import MARKER


def test_resize_adam_and_frozen_actors():
    vocab = {"<pad>": 0, "x": 1}
    contract = dict(vocab=vocab, private_vocab=())
    with torch.random.fork_rng(devices=[]):
        model = _factory(vocab, 0, Shape(), mode_emb=True, hl_gauss=True)
    names = dict(model.named_parameters())
    index = list(names).index(KEY)
    params = list(range(len(names)))
    moments = {i: dict(step=torch.tensor(5.), exp_avg=torch.ones_like(x), exp_avg_sq=torch.full_like(x, 2.))
               for i, x in enumerate(names.values())}
    data = dict(raw=model.state_dict(), ema=model.state_dict(), behavior=model.actor.state_dict(),
                optimizer_steps=6, optimizer=dict(param_groups=[dict(params=params)], state=moments))
    new = _extend(data, contract, len(vocab) + 32)
    assert new["optimizer"]["state"][index]["step"].item() == 5
    for before, after, key in [
            (data["raw"], new["raw"], KEY), (data["ema"], new["ema"], KEY),
            (data["behavior"], new["behavior"], KEY.removeprefix("actor.")),
            (moments[index], new["optimizer"]["state"][index], "exp_avg"),
            (moments[index], new["optimizer"]["state"][index], "exp_avg_sq")]:
        assert torch.equal(before[key], after[key][:2])
        assert after[key].shape == (34, 256)
        assert not after[key][2:].count_nonzero()
    moments[index]["exp_avg_sq"][0, 0] = -1
    with pytest.raises(ValueError, match="Adam state"):
        _extend(data, contract, 34)
    del moments[index]
    with pytest.raises(ValueError, match="Adam layout"):
        _extend(data, contract, 34)


def test_one_restore_only_and_checksums():
    c = dict(lanes=2, seed=3, vocab={"old": 0}, private_vocab=())
    t = dict(version=90, manifest="old", streams={})
    for i in range(2):
        r = dict(lane=i, seed=3+i, manifest="old", vocab_hash=_digest(c["vocab"]),
                 capture_private=True, private_hash=_digest(()), last_version=88,
                 active={"menu": "original"} if i else None, practice={"queue": [1]})
        t["streams"][i] = dict(r, sha256=_digest(r))
    original = deepcopy(t)
    rows = _streams(t, c, "new", {"old": 0, "more": 1})
    assert t == original
    assert "source_menu" not in rows[0] and rows[1]["source_menu"] == "arch14"
    assert rows[1]["active"] == {"menu": "original"}
    for row in rows.values():
        assert row.pop("sha256") == _digest(row)
    t["streams"][0]["practice"]["queue"].append(2)
    with pytest.raises(ValueError, match="source stream"):
        _streams(t, c, "new", {})


def test_dense_reduction_keeps_old_order_and_gradients():
    old = {"<pad>": 0, **{str(i): i for i in range(1, 41)}}
    shape = Shape(width=16, heads=2, layers=1, ffn=32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(314)
        a = _factory(old, 0, shape).actor.trunk
        b = _factory(dict(old, **{MARKER: 41}), 0, shape).actor.trunk
        with torch.no_grad():
            b.feature.weight[:41].copy_(a.feature.weight)
            b.feature.weight[41].zero_()
    ids = torch.arange(1, 41).reshape(2, 20)
    ids[1, 10:] = 0
    enlarged = torch.cat((ids[:, :3], torch.full((2, 7), 41), ids[:, 3:]), 1)
    actual = b._embed(enlarged, torch.ones_like(enlarged))
    assert torch.equal(a._embed(ids, torch.ones_like(ids)), actual)
    actual.sum().backward()
    assert (b.feature.weight.grad[41] == 14).all()


def test_sidecar_is_bound_to_the_current_state():
    env = SequenceLane(SimpleNamespace())
    reply = dict(decision="combat_play", hand=[dict(id="CARD.BURST", sequence={"play_count": 1})])
    first = env._decision(reply)
    assert "sequence" not in first["hand"][0]
    assert env.sequence_state(first) == reply
    env._decision(reply)
    with pytest.raises(ValueError, match="Stale"):
        env.sequence_state(first)
    other = env._decision(dict(decision="card_reward"))
    assert env.sequence_state(other) is other


def test_nested_prompt_preserves_the_original_command_transcript():
    from schema14_env import Lane

    choice = dict(index=0, id="CARD.BURST")
    raw = dict(decision="card_select", in_combat=True, min_select=1, max_select=1,
               cards=[choice], combat_state=dict(decision="combat_play", hand=[choice]))
    preview = deepcopy(raw)
    preview["combat_state"]["hand"] = [dict(choice, sequence=dict(play_count=1))]
    old = Lane(SimpleNamespace(reset=lambda seed: raw))
    new = SequenceLane(SimpleNamespace(reset=lambda seed: preview))
    before = old.reset("SEQUENCING")
    after = new.reset("SEQUENCING")
    assert before == after and new.sequence_state(after.state) == before.state
    assert old.snapshot() == new.snapshot()
    assert "sequence" in preview["combat_state"]["hand"][0]


def test_detach_reuses_unmodified_cards_and_keeps_caller_isolated():
    from schema14_sequence_lane import _detach_hand

    plain = dict(id="CARD.STRIKE")
    target = dict(target_index=0, play_count=2)
    played = dict(id="CARD.EXPOSE", sequence=dict(target_plays=[target]))
    hand = [plain, played]
    state = dict(decision="combat_play", hand=hand)
    preview = _detach_hand(state)
    assert preview is hand and preview[1]["sequence"]["target_plays"][0] is target
    assert state["hand"][0] is plain
    assert state["hand"][1] == dict(id="CARD.EXPOSE")
    clean = state["hand"]
    assert _detach_hand(state) is None and state["hand"] is clean

    lane = SequenceLane(SimpleNamespace())
    first = lane._decision(dict(decision="combat_play", hand=hand))
    target["play_count"] = 3
    assert lane.sequence_state(first)["hand"][1]["sequence"]["target_plays"][0]["play_count"] == 2
    assert first["hand"] == clean
    lane._decision(dict(decision="combat_play", hand=[plain]))
    assert "sequence" not in first["hand"][1]


def test_deployed_lane_requires_matching_bundle(tmp_path, monkeypatch):
    from schema14_cpu import ART
    from schema14_sequence_bundle import NAME

    monkeypatch.setattr(SequenceLane, "fast18b", staticmethod(lambda folder, **kw: kw))
    assert SequenceLane.deployed(tmp_path) == dict(combat_v2=True, save_bundle=ART / NAME, desktop=False)
    with pytest.raises(ValueError, match="matching"):
        SequenceLane.deployed(tmp_path, save_bundle=ART / "perf06-map-sync1")
    with pytest.raises(ValueError, match="matching"):
        SequenceLane.deployed(tmp_path, combat_v2=False)


def test_pinned_adapter_rejects_replaced_host_and_extra_dependencies(tmp_path, monkeypatch):
    import schema14_sequence_bundle as seq

    folder = tmp_path / seq.NAME
    folder.mkdir()
    host = folder / "Sts2Headless.dll"
    host.write_bytes(b"host")
    (folder / "sequence.json").write_text("{}")
    monkeypatch.setattr(seq, "SIGNATURE", seq.fingerprint(folder))
    monkeypatch.setattr(seq, "_inputs", lambda: {})
    assert seq.verify(folder) == folder / "host" / seq.bundle.BINARY
    host.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unverified"):
        seq.verify(folder)
    host.write_bytes(b"host")
    (folder / "extra.dll").write_bytes(b"additional")
    with pytest.raises(ValueError, match="Unverified"):
        seq.verify(folder)


def test_sequencing_manifest_routes_without_changing_old_checkpoints(tmp_path):
    import json
    from schema14_main import (COMBAT_V2, ROUTES, MODE_DLL, MODE_MANIFEST, SEQUENCE_MANIFEST, CURSE_MANIFEST,
                               actor_dll, checkpoint_plan, published_contract)
    from schema14_training import Plan

    assert MODE_MANIFEST != SEQUENCE_MANIFEST
    for manifest in (MODE_MANIFEST, SEQUENCE_MANIFEST, CURSE_MANIFEST):
        assert manifest in COMBAT_V2 and manifest in ROUTES
        assert actor_dll(manifest) == MODE_DLL
        plan = checkpoint_plan(Plan(), manifest, 29120)
        assert plan.effective_rows == 8192 and plan.half_life == 40_000_000
        (tmp_path / "protocol.json").write_text(json.dumps(dict(schema=14, manifest=manifest)))
        assert published_contract(tmp_path, dict(manifest=manifest)) == manifest
    with pytest.raises(ValueError, match="identity"):
        published_contract(tmp_path, dict(manifest=MODE_MANIFEST))
