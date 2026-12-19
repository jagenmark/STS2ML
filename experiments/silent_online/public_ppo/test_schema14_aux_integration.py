"""Small CPU updates exercising auxiliary learning, migration and restart together."""
from dataclasses import replace
from functools import partial
import hashlib
import json
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from schema14_ema_archive import load_ema, save_ema
from schema14_heads import PublicPolicy
from schema14_learner import Decision, Learner
from schema14_model import PublicTrunk
from schema14_packed import Encoder, compact
from schema14_shard import FlatBatch, decode_flat, encode
from schema14_tensor import build_vocab, collate_public
from schema14_training import Plan, ScratchTraining
from schema14_value import ValueBranch
from test_schema14_learner import observation
from test_schema14_training import assert_identical


def _rows(version=0):
    """Two decision modes, ragged public inputs, different chosen action indices."""
    rows = []
    labels = np.zeros((24, 12), dtype=np.float32)
    for i in range(len(labels)):
        trajectory, step = divmod(i, 4)
        mode = trajectory % 2
        macro = step == 0 and mode == 1
        obs = observation(step, macro, future=(1 + trajectory % 3,))
        public = dict(obs.public, mode=mode, records=obs.public["records"] * (1 + i % 3))
        obs = replace(obs, trajectory=trajectory, public=public)
        action = i % len(obs.actions["bindings"])
        rows.append(Decision(obs, action, version, -1., (i % 5 - 2) / 8, terminal=step == 3))
        if not macro:
            # Boss one at steps 1-2, boss two at step 3. Only survivors have a fight HP label.
            survived = int(step < 3 or trajectory % 2)
            labels[i, :10] = (1, survived, survived, survived * .25,
                              1, 2 - survived, 1, .125, 0, 0)
            if step in (1, 2):
                labels[i, 10:] = (1, 1 + trajectory % 2)
    return rows, labels


def _factory():
    vocab = build_vocab([(r.observation.public, r.observation.actions) for r in _rows()[0]])
    return Learner(partial(collate_public, vocab=vocab),
                   PublicTrunk(len(vocab), width=8, layers=1, heads=2, ffn=16, mode_emb=True),
                   PublicPolicy(8), ValueBranch(5, 2, width=8, hl_gauss=True))


def _run(micro=3, **kwargs):
    return ScratchTraining(_factory, seed=13, manifest="aux-integration", **kwargs,
                           plan=Plan(initial_rows=24, effective_rows=8, micro_rows=micro, half_life=24))


def _flatten(rows, vocab):
    encoder = Encoder(vocab)
    packed = []
    for row in rows:
        obs = row.observation
        packed.append(replace(row, observation=compact(obs, encoder(obs.public, obs.actions))))
    version = rows[0].behavior_version
    packet = encode(packed, dict(lane=0, last_version=version, manifest="aux-integration"))
    shard, _ = decode_flat(packet, 0, version, "aux-integration")
    return FlatBatch([shard])


def test_legacy_default_and_explicit_off_are_identical_and_upgrade_preserves_adam():
    default, off = _run(), _run(aux234=False)
    rows, labels = _rows()
    assert default.update(rows) == off.update(rows)
    state = default.checkpoint()
    assert "aux234" not in state
    assert_identical(state, off.checkpoint())
    rng = torch.get_rng_state()
    upgraded = ScratchTraining.resume(_factory, state, manifest=default.manifest, aux234=True)
    assert upgraded.aux234 and not default.aux234
    after = upgraded.checkpoint()
    assert_identical(torch.get_rng_state(), rng)
    for key in ("rng", "behavior", "behavior_version", "version", "streams", "queues"):
        assert_identical(after[key], state[key])
    for key in ("raw", "ema"):
        assert_identical({k: after[key][k] for k in state[key]}, state[key])
    assert_identical(after["optimizer"]["state"], state["optimizer"]["state"])
    for k, old in default.learner.named_parameters():
        new = upgraded.learner.get_parameter(k)
        assert_identical(upgraded.optimizer.state.get(new), default.optimizer.state.get(old))
    assert "aux234" in after
    assert set(upgraded.behavior) == set(default.learner.actor.state_dict())
    assert_identical(state, default.checkpoint())
    with pytest.raises(ValueError):
        ScratchTraining.resume(_factory, after, manifest=default.manifest)
    with pytest.raises(ValueError):
        upgraded.update(rows)
    with pytest.raises(ValueError):
        default.update(rows, aux_targets=labels)


def test_adaptive_flat_update_checkpoint_restores_mid_probe_block(tmp_path):
    run = _run(micro=1, aux234=True)
    before = run.checkpoint()
    rows, labels = _rows()
    first = run.update(_flatten(rows, run.learner.vocab), aux_targets=labels)
    assert first["optimizer_steps"] == 6 and first["aux234"]["aux_microbatches"] == 48
    assert max(first["grad_norm_before_clip"]["aux_heads"]) > 0
    assert run.behavior.keys() == run.learner.actor.state_dict().keys()
    assert_identical(run.behavior, before["behavior"])
    for name, param in run.learner.aux_heads.named_parameters():
        key = "aux_heads." + name
        assert param in run.optimizer.state
        assert not torch.equal(before["raw"][key], param)
        torch.testing.assert_close(run.ema[key], (before["raw"][key] + param) / 2)
    path = tmp_path / "aux.pt"
    torch.save(run.checkpoint(), path)
    state = torch.load(path, weights_only=True, map_location="cpu")
    resumed = ScratchTraining.resume(_factory, state, manifest=run.manifest, aux234=True)
    assert_identical(resumed.checkpoint(), run.checkpoint())
    # Two 48-microbatch updates must sample exactly three complete 32-blocks.
    second = run.update(_flatten(rows, run.learner.vocab), aux_targets=labels)
    replayed = resumed.update(_flatten(rows, run.learner.vocab), aux_targets=labels)
    assert_identical(replayed, second)
    assert_identical(resumed.checkpoint(), run.checkpoint())
    a, b = first["aux234"], second["aux234"]
    json.dumps([a, b], allow_nan=False)
    assert a["aux_grad_samples"] + b["aux_grad_samples"] == 3
    assert a["counts"] == {"full": [9, 9, 9, 9, 0, 6], "practice": [12, 9, 12, 12, 0, 6]}
    assert any(a[f"aux_{i}_next_weight"] != a[f"aux_{i}_weight"] for i in (2, 3, 4))
    for report, total in ((a, first["loss"]), (b, second["loss"])):
        losses = report["loss"]
        recovered = losses["ppo"] + sum(report[f"aux_{i}_weight"] * losses[name]
                                        for i, name in enumerate(("fight", "short", "boss"), 2))
        assert recovered == pytest.approx(total, abs=1e-6)
    for task in (2, 3, 4):
        assert a[f"aux_{task}_next_weight"] == b[f"aux_{task}_weight"]


def test_mixed_masks_survive_shuffling_flat_sorting_and_uneven_accumulation():
    rows, labels = _rows()
    whole, uneven = _run(8, aux234=True), _run(3, aux234=True)
    reference = whole.update(rows, aux_targets=labels)
    result = uneven.update(_flatten(rows, uneven.learner.vocab), aux_targets=labels)
    assert result["loss"] == pytest.approx(reference["loss"], abs=5e-6)
    assert result["peak_grad_norm"] == pytest.approx(reference["peak_grad_norm"], abs=5e-6)
    torch.testing.assert_close(whole.learner.state_dict(), uneven.learner.state_dict(), atol=5e-6, rtol=5e-5)
    assert_identical(whole.rng.get_state(), uneven.rng.get_state())


def test_no_observed_labels_preserve_ppo_update_and_weights():
    control, enabled = _run(micro=1), _run(micro=1, aux234=True)
    rows, labels = _rows()
    labels.fill(0)
    expected = control.update(rows)
    actual = enabled.update(rows, aux_targets=labels)
    assert actual["loss"] == expected["loss"]
    for k, v in control.learner.state_dict().items():
        torch.testing.assert_close(enabled.learner.state_dict()[k], v)
    detail = actual["aux234"]
    assert detail["aux_grad_samples"] > 0
    for task in (2, 3, 4):
        assert detail[f"aux_{task}_grad_samples"] == 0
        assert detail[f"aux_{task}_weight"] == detail[f"aux_{task}_next_weight"]


def test_absent_boss_outcomes_pause_existing_boss_adam_state():
    run = _run(aux234=(3, 4))
    rows, labels = _rows()
    heads = run.learner.aux_heads
    first = run.update(rows, aux_targets=labels)
    assert first["aux234"]["enabled"] == [3, 4]
    assert all(p not in run.optimizer.state for p in heads.fight.parameters())
    initial = run.checkpoint()
    with pytest.raises(ValueError):
        ScratchTraining.resume(_factory, initial, manifest=run.manifest, aux234=True)
    restored = ScratchTraining.resume(_factory, initial, manifest=run.manifest, aux234=(3, 4))
    labels[:, 10:] = 0
    second = restored.update(rows, aux_targets=labels)
    assert second["aux234"]["loss"]["boss"] == 0
    resume_heads = restored.learner.aux_heads
    assert_identical(resume_heads.boss.state_dict(), heads.boss.state_dict())
    for param, old in zip(resume_heads.boss.parameters(), heads.boss.parameters(), strict=True):
        assert_identical(restored.optimizer.state[param], run.optimizer.state[old])
    assert not torch.equal(resume_heads.short[0].weight, heads.short[0].weight)


def test_failed_prepass_preserves_probe_schedule_and_checkpoint():
    run = _run(aux234=True)
    rows, labels = _rows()
    state = run.checkpoint()
    rows[-1] = replace(rows[-1], behavior_version=1)
    with pytest.raises(ValueError, match="behavior version"):
        run.update(rows, aux_targets=labels)
    assert_identical(run.checkpoint(), state)


def test_exported_ema_is_strictly_loadable_by_legacy_learner(tmp_path):
    contract = dict(vocab=_factory().vocab)
    manifest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    run = ScratchTraining(_factory, seed=13, manifest=manifest, aux234=True,
                          plan=Plan(initial_rows=24, effective_rows=8, micro_rows=3, half_life=24))
    rows, labels = _rows()
    run.update(rows, aux_targets=labels)
    state = run.checkpoint()
    report = dict(checkpoint="v1", weights="ema", games=192, schema=14, decisions=24,
                  half_life=24, manifest=manifest, timestamp=time.time())
    from schema14_eval import archive_snapshot
    archive = archive_snapshot(state)
    assert "aux234" in archive and "optimizer" not in archive
    exported = load_ema(save_ema(tmp_path, contract, archive, report))["training"]
    assert "aux234" not in exported
    plain = _factory()
    plain.load_state_dict(exported["ema"], strict=True)
    for k, v in plain.state_dict().items():
        assert_identical(v, state["ema"][k])
    assert_identical(state, run.checkpoint())


def test_pinned_bf16_behavior_has_identical_logits_and_sampled_actions():
    from schema14_native import BF16_DLL, checked_bf16
    from schema14_pipeline import _factory as build, Shape
    from schema14_collect import Collector, FrozenBehavior
    from test_schema14_aux_wire import _Fight, _vocab
    from schema14_packed import Encoder

    dll = checked_bf16() if BF16_DLL.is_file() else None
    if not dll:
        pytest.skip("Requires the pinned ABI 6 CPU actor")
    vocab = _vocab()
    factory = partial(build, vocab, 0, Shape(), True, hl_gauss=True)
    opts = dict(seed=141, manifest="aux-bf16")
    base = ScratchTraining(factory, **opts)
    upgraded = ScratchTraining.resume(factory, base.checkpoint(), manifest=base.manifest, aux234=True)
    checked = []
    for run in (base, upgraded):
        behavior = FrozenBehavior.from_training(dll, run)
        source = Collector(_Fight(), lane=0, seed=3, vocab=vocab, manifest=base.manifest,
                           aux234=run.aux234)
        logits = []
        encode = behavior.actor.encode_and_score

        def record(encoder, public, menu):
            batch, scores = encode(encoder, public, menu)
            logits.append(scores.tobytes())
            return batch, scores

        behavior.actor.encode_and_score = record
        obs = source.collect(16, behavior, encoder=Encoder(vocab))
        assert len(logits) == 16
        checked.append(([(r.action, r.behavior_logp, r.reward) for r in obs], logits, source.checkpoint()))
    assert checked[0] == checked[1]


def test_private_combined_upgrade_checks_old_state_before_publication():
    from types import SimpleNamespace
    from schema14_sequence_aux import add_forecasts
    run = _run()
    rows, _ = _rows()
    run.update(rows)
    state = run.checkpoint()
    saved = add_forecasts(SimpleNamespace(run=run), state)
    assert saved["aux234"]["enabled"] == (2, 3, 4)
    restored = ScratchTraining.resume(_factory, saved, manifest=run.manifest, aux234=True)
    assert_identical(saved, restored.checkpoint())
    with pytest.raises(ValueError, match="Already upgraded"):
        add_forecasts(SimpleNamespace(run=run), saved)
