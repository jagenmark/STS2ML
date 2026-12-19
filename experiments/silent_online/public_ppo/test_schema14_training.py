"""Short single-process CPU updates on synthetic encoded menus, no game host."""

from copy import deepcopy
from dataclasses import replace
from functools import partial

import pytest

torch = pytest.importorskip("torch")
from schema14_training import Plan, ScratchTraining
from test_schema14_learner import example_rows, factory


def assert_identical(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_identical(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        for a, b in zip(actual, expected, strict=True):
            assert_identical(a, b)
    else:
        assert actual == expected


def scratch(micro=3):
    plan = Plan(initial_rows=8, effective_rows=4, micro_rows=micro, half_life=8,
                combat_lambda=.6, macro_lambda=.9)
    return ScratchTraining(factory, seed=14, manifest="tiny", plan=plan)


@torch.no_grad()
def collect(run):
    """Reconstruct the actor from its public checkpoint for actual behavior logps."""
    model = deepcopy(run.learner)
    model.actor.load_state_dict(run.behavior)
    rows = []
    count, _, _ = run.plan.schedule(run.stage)
    for k in range(count // 4):
        for row in example_rows():
            obs = replace(row.observation, trajectory=k)
            cut = replace(row.cut_successor, trajectory=k) if row.cut_successor else None
            menus, _, _ = model([obs])
            logp = menus[0].log_softmax(0)[row.action].item()
            rows.append(replace(row, observation=obs, cut_successor=cut,
                                behavior_version=run.behavior_version, behavior_logp=logp))
    return rows


def test_update_probes_are_read_only(monkeypatch):
    from schema14_update_stats import UpdateStats
    import math
    run = scratch()
    control = scratch()
    rows = collect(run)
    before = run.checkpoint()["raw"]
    stats = run.update(rows)
    assert stats["practice_combat_choices"] == 0
    assert stats["practice_combat_start_kl"] is None
    assert stats["full_combat_clip"] == stats["combat_clip"]
    for i, total in enumerate(stats["grad_norm_steps"]):
        norms = stats["grad_norm_before_clip"]
        assert math.hypot(*(v[i] for v in norms.values())) == pytest.approx(total)
    for k, p in run.learner.named_parameters():
        ratio = stats["relative_update"][k]
        if before[k].norm():
            assert ratio == pytest.approx(float((p.detach() - before[k]).norm() / before[k].norm()))
        else:
            assert ratio is None
    monkeypatch.setattr(UpdateStats, "before_clip", lambda self: None)
    monkeypatch.setattr(UpdateStats, "finish", lambda self: {})
    assert "relative_update" not in control.update(rows, low_memory=True)
    assert_identical(run.checkpoint(), control.checkpoint())


def test_split_diagnostics_exclude_forced_choices_and_macro():
    from schema14_training import _diagnostics
    vals = torch.tensor([1., 3., 6., 9.])
    batch = dict(macro=torch.tensor([False, False, False, True]),
                 choice=torch.tensor([True, True, False, True]),
                 clip=vals > 2, entropy=vals, behavior_kl=vals, start_kl=vals, value_drift=vals)
    stats = _diagnostics([batch, batch], torch.tensor([False, True, True, False] * 2))
    assert stats["practice_combat_choices"] == stats["full_combat_choices"] == 1
    assert stats["practice_combat_clip"] == 1 and stats["full_combat_clip"] == 0
    assert stats["practice_combat_start_kl"] == 3 and stats["full_combat_behavior_kl"] == 1
    assert stats["combat_start_kl"] == 2 and stats["macro_start_kl"] == 9


def test_scratch_schedule():
    plan = Plan()
    assert [plan.schedule(i) for i in range(3)] == [
        (24_576, 2e-4, 12), (49_152, 1e-4, 24), (98_304, 5e-5, 48)]
    assert plan.half_life == 10_000_000
    assert Plan(initial_rate=3e-4, effective_rows=8192).schedule(0) == (24_576, 3e-4, 6)
    with pytest.raises(ValueError):
        plan.schedule(3)


def test_prepass_then_accumulate_clip_once_and_smooth_once(monkeypatch):
    run = scratch()
    assert not run.optimizer.state
    before = run.checkpoint()
    assert all(name.startswith(("trunk.", "policy.")) for name in run.behavior)
    calls = []
    clip = torch.nn.utils.clip_grad_norm_

    def record(*args, **kwargs):
        calls.append(args[1])
        return clip(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", record)
    metrics = run.update(collect(run))
    assert calls == [0.5] * 4
    assert run.learner.actor.trunk.passes == [(False, 3)] * 3 + [(False, 1)] + [
        (True, 3), (True, 1)] * 4
    assert metrics["optimizer_steps"] == 4 and metrics["clipped_steps"] > 0
    assert metrics["policy_lag"] == 0 and metrics["ema_decay"] == .5
    assert metrics["macro_choices"] == metrics["combat_choices"] == 4
    torch.testing.assert_close(run.behavior, before["behavior"], atol=0, rtol=0)
    assert run.learner.actor.trunk.scale.item() != 1
    for key, current in run.learner.state_dict().items():
        torch.testing.assert_close(run.ema[key], (before["raw"][key] + current) * .5)


def test_uneven_accumulation_matches_whole_effective_minibatch():
    a, b = scratch(), scratch(micro=4)
    rows = collect(a)
    a.update(rows)
    b.update(rows)
    torch.testing.assert_close(a.learner.state_dict(), b.learner.state_dict(), atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(a.optimizer.state_dict(), b.optimizer.state_dict(), atol=1e-7, rtol=1e-5)


def test_lag_and_bit_exact_next_collection_after_disk_reload(tmp_path):
    run = scratch()
    run.update(collect(run))
    run.advance_stage()
    result = run.update(collect(run))
    assert result["rate"] == 1e-4 and result["policy_lag"] == 1
    assert result["ema_decay"] == .25 and result["decisions"] == 24
    run.streams[0] = {"trajectory": 8, "position": 2}
    path = tmp_path / "scratch.pt"
    torch.save(run.checkpoint(), path)
    rows = collect(run)
    expected = run.update(rows)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    restored = ScratchTraining.resume(factory, saved, manifest="tiny")
    assert restored.version == 2 and restored.behavior_version == 1
    assert restored.plan == run.plan and restored.decisions == 24
    assert restored.optimizer.param_groups[0]["lr"] == 1e-4
    assert collect(restored) == rows
    assert restored.update(rows) == expected
    assert_identical(restored.checkpoint(), run.checkpoint())


def test_invalid_checkpoint_and_collection():
    run = scratch()
    state = run.checkpoint()
    for change in (dict(schema=13), dict(manifest="stale"), dict(rate=5e-5),
                   dict(behavior_version=1), dict(optimizer_steps=1)):
        with pytest.raises(ValueError):
            ScratchTraining.resume(factory, state | change, manifest="tiny")
    with pytest.raises(ValueError, match="Collection size"):
        run.update(collect(run)[:-1])
    rows = collect(run)
    rows[0] = replace(rows[0], behavior_logp=-1000.0)
    with pytest.raises(ValueError, match="Nonfinite"):
        run.update(rows)
    with pytest.raises(RuntimeError, match="partial"):
        run.checkpoint()


def test_small_public_transformer_and_value_branch():
    """Keep the 12-step schedule on 24 rows with real attention and value heads."""
    from schema14_heads import PublicPolicy
    from schema14_learner import Learner
    from schema14_model import PublicTrunk
    from schema14_tensor import build_vocab, collate_public
    from schema14_value import ValueBranch

    vocab = build_vocab([(r.observation.public, r.observation.actions) for r in example_rows()])

    def integrated():
        return Learner(partial(collate_public, vocab=vocab),
                       PublicTrunk(len(vocab), width=8, layers=1, heads=2, ffn=16),
                       PublicPolicy(8), ValueBranch(16, 2, width=8))

    run = ScratchTraining(integrated, seed=14, manifest="small-transformer",
                          plan=Plan(initial_rows=24, effective_rows=4, micro_rows=2))
    before = run.checkpoint()
    metrics = run.update(collect(run))
    assert metrics["optimizer_steps"] == 12
    current = run.learner.state_dict()
    for key in ("actor.trunk.blocks.0.qkv.weight", "actor.policy.cand_mlp_m.0.weight",
                "actor.policy.cand_mlp.0.weight", "critic.continuation_mlp.0.weight",
                "critic.value_mlp.0.weight", "critic.value_mlp_m.0.weight"):
        assert not torch.equal(current[key], before["raw"][key]), key
    restored = ScratchTraining.resume(integrated, run.checkpoint(), manifest=run.manifest)
    rows = collect(run)
    assert run.update(rows) == restored.update(rows)
    assert_identical(run.checkpoint(), restored.checkpoint())


def test_cpu_default_and_auto_fallback_without_accelerator(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected accelerator access")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    run = scratch()
    assert run.device == torch.device("cpu")
    assert all(weight.device.type == "cpu" and weight.data_ptr() !=
               run.learner.actor.state_dict()[key].data_ptr() for key, weight in run.behavior.items())
    with pytest.raises(ValueError, match="Expected cpu"):
        ScratchTraining(factory, seed=3, manifest="tiny", device="meta")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    restored = ScratchTraining.resume(factory, run.checkpoint(), manifest="tiny", device="auto")
    assert restored.device == run.device
    result = restored.update(collect(restored))
    assert result["device"] == "cpu"


def test_resume_can_reduce_microbatch_but_keeps_effective_rows_and_rng():
    run = scratch()
    run.update(collect(run))
    state = run.checkpoint()
    smaller = ScratchTraining.resume(factory, state, manifest="tiny", micro_rows=1)
    rows = collect(run)
    normal = run.update(rows)
    actual = smaller.update(rows)
    assert actual["micro_rows"] == 1
    for key in ("optimizer_steps", "effective_rows", "ema_decay", "rate"):
        assert actual[key] == normal[key]
    assert_identical(smaller.rng.get_state(), run.rng.get_state())
    torch.testing.assert_close(smaller.learner.state_dict(), run.learner.state_dict(),
                               atol=2e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="minibatch"):
        ScratchTraining.resume(factory, state, manifest="tiny", micro_rows=5)


def test_checkpoint_binds_frozen_vocabulary_and_manifest():
    from schema14_tensor import build_vocab, collate_public

    vocab = build_vocab([(r.observation.public, r.observation.actions) for r in example_rows()])

    def with_vocab(vocabulary):
        def build():
            model = factory()
            return type(model)(partial(collate_public, vocab=vocabulary), model.actor.trunk,
                               model.actor.policy, model.critic)
        return build

    run = ScratchTraining(with_vocab(vocab), seed=12, manifest="archive")
    state = run.checkpoint()
    assert state["vocab"] == vocab
    a, b = list(vocab)[1:3]
    vocab[a], vocab[b] = vocab[b], vocab[a]
    assert run.checkpoint()["vocab"] == state["vocab"] != vocab
    with pytest.raises(ValueError, match="vocabulary"):
        ScratchTraining.resume(with_vocab(vocab), state, manifest="archive")
    with pytest.raises(ValueError, match="vocabulary digest"):
        ScratchTraining.resume(with_vocab(vocab), state | {"vocab": vocab}, manifest="archive")
    restored = ScratchTraining.resume(with_vocab(state["vocab"]), state, manifest="archive")
    state["vocab"].clear()
    assert restored.checkpoint()["vocab"] == run.checkpoint()["vocab"]
    restored.learner.vocab.clear()
    with pytest.raises(ValueError, match="vocabulary"):
        restored.checkpoint()


def test_device_probe_on_cpu():
    from schema14_device import probe

    result = probe("cpu")
    assert result["device"] == "cpu" and result["optimizer_steps"] == 2
    assert result["peak_allocated_bytes"] is None


def test_desktop_target_memory_budget(monkeypatch):
    from schema14_training import target_batch_size
    monkeypatch.delenv("STS2_S14_LOW_MEMORY", raising=False)
    assert target_batch_size(256, True, "cuda") == 1024
    monkeypatch.setenv("STS2_S14_LOW_MEMORY", "1")
    assert target_batch_size(256, True, "cuda") == 256
    assert target_batch_size(256, False, "cpu") == 256

def test_extreme_start_kl_is_finite_without_changing_training(tmp_path):
    import math
    from schema14_main import append
    from schema14_training import _diagnostics

    drift = torch.tensor([1000., 100., 0.001, -1.])
    assert not torch.isfinite((-drift).exp() * (drift.expm1() - drift)).all()
    mask = torch.ones_like(drift, dtype=torch.bool)
    batch = dict(macro=mask, choice=mask, entropy=drift.abs(), clip=~mask,
                 kl_delta=torch.zeros_like(drift), kl_drift=drift, kl_log_weight=-drift,
                 value_drift=drift.abs())
    stats = _diagnostics([batch], ~mask)
    expected = sum(1 - math.exp(-x) * (1+x) for x in drift.tolist()) / 4
    assert stats["macro_start_kl"] == pytest.approx(expected, abs=1e-12)
    assert stats["kl_large_drift_rows_both_epochs"] == 2
    path = tmp_path / "metrics.jsonl"
    with pytest.raises(ValueError, match=r"row.aux.loss\[0\]=nan"):
        append(path, [dict(aux=dict(loss=[math.nan]))])
    assert not path.read_bytes()
