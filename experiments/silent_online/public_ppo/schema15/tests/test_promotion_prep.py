"""CPU verification for S15 promotion prep: credit math, milestones, real PromotedLearner.step, and full checkpoint lifecycle."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[5]
PUBLIC_PPO = ROOT / "experiments/silent_online/public_ppo"
if str(PUBLIC_PPO) not in sys.path:
    sys.path.insert(0, str(PUBLIC_PPO))

from schema14_credit import split_advantages  # noqa: E402
from schema14_curriculum import Bank as PracticeBank  # noqa: E402
from schema15.macro_credit import (  # noqa: E402
    DEFAULT_MACRO_CRITIC_LAMBDA,
    decoupled_targets,
)
from schema15.manifest import execution_fingerprint, manifest_hash  # noqa: E402
from schema15.milestone_aux import (  # noqa: E402
    DelayedMilestoneBuffer,
    ExtendedAuxController,
    TOTAL_BUDGET,
    attach_milestone_head,
    clear_unlabeled_milestone_grads,
    extract_milestones,
    milestone_aux_only_loss,
    milestone_scale,
    milestone_targets_row,
)
from schema15.model import AuxController, Model, SHAPES  # noqa: E402
from schema15.native_actor import DLL  # noqa: E402
from schema15.normuon import Hybrid  # noqa: E402
from schema15.overlap_runner import (  # noqa: E402
    bundle,
    digest,
    state_fingerprint,
    training_sources,
    write_json,
)
from schema15.packed_batch import collate  # noqa: E402
from schema15.packed_learner import ppo_loss, target_pass, targets as baseline_targets  # noqa: E402
from schema15.packed_model import PackedSchema15Model  # noqa: E402
from schema15.promotion import (  # noqa: E402
    PROMOTION_FORMAT,
    PhaseConfig,
    PromotedLearner,
    ema_shadow,
    migrate_checkpoint,
    publish_promoted,
    restore_promoted,
)
from schema15.tests.fixtures import event, fight, view  # noqa: E402


def _synthetic_trajectory(n_macro=40, combat_per_macro=2, terminal_reward=4.0):
    rewards, macro_flags = [], []
    for m in range(n_macro):
        rewards.append(0.02 if m % 3 == 0 else 0.0)
        macro_flags.append(True)
        for c in range(combat_per_macro):
            is_last = m == n_macro - 1 and c == combat_per_macro - 1
            rewards.append(terminal_reward if is_last else 0.0)
            macro_flags.append(False)
    n = len(rewards)
    rewards = np.array(rewards, dtype=np.float32)
    macro = np.array(macro_flags, dtype=bool)
    terminal = np.zeros(n, dtype=bool)
    terminal[-1] = True
    cuts = terminal.copy()
    successor = np.arange(1, n + 1, dtype=np.int64)
    successor[-1] = n - 1
    rng = np.random.default_rng(15)
    v = np.full(n, 0.5, dtype=np.float32) + rng.normal(0.0, 0.05, size=n).astype(np.float32)
    c = v.copy()
    start_logp = np.full(n, -0.7, dtype=np.float32)
    predictions = torch.from_numpy(np.stack((start_logp, v, c), axis=1))
    behavior = torch.full((n,), -0.72, dtype=torch.float32)
    return predictions, behavior, rewards, terminal, cuts, macro, successor


def _real_packed_microbatch(model, *, rows=None):
    """Build a real PackedBatch from schema15 fixtures + target_pass + decoupled_targets."""
    decisions = rows if rows is not None else [view(fight(), calculate=True), view(event())]
    n = len(decisions)
    choices = torch.tensor([0 if d.macro is False else min(1, len(d.menu) - 1) for d in decisions], dtype=torch.long)
    aux = torch.zeros(n, 12, dtype=torch.float32)
    aux[0, :4] = torch.tensor([1.0, 1.0, 1.0, 0.1])  # valid fight aux on combat row
    priv = (torch.ones(n, 4, dtype=torch.long), torch.ones(n, 4, dtype=torch.long))
    base_batch = collate(decisions, choices=choices, aux=aux, private=priv)
    preds = target_pass(model, base_batch)
    beh = preds[:, 0].clone()
    rewards = np.array([0.05] * (n - 1) + [4.0], dtype=np.float32)
    terminal = np.array([False] * (n - 1) + [True], dtype=bool)
    cuts = terminal.copy()
    succ = np.arange(1, n + 1, dtype=np.int64)
    succ[-1] = n - 1
    macro_np = base_batch.public.macro.cpu().numpy()
    t = decoupled_targets(preds, beh, rewards, terminal, cuts, macro_np, succ, macro_critic_lambda=0.985)
    return replace(base_batch, targets=t)


def _write_synthetic_scratch_checkpoint(folder: Path, *, version=2, steps=48, lr=2e-4, practice_lanes=0):
    """Create a realistic format-1 SCRATCH-01 checkpoint with valid contract, hashes, streams, bank, RNG."""
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(515)
    model = PackedSchema15Model(SHAPES[1], bf16=False)
    opt = Hybrid(model, normuon_lr=lr)
    for g in opt.param_groups:
        g["lr"] = lr

    total_steps = version * steps
    for s in range(2):
        opt.zero_grad(set_to_none=True)
        loss = sum(((i + 1) * 1e-3) * (p - 0.01 * (s + 1)).square().mean() for i, p in enumerate(model.parameters()))
        loss.backward()
        opt.step()
    for st in opt.state.values():
        st["step"] = torch.tensor(float(total_steps)) if isinstance(st["step"], torch.Tensor) else total_steps

    ctrl = AuxController(seed=15)
    probe_param = torch.nn.Parameter(torch.randn(256))
    for _ in range(version):
        ctrl.begin_update()
        for _ in range(384):
            x = probe_param.unsqueeze(0).expand(2, -1)
            ppo = x.square().mean(1)
            tasks = tuple(((i + 1) * x).mean(1).square() for i in range(3))
            ctrl.combine(ppo, tasks, (probe_param,))
        ctrl.end_update()

    ema = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("aux_heads.")}
    ema5m = {k: v.clone() * 0.99 for k, v in ema.items()}
    state = dict(
        raw=model.state_dict(),
        optimizer=opt.state_dict(),
        controller=ctrl.state_dict(),
        ema=ema,
        ema5m=ema5m,
    )
    hashes = {k: state_fingerprint(v) for k, v in state.items()}
    clock = dict(
        version=version,
        policy_updates=version,
        warmups=0,
        optimizer_steps=total_steps,
        lr=lr,
        normuon_lr=lr,
        aux_ramp=min(1, version / 64),
    )
    contract = dict(
        schema=15,
        format=1,
        training_sources=training_sources(),
        optimizer="normuon",
        kickstart=False,
        shape=list(SHAPES[1]),
        micro=512,
        manifest=manifest_hash(),
        execution_fingerprint=execution_fingerprint(),
        bundle=bundle.SIGNATURE,
        native=digest(DLL),
        clock=clock,
        hashes=hashes,
    )
    streams = {i: dict(lane=i, trajectory=i + 10, step=12, last_version=version) for i in range(24)}
    bank = (
        dict(generation=version, practice_lanes=0)
        if practice_lanes == 0
        else PracticeBank(None, version).checkpoint()
    )
    rng = torch.get_rng_state()
    payload = dict(
        state,
        contract=contract,
        streams=json.dumps(streams, allow_nan=False, separators=(",", ":")),
        bank=json.dumps(bank, allow_nan=False, separators=(",", ":")),
        rng=rng,
    )
    path = folder / f"v{version}.pt"
    torch.save(payload, path)
    receipt = path.with_suffix(".json")
    write_json(receipt, dict(contract=contract, sha256=digest(path), bytes=path.stat().st_size, seconds=0.01))
    write_json(folder / "latest.json", dict(version=version, receipt=digest(receipt)))
    return model, opt, ctrl, ema, ema5m, rng


# ---------------------------------------------------------------------------
# 1. Decoupled macro critic credit math
# ---------------------------------------------------------------------------


def test_decoupled_targets_bit_exact_when_lambdas_match():
    preds, beh, rewards, terminal, cuts, macro, succ = _synthetic_trajectory()
    base = baseline_targets(preds, beh, rewards, terminal, cuts, macro, succ)
    dec = decoupled_targets(preds, beh, rewards, terminal, cuts, macro, succ, macro_critic_lambda=0.95)
    assert torch.equal(base, dec)


def test_decoupled_targets_preserve_actor_adv_and_combat_while_reducing_macro_bias():
    preds, beh, rewards, terminal, cuts, macro, succ = _synthetic_trajectory(n_macro=50, terminal_reward=4.0)
    base = baseline_targets(preds, beh, rewards, terminal, cuts, macro, succ)
    dec = decoupled_targets(
        preds, beh, rewards, terminal, cuts, macro, succ, macro_critic_lambda=DEFAULT_MACRO_CRITIC_LAMBDA
    )
    assert torch.equal(base[:, 0], dec[:, 0])
    assert torch.equal(base[:, 1], dec[:, 1])
    assert torch.equal(base[:, 3], dec[:, 3])
    assert torch.equal(base[torch.from_numpy(~macro), 2], dec[torch.from_numpy(~macro), 2])
    true_mc = float(rewards.sum())
    early_macro = np.flatnonzero(macro)[:10]
    assert np.mean((dec[early_macro, 2].numpy() - true_mc) ** 2) < np.mean((base[early_macro, 2].numpy() - true_mc) ** 2) * 0.5


@pytest.mark.parametrize("cut_into_macro", [True, False])
def test_decoupled_targets_numerical_cut_bootstrap_and_hlgauss(cut_into_macro):
    rewards = np.array([0.1, 0.0, 1.0, 0.05, 0.2, 0.3], dtype=np.float32)
    macro = np.array([True, False, True, True, False, False, cut_into_macro], dtype=bool)
    terminal = np.array([False, False, True, False, False, False], dtype=bool)
    cuts = np.array([False, False, True, False, False, True], dtype=bool)
    succ = np.array([1, 2, 2, 4, 5, 6], dtype=np.int64)
    v = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 2.5], dtype=np.float32)
    c = np.array([0.2, 0.35, 0.4, 0.5, 0.65, 0.75, 2.75], dtype=np.float32)
    preds = torch.from_numpy(np.stack((np.full(7, -0.5, dtype=np.float32), v, c), axis=1))
    beh = torch.full((6,), -0.5, dtype=torch.float32)

    labels = decoupled_targets(preds, beh, rewards, terminal, cuts, macro, succ, macro_critic_lambda=0.985)
    combat = ~macro
    adv_long, _ = split_advantages(
        rewards,
        v[:6],
        np.where(terminal, 0.0, v[succ]),
        terminal,
        cuts,
        combat[:6],
        combat[succ],
        c[:6],
        np.where(terminal, 0.0, c[succ]),
        gamma=1.0,
        combat_lambda=0.95,
        macro_lambda=0.985,
    )
    macro_idx = np.flatnonzero(macro[:6])
    np.testing.assert_allclose(labels[macro_idx, 2].numpy(), v[macro_idx] + adv_long[macro_idx], rtol=0, atol=1e-6)

    model = Model(SHAPES[1], bf16=False)
    ctx = torch.randn(6, 256, requires_grad=True)
    macro_t = torch.from_numpy(macro[:6])
    loss, ratio = ppo_loss(
        model.critic, torch.randn(6, 4, requires_grad=True), model.critic(ctx, macro_t, None), macro_t, torch.zeros(6, dtype=torch.long), labels
    )
    assert torch.isfinite(loss).all() and torch.isfinite(ratio).all()
    loss.mean().backward()
    assert ctx.grad is not None and torch.isfinite(ctx.grad).all()


@pytest.mark.parametrize("all_macro", [True, False])
def test_decoupled_targets_all_macro_and_all_combat(all_macro):
    n = 10
    rewards = np.linspace(0.0, 0.5, n, dtype=np.float32)
    macro = np.full(n, all_macro, dtype=bool)
    terminal = np.zeros(n, dtype=bool)
    terminal[-1] = True
    cuts = terminal.copy()
    succ = np.arange(1, n + 1, dtype=np.int64)
    succ[-1] = n - 1
    preds = torch.stack((torch.full((n,), -0.4), torch.full((n,), 0.3), torch.full((n,), 0.3)), 1)
    beh = torch.full((n,), -0.4)
    base = baseline_targets(preds, beh, rewards, terminal, cuts, macro, succ)
    dec = decoupled_targets(preds, beh, rewards, terminal, cuts, macro, succ, macro_critic_lambda=0.985)
    assert torch.equal(base, dec) if not all_macro else (torch.equal(base[:, 1], dec[:, 1]) and not torch.equal(base[:, 2], dec[:, 2]))


# ---------------------------------------------------------------------------
# 2. Strict receipt validation (M5), self-eviction & audit (M3), payload hygiene (m2)
# ---------------------------------------------------------------------------


def test_extract_milestones_rejects_missing_status_string_win_and_bare_replayed():
    """Regression suite for all Astra High M5 repros."""
    # Valid fresh receipts
    assert extract_milestones(
        dict(status="terminal", lane=0, trajectory=1, act=1, floor=8, win=False, step_limit=False),
        expected_lane=0,
        expected_trajectory=1,
    ) == (0.0, 0.0, 0.0, 0.0)
    assert extract_milestones(
        dict(status="terminal", lane=0, trajectory=1, act=3, floor=49, act3_boss1_clear=True, win=True, step_limit=False),
        expected_lane=0,
        expected_trajectory=1,
    ) == (1.0, 1.0, 1.0, 1.0)
    assert extract_milestones(
        dict(status="step_limit", lane=0, trajectory=1, act=3, floor=47, win=False, step_limit=True)
    ) == (1.0, 1.0, 0.0, 0.0)

    # Valid excluded receipts
    assert extract_milestones(dict(practice=True, win=True, steps=12, step_limit=False, lane=0, trajectory=1)) is None
    assert extract_milestones(dict(seed_replay=True, win=True, steps=400, step_limit=False, lane=0, trajectory=1)) is None
    assert extract_milestones(dict(status="replayed", seed_replay=True, win=True, lane=0, trajectory=1)) is None
    assert extract_milestones(dict(status="host_error", lane=0, trajectory=1)) is None

    # Astra High M5 repros MUST all fail closed:
    with pytest.raises(ValueError, match="status"):
        extract_milestones(dict(act=1, floor=8))  # missing status & outcome
    with pytest.raises(ValueError, match="status"):
        extract_milestones(dict(status="replayed", act=3, floor=49, win=True, step_limit=False))
    with pytest.raises(ValueError, match="boolean 'win'"):
        extract_milestones(dict(status="terminal", act=3, floor=49, win="false", step_limit=False))
    with pytest.raises(ValueError, match="boolean 'win'"):
        extract_milestones(dict(status="terminal", act=1, floor=8, step_limit=False))
    with pytest.raises(ValueError, match="boolean 'step_limit'"):
        extract_milestones(dict(status="terminal", act=1, floor=8, win=False))  # missing step_limit
    with pytest.raises(ValueError, match="status"):
        extract_milestones(dict(status="running", act=1, floor=5, win=False, step_limit=False))
    with pytest.raises(ValueError, match="Inconsistent step_limit"):
        extract_milestones(dict(status="terminal", act=3, floor=49, win=True, step_limit=True))
    with pytest.raises(ValueError, match="Inconsistent step_limit"):
        extract_milestones(dict(status="step_limit", act=2, floor=20, win=False, step_limit=False))
    with pytest.raises(ValueError, match="lane mismatch"):
        extract_milestones(
            dict(status="terminal", lane=1, trajectory=1, act=1, floor=5, win=False, step_limit=False),
            expected_lane=0,
            expected_trajectory=1,
        )


def test_buffer_never_self_evicts_active_episode_and_tracks_per_act_audit():
    """Regression test for Astra High's M3 self-eviction repro (max_pending_rows=2, lanes 0 -> 1 -> 0)."""
    buf = DelayedMilestoneBuffer(max_pending_rows=2, max_pending_episodes=4, max_pending_per_episode=4)
    assert buf.record_step(0, 1, dict(step=0), macro=True, update=0, act=1)
    assert buf.record_step(1, 2, dict(step=0), macro=True, update=0, act=2)
    # Appending to lane 0 must evict lane 1, NEVER lane 0 itself!
    assert buf.record_step(0, 1, dict(step=1), macro=True, update=0, act=2)

    assert buf.pending_episodes == 1
    assert buf.pending_rows == 2
    assert sum(len(ep.rows) for ep in buf._pending.values()) == 2
    assert (0, 1) in buf._pending and (1, 2) not in buf._pending
    assert buf.stats["pending_evicted_episodes"] == 1
    assert buf.stats["pending_evicted_by_act"][2] == 1

    # Round-trip through state_dict AND state_fingerprint (m2) must preserve exact counts!
    sd = buf.state_dict()
    assert state_fingerprint(sd)
    buf2 = DelayedMilestoneBuffer(max_pending_rows=2, max_pending_episodes=4, max_pending_per_episode=4)
    buf2.load_state_dict(sd)
    assert buf2.pending_rows == 2 and buf2.pending_episodes == 1

    # Resolve lane 0 and check per-act audit fields.
    assert (
        buf2.resolve_episode(
            0, 1, dict(status="terminal", lane=0, trajectory=1, act=3, floor=49, win=True, step_limit=False), update=1
        )
        == 2
    )
    audit = buf2.retention_audit()
    assert audit["resolved_by_act"] == {1: 1, 2: 1, 3: 0}
    assert audit["pending_evicted_by_act"] == {1: 0, 2: 1, 3: 0}


def test_retention_audit_overflow_and_payload_constraints(tmp_path):
    buf = DelayedMilestoneBuffer(max_ready_rows=1, max_age_updates=2, max_payload_bytes=128)
    # m2: reject bytes, oversized payloads, BF16, NaN, oversized storage views, private keys, and autograd tensors.
    with pytest.raises(ValueError, match="Unsupported delayed payload type"):
        buf.record_step(0, 1, dict(raw=b"abc"), macro=True, update=0)
    with pytest.raises(ValueError, match="byte limit"):
        buf.record_step(0, 1, dict(big="x" * 200), macro=True, update=0)
    with pytest.raises(ValueError, match="tensor dtype"):
        buf.record_step(0, 1, dict(t=torch.ones(2, dtype=torch.bfloat16)), macro=True, update=0)
    with pytest.raises(ValueError, match="Nonfinite"):
        buf.record_step(0, 1, dict(t=torch.tensor([float("nan")])), macro=True, update=0)
    with pytest.raises(ValueError, match="compact, self-owned storage"):
        big_storage = torch.zeros(100_000, dtype=torch.float32)
        buf.record_step(0, 1, dict(t=big_storage[:1]), macro=True, update=0)
    with pytest.raises(ValueError, match="Private"):
        buf.record_step(0, 1, dict(private=[1]), macro=True, update=0)
    with pytest.raises(ValueError, match="detached CPU"):
        buf.record_step(0, 1, dict(t=torch.randn(2, requires_grad=True)), macro=True, update=0)

    # Overflow check: winner evicted by loser must report 0% retained & 0% consumed.
    buf.record_step(0, 1, dict(tag="win", x=torch.tensor([1.0])), macro=True, update=0, act=3)
    buf.resolve_episode(
        0, 1, dict(status="terminal", lane=0, trajectory=1, act=3, floor=49, win=True, step_limit=False), update=0
    )
    buf.record_step(1, 2, dict(tag="loss"), macro=True, update=0, act=1)
    buf.resolve_episode(
        1, 2, dict(status="terminal", lane=1, trajectory=2, act=1, floor=7, win=False, step_limit=False), update=0
    )

    audit = buf.retention_audit()
    assert audit["evicted_ready_rows"] == 1 and audit["evicted_ready_wins"] == 1
    assert audit["evicted_ready_by_act"][3] == 1
    assert audit["retained_queue_win_rate"] == 0.0

    # state_fingerprint + weights_only=True round-trip
    p = tmp_path / "buf.pt"
    sd = buf.state_dict()
    fp = state_fingerprint(sd)
    torch.save(sd, p)
    buf2 = DelayedMilestoneBuffer(max_ready_rows=1, max_age_updates=2, max_payload_bytes=128)
    buf2.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    assert state_fingerprint(buf2.state_dict()) == fp
    assert len(buf2.drain()) == 1
    assert buf2.retention_audit()["consumed_win_rate"] == 0.0


# ---------------------------------------------------------------------------
# 3. M2 delayed probe batch-size invariance & M4 zero-label Adam safety
# ---------------------------------------------------------------------------


def test_delayed_probe_normalization_is_invariant_to_delayed_batch_size():
    """Regression test for Astra High's M2 table: 1, 32, and 512 identical delayed rows give identical norm & next weight."""
    results = []
    for n_delayed in (1, 32, 512):
        ctrl = ExtendedAuxController(seed=15, n_tasks=4, total_budget=TOTAL_BUDGET)
        probe = torch.nn.Parameter(torch.ones(64))
        ctrl.begin_update()
        for _ in range(32):
            x = probe.unsqueeze(0).expand(4, -1)
            ppo = x.square().mean(1)
            ctrl.combine(ppo, (ppo, ppo, ppo, torch.zeros(4)), (probe,))
        # Delayed rows with identical per-row loss = 2 * ppo_row -> identical true mean gradient regardless of n_delayed!
        x_del = probe.unsqueeze(0).expand(n_delayed, -1)
        ctrl.record_delayed_probe(2.0 * x_del.square().mean(1), (probe,), step_fraction=1.0)
        m = ctrl.end_update()
        results.append((m["aux_5_grad_norm"] / m["aux_5_ppo_norm"], m["aux_5_next_weight"]))

    assert results[0][0] == pytest.approx(2.0, rel=1e-5)
    assert results[1][0] == pytest.approx(2.0, rel=1e-5)
    assert results[2][0] == pytest.approx(2.0, rel=1e-5)
    assert results[0][1] == pytest.approx(results[1][1], rel=1e-6)
    assert results[1][1] == pytest.approx(results[2][1], rel=1e-6)


def test_zero_label_batch_does_not_step_milestone_head_or_drift_adam():
    torch.manual_seed(11)
    model = PackedSchema15Model(SHAPES[1], bf16=False)
    attach_milestone_head(model, width=256, init_seed=515)
    opt = Hybrid(model, normuon_lr=1e-4)
    for g in opt.param_groups:
        g["lr"] = 1e-4

    ctx = torch.randn(4, 256, requires_grad=True)
    labeled = torch.tensor([milestone_targets_row((1.0, 1.0, 0.0, 0.0))] * 4, dtype=torch.float32)
    opt.zero_grad(set_to_none=True)
    model.milestone_head(ctx, labeled, milestone_scale(labeled)).mean().backward()
    opt.step()
    before = [p.detach().clone() for p in model.milestone_head.parameters()]

    unlabeled = torch.tensor([milestone_targets_row(None)] * 4, dtype=torch.float32)
    opt.zero_grad(set_to_none=True)
    zero_task = model.milestone_head(ctx, unlabeled, milestone_scale(unlabeled))
    assert not zero_task.requires_grad
    assert not clear_unlabeled_milestone_grads(model, has_labels=False)
    model.actor.cls.square().mean().backward()
    opt.step()
    for p, p0 in zip(model.milestone_head.parameters(), before, strict=True):
        assert p.grad is None and opt.state[p]["step"] == 1 and torch.equal(p, p0)

    assert milestone_aux_only_loss(model.milestone_head, torch.empty(0, 256), torch.empty(0, 8), weight=0.01) == (None, None)


# ---------------------------------------------------------------------------
# 4. Real PromotedLearner.step() End-to-End Integration + Production Migration (C1, C2, M1, m3)
# ---------------------------------------------------------------------------


def test_real_promoted_learner_step_two_phases_delayed_backfill_and_publish_restore(tmp_path):
    """Exercise REAL PromotedLearner.step() on PackedSchema15Model + PackedBatch across 2 phases."""
    torch.manual_seed(515)
    phase1 = PhaseConfig(
        phase=1,
        lr=1e-4,
        normuon_ratio=1.0,
        effective_rows=2,
        rows_per_update=4,
        macro_critic_lambda=0.985,
        entropy_combat=0.01,
        entropy_macro=0.05,
        practice_lanes=0,
    )
    model = PackedSchema15Model(SHAPES[1], bf16=False)
    learner = PromotedLearner(model, phase=phase1, seed=15)
    ema = ema_shadow(model)
    batch = _real_packed_microbatch(model)

    # Update 1 (Phase 1): steps_per_update = 4 (2 labeled inline, 1 unlabeled, 1 with delayed backfill).
    learner.begin_update()
    assert learner.optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert learner.optimizer.param_groups[1]["lr"] == pytest.approx(1e-4)

    lbl_row = torch.tensor(
        [milestone_targets_row(None), milestone_targets_row((1.0, 1.0, 0.0, 0.0))], dtype=torch.float32
    )
    unlbl_row = torch.tensor([milestone_targets_row(None)] * 2, dtype=torch.float32)

    # Step 0: inline labeled
    learner.step([batch], milestone_targets=[lbl_row])
    assert learner.base_optimizer_steps == 1 and learner.milestone_optimizer_steps == 1
    head_after_step0 = [p.detach().clone() for p in model.milestone_head.parameters()]

    # Step 1: unlabeled — milestone_head must stay bit-exact!
    learner.step([batch], milestone_targets=[unlbl_row])
    assert learner.base_optimizer_steps == 2 and learner.milestone_optimizer_steps == 1
    for p, p0 in zip(model.milestone_head.parameters(), head_after_step0, strict=True):
        assert torch.equal(p, p0)

    # Step 2: delayed auxiliary-only backfill (inline unlabeled, delayed labeled)
    learner.step([batch], milestone_targets=[unlbl_row], delayed=([batch.public], [lbl_row]))
    assert learner.base_optimizer_steps == 3 and learner.milestone_optimizer_steps == 2

    # Step 3: inline labeled
    learner.step([batch], milestone_targets=[lbl_row])
    stats1 = learner.end_update()
    assert stats1["aux_delayed_probes"] == 1
    assert learner.version == 1 and learner.base_optimizer_steps == 4 and learner.milestone_optimizer_steps == 3

    # Update 2 (Phase 2): double effective_rows (2 -> 4 => steps_per_update = 2), halve LR (1e-4 -> 5e-5),
    # and exercise custom Gate-3 entropy coefficients (0.005 / 0.03)!
    phase2 = PhaseConfig(
        phase=2,
        lr=5e-5,
        normuon_ratio=1.0,
        effective_rows=4,
        rows_per_update=4,
        macro_critic_lambda=0.985,
        entropy_combat=0.005,
        entropy_macro=0.03,
        practice_lanes=0,
    )
    learner.set_phase(phase2)
    learner.begin_update()
    assert learner.optimizer.param_groups[0]["lr"] == pytest.approx(5e-5)
    assert learner.optimizer.param_groups[1]["lr"] == pytest.approx(5e-5)
    assert learner.optimizer.param_groups[1]["lr_scale"] == pytest.approx(1.0)
    # C1 regression: mismatched effective batch size (2 instead of 4) must fail closed!
    with pytest.raises(ValueError, match="Expected 4 effective rows, got 2"):
        learner.step([batch], milestone_targets=[lbl_row])
    for _ in range(phase2.steps_per_update):
        learner.step([batch, batch], milestone_targets=[lbl_row, unlbl_row])
    learner.end_update()
    assert learner.version == 2 and learner.base_optimizer_steps == 6 and learner.milestone_optimizer_steps == 5

    # Publish & restore round-trip with strict clock, real fresh bank, and buffer validation.
    learner.milestone_buffer.record_step(0, 7, dict(step=3), macro=True, update=2, act=2)
    streams = {i: dict(lane=i, trajectory=i + 1, step=2, last_version=2) for i in range(24)}
    bank = dict(generation=2, practice_lanes=0)
    pub = publish_promoted(tmp_path, SHAPES[1], 2, learner, ema, streams, bank, allow_synthetic_rows=True)

    model_r = PackedSchema15Model(SHAPES[1], bf16=False)
    learner_r = PromotedLearner(model_r, phase=phase2, seed=15)
    ema_r = ema_shadow(model_r)
    bank_r, streams_r, info_r = restore_promoted(
        tmp_path, SHAPES[1], 2, learner_r, ema_r, allow_synthetic_rows=True
    )
    assert bank_r == bank and len(streams_r) == 24
    assert info_r["hashes"] == pub["contract"]["hashes"]
    assert learner_r.base_optimizer_steps == 6 and learner_r.milestone_optimizer_steps == 5
    assert learner_r.milestone_buffer.pending_rows == 1


def test_production_geometry_migration_strict_contract_and_canonical_optimizer(tmp_path):
    """Test format-1 SCRATCH-01 (micro=512, 98304 rows) -> format-2 promoted migration + strict contract rejection."""
    src_dir = tmp_path / "scratch01"
    dst_dir = tmp_path / "promoted"
    src_model, src_opt, _, src_ema, src_ema5m, src_rng = _write_synthetic_scratch_checkpoint(
        src_dir, version=2, steps=48, lr=2e-4, practice_lanes=0
    )
    actor_fp = state_fingerprint(src_model.actor.state_dict())
    src_state_by_name = {
        name: {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in src_opt.state[p].items()}
        for name, p in src_model.named_parameters()
    }

    caller_rng = torch.get_rng_state()
    phase = PhaseConfig(phase=2, lr=1e-4, normuon_ratio=1.0, effective_rows=4096, practice_lanes=6)
    mig = migrate_checkpoint(src_dir, dst_dir, phase=phase, milestone_init_seed=515, source_practice_lanes=0)
    assert torch.equal(torch.get_rng_state(), caller_rng)  # m1: global RNG untouched
    assert mig["contract"]["format"] == PROMOTION_FORMAT

    # Restoring into a brand-new PromotedLearner verifies real schema14_curriculum.Bank (practice_lanes=6)!
    model1 = PackedSchema15Model(SHAPES[1], bf16=False)
    learner1 = PromotedLearner(model1, phase=phase, seed=15)
    ema1 = ema_shadow(model1)
    bank1, streams1, info1 = restore_promoted(dst_dir, SHAPES[1], 512, learner1, ema1)
    assert state_fingerprint(model1.actor.state_dict()) == actor_fp
    assert state_fingerprint(ema1) == state_fingerprint(src_ema)
    assert state_fingerprint(learner1.ema5m) == state_fingerprint(src_ema5m)
    assert torch.equal(torch.get_rng_state(), src_rng)
    assert bank1["generation"] == 2 and len(streams1) == 24
    # Re-validate bank1 with the real schema14_curriculum.Bank constructor!
    assert PracticeBank(bank1, 2).generation == 2

    # C2: canonical optimizer fingerprint stability + per-named-parameter moment equality.
    fp_opt = state_fingerprint(learner1.optimizer.state_dict())
    opt_check = Hybrid(model1, normuon_lr=phase.normuon_lr)
    opt_check.load_state_dict(learner1.optimizer.state_dict())
    assert state_fingerprint(opt_check.state_dict()) == fp_opt
    for name, p in model1.named_parameters():
        if name.startswith("milestone_head."):
            assert p not in learner1.optimizer.state
            continue
        for k, v0 in src_state_by_name[name].items():
            v1 = learner1.optimizer.state[p][k]
            assert torch.equal(v1, v0) if isinstance(v0, torch.Tensor) else v1 == v0

    # Strict source contract rejection checks (C1): tampered sources, missing kickstart,
    # bad warmups/policy_updates, and manipulated clock.lr must ALL fail closed!
    def _resave_tampered(sub_name, mutator):
        bad_dir = tmp_path / sub_name
        _write_synthetic_scratch_checkpoint(bad_dir, version=2, steps=48, lr=2e-4, practice_lanes=0)
        p = bad_dir / "v2.pt"
        payload = torch.load(p, map_location="cpu", weights_only=True)
        mutator(payload)
        torch.save(payload, p)
        receipt = p.with_suffix(".json")
        write_json(receipt, dict(contract=payload["contract"], sha256=digest(p), bytes=p.stat().st_size, seconds=0.01))
        write_json(bad_dir / "latest.json", dict(version=2, receipt=digest(receipt)))
        return bad_dir

    bad1 = _resave_tampered("bad_src_sources", lambda d: d["contract"]["training_sources"].__setitem__("normuon.py", "0" * 64))
    with pytest.raises(ValueError, match="Incompatible source checkpoint"):
        migrate_checkpoint(bad1, tmp_path / "dst1")

    bad2 = _resave_tampered("bad_src_nokick", lambda d: d["contract"].pop("kickstart"))
    with pytest.raises(ValueError, match="Incompatible source checkpoint"):
        migrate_checkpoint(bad2, tmp_path / "dst2")

    bad3 = _resave_tampered("bad_src_warmups", lambda d: d["contract"]["clock"].update(warmups=2, policy_updates=0))
    with pytest.raises(ValueError, match="Invalid source checkpoint clock"):
        migrate_checkpoint(bad3, tmp_path / "dst3")

    bad4 = _resave_tampered("bad_src_lr", lambda d: d["contract"]["clock"].__setitem__("lr", 0.1))
    with pytest.raises(ValueError, match="Source optimizer LR"):
        migrate_checkpoint(bad4, tmp_path / "dst4")

    bad5 = _resave_tampered("bad_src_nonormuonlr", lambda d: d["contract"]["clock"].pop("normuon_lr"))
    with pytest.raises(ValueError, match="Source optimizer LR"):
        migrate_checkpoint(bad5, tmp_path / "dst5")

    bad6 = _resave_tampered(
        "bad_src_lr_ulp",
        lambda d: d["contract"]["clock"].__setitem__("lr", float(np.nextafter(2e-4, 1.0))),
    )
    with pytest.raises(ValueError, match="Source optimizer LR"):
        migrate_checkpoint(bad6, tmp_path / "dst6")

    def _set_frac_step(d):
        first_pid = d["optimizer"]["param_groups"][0]["params"][0]
        d["optimizer"]["state"][first_pid]["step"] = torch.tensor(96.5)
        d["contract"]["hashes"]["optimizer"] = state_fingerprint(d["optimizer"])

    bad7 = _resave_tampered("bad_src_frac_step", _set_frac_step)
    with pytest.raises(ValueError, match="Non-integral optimizer step"):
        migrate_checkpoint(bad7, tmp_path / "dst7")


def test_scratch01_original_lock_and_sources():
    """The port changes the live runtime. Keep the original experiment immutable."""
    from schema15.overlap_runner import COMPATIBLE_RESUME_EXECUTION_FINGERPRINTS, PRE_PROMOTION_LIVE

    lock_path = ROOT / "artifacts/s15-scratch01-20261225/lock.json"
    if not lock_path.is_file():
        pytest.skip("SCRATCH-01 lock not present")
    lock = json.loads(lock_path.read_text(encoding="utf8"))
    assert digest(lock_path) == "a9b7ec1e1245bfb5e1c45bd566d8e05d6b6ea73bc5623a67edf803e61402c5d8"
    assert lock["execution"] in COMPATIBLE_RESUME_EXECUTION_FINGERPRINTS
    assert manifest_hash() == lock["manifest"]
    for name, expected in lock["sources"].items():
        if name == "live.py":
            assert expected == PRE_PROMOTION_LIVE
            continue
        if name.startswith("scratch01/"):
            path = lock_path.parent / name.split("/", 1)[1]
        elif name.startswith("schema15_"):
            path = ROOT / "scripts" / name
        else:
            path = PUBLIC_PPO / "schema15" / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if name in ("normuon.py", "kickstart.py"):
            actual = hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()
        if name == "kickstart.py":
            # Live curriculum progressed from gap-v4 -> gap-v5 (7fbe29f7) -> gap-v6 (bb0ebc3c) -> gap-v7 (b80d8ce2) -> gap-v8 (c55c1172) -> gap-v9 (97586e8b) -> gap-v10 after SCRATCH-01.
            # Pin the original lock entry and the deployed source independently.
            assert expected == "5603f7a0968e66dd37ad864e35839b92ae59e3763597ef2d1052e6fd46f9202f"
            assert actual == "3b5b09e08e0145db1983e0ee7d8bb14da124731ae715ac35954185341f8eb5a4"
            continue
        assert actual == expected, f"Locked SCRATCH-01 source changed: {name}"
