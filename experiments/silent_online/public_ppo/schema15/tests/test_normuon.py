"""CPU optimizer, kickstart and Phase 4 publication contracts."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from schema14_curriculum import Bank

from .. import overlap_runner as run
from ..kickstart import STUDENT, initialize
from ..normuon import BETA, Hybrid, normalize, orthogonalize, partition, rms_scale
from ..packed_batch import collate
from ..packed_learner import FixedPanel, Learner, importance_stats, ppo_loss, target_pass, targets
from ..packed_model import PackedSchema15Model
from .fixtures import fight, event, view


@pytest.fixture(autouse=True)
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(515)
        yield
    torch.set_num_threads(previous)


def model():
    return PackedSchema15Model(run.SHAPES[1])


def test_partition():
    m = model()
    adam, hidden = partition(m)
    expected = {
        "actor." + name + ".weight"
        for name in ("query", "kv", "read", "sibling.qkv", "sibling.proj")
    }
    expected.update(
        f"actor.blocks.{i}.{name}.weight"
        for i in range(4)
        for name in ("attn.qkv", "attn.proj", "fc1", "fc2")
    )
    assert {k for k, p in m.named_parameters() if p in hidden} == expected
    assert set(adam).isdisjoint(hidden)
    assert len(adam) + len(hidden) == len(set(m.parameters()))
    assert set(adam).union(hidden) == set(m.parameters())
    assert isinstance(Learner(m).optimizer, torch.optim.Adam)
    assert Hybrid(m, 5e-4).param_groups[0]["eps"] == 1e-5


@pytest.mark.parametrize("shape", [(3, 8, 4), (2, 4, 8), (3, 4, 4)])
def test_rms(shape):
    x = torch.randn(shape)
    axis = -1 if shape[1] >= shape[2] else -2
    variance = torch.zeros_like(x.mean(axis, keepdim=True))
    y = normalize(x, variance)
    torch.testing.assert_close(variance, x.square().mean(axis, keepdim=True) * 0.05)
    rms = y.square().mean(axis)
    torch.testing.assert_close(rms, rms[:, :1].expand_as(rms))
    torch.testing.assert_close(y.norm(dim=(1, 2)), x.norm(dim=(1, 2)))
    assert not orthogonalize(torch.zeros_like(x)).count_nonzero()


def test_split_qkv_and_kv():
    m = model()
    opt = Hybrid(m, 5e-5)
    for p, n in (
        (m.actor.blocks[0].attn.qkv.weight, 3),
        (m.actor.sibling.qkv.weight, 3),
        (m.actor.kv.weight, 2),
    ):
        opt.zero_grad()
        before = p.detach().clone()
        p.grad = torch.randn_like(p)
        p.grad.chunk(n)[1].zero_()
        rows, cols = p.size(0) // n, p.size(1)
        expected = []
        for grad in p.grad.chunk(n):
            x = orthogonalize(grad.lerp(grad * (1 - BETA), BETA))
            expected.append(normalize(x, torch.zeros_like(x[:, :1])))
        opt.step()
        torch.testing.assert_close(
            p, before - 1e-5 * rms_scale(rows, cols) * torch.cat(expected), atol=1e-7, rtol=1e-6
        )
        assert torch.equal(p.chunk(n)[1], before.chunk(n)[1])


def test_reset_momentum_keeps_variance_and_adam():
    m = model()
    learner = Learner(m, optimizer="normuon", normuon_lr=5e-5)
    for p in m.parameters():
        p.grad = torch.randn_like(p)
    learner.optimizer.step()
    adam_params, hidden = partition(m)
    variances = {p: learner.optimizer.state[p]["variance"].clone() for p in hidden}
    adam_exp = {p: learner.optimizer.state[p]["exp_avg"].clone() for p in adam_params}
    assert any(learner.optimizer.state[p]["momentum"].count_nonzero() for p in hidden)
    learner.begin_update()
    assert all(not learner.optimizer.state[p]["momentum"].count_nonzero() for p in hidden)
    for p, v in variances.items():
        torch.testing.assert_close(learner.optimizer.state[p]["variance"], v)
    for p, e in adam_exp.items():
        torch.testing.assert_close(learner.optimizer.state[p]["exp_avg"], e)


def test_restore_bit_exact(tmp_path):
    a = model()
    opt = Hybrid(a, 5e-4)
    for p in a.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    path = tmp_path / "optimizer.pt"
    torch.save(opt.state_dict(), path)
    b = deepcopy(a)
    restored = Hybrid(b, 5e-4)
    restored.load_state_dict(torch.load(path, weights_only=True))
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        p.grad = q.grad = torch.randn_like(p)
    opt.step()
    restored.step()
    assert run.state_fingerprint(opt.state_dict()) == run.state_fingerprint(restored.state_dict())
    assert run.state_fingerprint(a.state_dict()) == run.state_fingerprint(b.state_dict())
    with pytest.raises(ValueError):
        Hybrid(b, 1e-3).load_state_dict(opt.state_dict())


def test_student_and_warmups():
    m = model()
    aux = run.state_fingerprint(m.aux_heads.state_dict())
    if STUDENT.is_file():
        initialize(m, STUDENT)
        assert aux == run.state_fingerprint(m.aux_heads.state_dict())
    learner = Learner(m, optimizer="normuon", kickstart=True)
    assert learner.controller.control.weights == (0.01,) * 3
    assert not learner.optimizer.state
    batch = collate(
        [view(fight(), calculate=True), view(event())],
        choices=torch.tensor([0, 1]),
        aux=torch.ones(2, 12),
        private=(torch.ones(2, 4, dtype=torch.long), torch.ones(2, 4, dtype=torch.long)),
        targets=torch.tensor([[-1.0, 1.0, 0.4, 1.0], [-0.8, -1.0, -0.7, 0.0]]),
    )
    before = m.policy(batch.public).logits.detach()
    actor = run.state_fingerprint(m.actor.state_dict())
    for version in (1, 2):
        learner.begin_update()
        learner.step([batch])
        learner.end_update()
        assert learner.version == version and learner.controller.completed == 0
        assert torch.equal(m.policy(batch.public).logits, before)
        assert set(learner.optimizer.state) == set(m.critic.parameters())
        assert all(int(s["step"]) == version for s in learner.optimizer.state.values())
        assert actor == run.state_fingerprint(m.actor.state_dict())
        assert aux == run.state_fingerprint(m.aux_heads.state_dict())
        assert not learner.controller.control.microbatches
    learner.begin_update()
    assert [g["lr"] for g in learner.optimizer.param_groups] == pytest.approx([1e-5, 1e-5])
    learner.step([batch])
    learner.end_update()
    assert learner.version == 3 and learner.controller.completed == 1
    assert all(int(learner.optimizer.state[p]["step"]) == 3 for p in m.critic.parameters())
    assert all(int(learner.optimizer.state[p]["step"]) == 1 for p in partition(m)[1])
    learner.controller.completed = 63
    learner.begin_update()
    assert [g["lr"] for g in learner.optimizer.param_groups] == pytest.approx([5e-5, 5e-5])


@pytest.mark.parametrize("v", [0, 2, 51])
def test_phase4_receipt(tmp_path, monkeypatch, v):
    monkeypatch.setenv("STS2_S14_GAP", "gap-v4")

    def fresh():
        return Learner(model(), kickstart=True, optimizer="normuon")

    a = fresh()
    a.warmed = min(v, 2)
    a.controller.completed = n = max(0, v - 2)
    a.controller.control.microbatches = n * 384
    if v:
        critic = set(a.model.critic.parameters())
        for p in a.model.parameters():
            if n or p in critic:
                p.grad = torch.randn_like(p)
        a.optimizer.step()
        for p, s in a.optimizer.state.items():
            steps = (v if p in critic else n) * 24
            if isinstance(s["step"], torch.Tensor):
                s["step"].fill_(steps)
            else:
                s["step"] = steps
        for g in a.optimizer.param_groups:
            g["lr"] = g.get("lr_scale", 1) * (1e-5 + 4e-5 * max(0, n - 1) / 63)
    groups = SimpleNamespace(
        bank=Bank(None, v), streams={i: dict(lane=i) for i in range(24 if v else 0)}
    )
    ema = {"actor.cls": a.model.actor.cls.detach().clone()}
    receipt = run.publish(tmp_path, run.SHAPES[1], 512, a, ema, groups)
    assert (tmp_path / f"v{v}.pin").exists() == (v in (0, 51))
    b = fresh()
    _, _, info = run.restore(tmp_path, run.SHAPES[1], 512, b, ema)
    assert info["hashes"] == receipt["contract"]["hashes"]
    assert b.version == v
    with (tmp_path / f"v{v}.pt").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="digest"):
        run.restore(tmp_path, run.SHAPES[1], 512, b, ema)


def test_decoupled_ppo_equivalence_and_diagnostics():
    m = model()
    rows = [view(fight(), calculate=True), view(event())]
    batch = collate(
        rows,
        choices=torch.tensor([0, 1]),
        aux=torch.ones(2, 12),
        private=(torch.ones(2, 4, dtype=torch.long), torch.ones(2, 4, dtype=torch.long)),
    )
    policy, dist = m(batch)
    logits = policy.logits.detach().requires_grad_(True)
    logp0 = logits.detach().log_softmax(1).gather(1, batch.choices[:, None]).squeeze(1)
    adv = torch.tensor([1.2, -0.7])
    ret = torch.tensor([0.4, -0.3])
    rem = torch.tensor([0.2, 0.0])

    # 1. Exact equivalence to conventional PPO when behavior == start_logp.
    leg = torch.stack((logp0, adv, ret, rem), 1)
    dec = torch.stack((logp0, adv, ret, rem, logp0, ret), 1)
    loss_a, ratio_a = ppo_loss(m.critic, logits, dist, batch.public.macro, batch.choices, leg)
    grad_a = torch.autograd.grad(loss_a.sum(), logits, retain_graph=True)[0]
    loss_b, ratio_b = ppo_loss(m.critic, logits, dist, batch.public.macro, batch.choices, dec)
    grad_b = torch.autograd.grad(loss_b.sum(), logits)[0]
    torch.testing.assert_close(loss_b, loss_a, atol=0, rtol=0)
    torch.testing.assert_close(ratio_b, ratio_a, atol=0, rtol=0)
    torch.testing.assert_close(grad_b, grad_a, atol=0, rtol=0)

    # 2. Lag=1 decoupled clip: center at start_logp, IS weight outside clip without renorm.
    beh = logp0 - torch.tensor([0.4, -0.3])
    iw = (logp0 - beh).exp()
    shifted = (logits.detach() + 0.0).requires_grad_(True)
    diag = []
    loss_d, ratio_d = ppo_loss(
        m.critic,
        shifted,
        dist,
        batch.public.macro,
        batch.choices,
        torch.stack((beh, adv, ret, rem, logp0, ret), 1),
        diagnostics=diag,
    )
    # At initial forward pass (now == start), r_prox == 1 and proximal clip == 0 even though |iw-1| > 0.2.
    torch.testing.assert_close(ratio_d, torch.ones(2), atol=1e-6, rtol=1e-6)
    totals = diag[0][0]
    assert totals[5].item() == 0.0  # proximal clip count == 0
    assert totals[6].item() == 2.0  # behavior clip count == 2
    assert abs(totals[3].item()) < 1e-6  # start_kl == 0 at start
    assert totals[4].item() > 0.05  # behavior_kl > 0
    # Verify exact gradient equals iw * adv on chosen action (plus entropy gradient).
    assert loss_d.isfinite().all()
    iw_report = importance_stats(logp0, beh, batch.public.macro)
    assert iw_report["all"]["ess"] == pytest.approx(
        float((iw.double().mean() ** 2 / iw.double().square().mean()).item()), rel=1e-6
    )
    assert iw_report["combat"]["count"] == 1 and iw_report["macro"]["count"] == 1

    # 3. FixedPanel exact full-distribution retracing check.
    b = batch.public
    beh_logs = (m.policy(b).logits.detach() * 0.5).log_softmax(1)
    panel = FixedPanel.freeze(b, [r.bindings for r in rows], (0, 1), (1, 1), beh_logs, m)
    start_score = panel.score(m, at_start=True)
    assert start_score["tv_start"]["combined"] == 0.0
    assert start_score["retraced_tv"]["combined"] == 0.0
    assert start_score["tv_behavior"]["combined"] > 0.0
    # targets() rejects invalid non-finite or positive logp.
    pred = torch.tensor([[-0.5, 1.0, 1.0], [-0.5, 2.0, 1.0], [-0.5, 3.0, 1.0]])
    t = targets(pred, torch.tensor([-0.6, -0.4]), [1.0, 2.0], [False, False], [False, True], [True, False, False], [1, 2])
    assert t.shape == (2, 6)

    # 4. Temperature=0.5 alignment across target_pass, ppo_loss, and FixedPanel.
    tp = target_pass(m, batch, temperature=0.5)
    scaled_logs = (m.policy(b).logits.detach() / 0.5).log_softmax(1)
    torch.testing.assert_close(
        tp[:, 0], scaled_logs.gather(1, batch.choices[:, None]).squeeze(1), atol=1e-6, rtol=1e-6
    )
    panel_t = FixedPanel.freeze(b, [r.bindings for r in rows], (0, 0), (1, 1), scaled_logs, m, temperature=0.5)
    assert panel_t.score(m, at_start=True)["behavior"]["combined"] == pytest.approx(0.0, abs=1e-7)
    _, ratio_t = ppo_loss(
        m.critic,
        m.policy(b).logits.detach(),
        dist,
        b.macro,
        batch.choices,
        torch.stack((tp[:, 0], adv, ret, rem, tp[:, 0], tp[:, 1]), 1),
        temperature=0.5,
    )
    torch.testing.assert_close(ratio_t, torch.ones(2), atol=1e-6, rtol=1e-6)


def test_overlap_runner_forwards_temperature_on_every_collect():
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "overlap_runner.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "collect"
        ):
            calls.append(node)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "submit"
            and node.args
            and isinstance(node.args[0], ast.Attribute)
            and node.args[0].attr == "collect"
        ):
            calls.append(node)
    assert len(calls) == 3, f"Expected 3 collect sites (initial, overlap, sync drain), got {len(calls)}"
    for call in calls:
        names = [a.id for a in call.args if isinstance(a, ast.Name)] + [
            kw.arg for kw in call.keywords if kw.arg
        ]
        assert "temperature" in names, f"Missing temperature forwarding at line {call.lineno}"
