from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from .. import fading, fading_collect as collect, overlap_runner as runner
from ..fading_loss import Anchor, divergence, weights
from ..packed_learner import Learner
from ..packed_model import PackedSchema15Model


def test_clock():
    for budget in range(513):
        u = max(0, budget - 2)
        b = fading.beta(0.3, u)
        assert b == pytest.approx(0.3 * (128 - u) / 127 if 1 <= u < 128 else 0)
        if budget:
            assert collect.active(budget - 1) == (b > 0)
    assert fading.beta(0.3, 1) == 0.3
    assert fading.beta(0.3, 128) == 0


def test_padded_forward_kl_and_effective_gradient():
    torch.manual_seed(31)
    z = torch.randn(8192, 6, requires_grad=True)
    teacher = torch.randn_like(z, requires_grad=True)
    widths = torch.randint(1, 7, (len(z),))
    macro = torch.arange(len(z)) % 5 == 0
    legal = torch.arange(6) < widths[:, None]
    logits = z.masked_fill(~legal, -torch.inf)
    t = teacher.masked_fill(~legal, -torch.inf).log_softmax(1)
    t = t.masked_fill((torch.arange(len(z)) < 1852)[:, None], -torch.inf)
    assert divergence(logits, logits.log_softmax(1)).abs().max() < 1e-6
    eligible = (widths >= 2) & (torch.arange(len(z)) >= 1852)
    assert torch.equal(weights(t, macro) > 0, eligible)
    ref = torch.zeros((), dtype=torch.float64)
    for length in range(2, 7):
        idx = eligible & (widths == length)
        q = t.detach()[idx, :length].double()
        p = z[idx, :length].double().log_softmax(1)
        ref += ((q.exp() * (q - p)).sum(1) * (1 + macro[idx].long())).sum()
    ref = ref / (1 + macro[eligible].long()).sum()
    batches = [NS(public=NS(macro=m), anchor=y) for m, y in zip(macro.split(512), t.split(512))]
    anchor = Anchor(NS(model=NS(actor=torch.nn.Linear(1, 1))), 0.3)
    anchor.reports.append({})
    anchor.begin_step(batches)
    loss = sum(anchor.add(0, b, x, None, len(z)) for b, x in zip(batches, logits.split(512)))
    assert float(loss.detach()) == pytest.approx(0.3 * float(ref.detach()), abs=2e-7)
    expected = torch.autograd.grad(0.3 * ref, z)[0]
    loss.backward()
    torch.testing.assert_close(z.grad, expected, atol=1e-9, rtol=2e-5)
    assert teacher.grad is None and not z.grad[~eligible].any() and not z.grad[~legal].any()


def test_mask_and_exclusion():
    data = dict(widths=np.array([0, 2, 0, 3]), logp=np.arange(5, dtype="f"))
    got = collect.pack(data, 1, np.array([2, 4, 3]))
    assert got[1].isneginf().all() and got[2, :3].tolist() == [2, 3, 4]
    with pytest.raises(ValueError):
        collect.pack(data, 1, np.array([3, 4, 3]))
    labels = collect.Labels.__new__(collect.Labels)
    labels.widths, labels.fresh = [], 0
    for i, (practice, replay, n) in enumerate(
        [(True, None, 2), (None, "seed", 3), (None, None, 1)]
    ):
        c = NS(position=i, practice=NS(active=practice, replay_seed=replay))
        labels.observe(c, NS(menu=range(n)))
    assert labels.widths == [0, 0, 0] and labels.fresh == 1


def test_checkpoint_beta_and_groups(tmp_path, monkeypatch):
    from schema14_curriculum import Bank

    monkeypatch.setattr(fading, "LOCK", tmp_path / "lock")
    fading.LOCK.write_text("test")
    monkeypatch.setenv("STS2_S14_GAP", "gap-v4")
    arm = fading.Arm("warm")
    arm.beta0 = 0.12

    def fresh():
        a = Learner(
            PackedSchema15Model(runner.SHAPES[1]),
            seed=9,
            kickstart=True,
            optimizer="normuon",
            temperature=0.5,
        )
        a.fading = arm
        return a

    a = fresh()
    groups = NS(bank=Bank(None, 0), streams={})
    ema = {k: v.clone() for k, v in a.model.state_dict().items() if not k.startswith("aux_heads.")}
    runner.publish(tmp_path, runner.SHAPES[1], 512, a, ema, groups)
    b = fresh()
    runner.restore(tmp_path, runner.SHAPES[1], 512, b, ema)
    assert fading.groups(b)["lr_scale"] == 1
    arm.beta0 = 0.15
    with pytest.raises(ValueError, match="Incompatible fading"):
        runner.restore(tmp_path, runner.SHAPES[1], 512, b, ema)
    b.warmed = 2
    b.controller.completed = 63
    b.begin_update()
    assert [g["lr"] for g in b.optimizer.param_groups] == pytest.approx([5e-5, 5e-5])
    assert b.optimizer.adam.param_groups[0] is b.optimizer.param_groups[0]


def test_zero_probes_match_plain_step_and_aux_at_positive_beta():
    from copy import deepcopy
    from dataclasses import replace
    from ..packed_batch import collate
    from .fixtures import event, fight, view

    torch.manual_seed(47)
    net = PackedSchema15Model(runner.SHAPES[1])
    rows = [view(fight(), calculate=True), replace(view(event()), event_bias=(0.5, -0.75))]
    batch = collate(
        rows,
        choices=torch.tensor([0, 1]),
        aux=torch.ones(2, 12),
        targets=torch.tensor([[-2.0, 1.0, 0.4, 1.0], [-0.7, -1.0, -0.7, 0.0]]),
    )
    with torch.no_grad():
        raw = net.policy(batch.public).logits
        target = torch.zeros_like(raw).masked_fill(~batch.public.legal, -torch.inf).log_softmax(1)
    results = []
    for beta in (None, 0, 0.3):
        model = deepcopy(net)
        a = Learner(model, seed=9, optimizer="normuon", kickstart=True, temperature=0.5)
        a.warmed = 2
        a.begin_update()
        a.controller.control._offset = 0  # Exercise the adaptive probe on this microbatch.
        if beta is not None:
            a.anchor = Anchor(a, beta)
        a.step([replace(batch, anchor=target if beta else None)])
        results.append((model.state_dict(), a.controller.control._probes[0], a.diagnostics[0]))
    plain, zero, positive = results
    for name in plain[0]:
        assert torch.equal(plain[0][name], zero[0][name])
    for result in results[1:]:
        assert torch.equal(plain[1], result[1]) and torch.equal(plain[2], result[2])
    assert not torch.equal(plain[0]["actor.combat.0.weight"], positive[0]["actor.combat.0.weight"])
