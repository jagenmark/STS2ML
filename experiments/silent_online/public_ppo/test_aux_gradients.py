"""Exercise the actual learner loop on two-dimensional synthetic examples."""
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import aux_gradients as audit
from aux_coverage import prefight_counts
from online_prefight import setup_head
import ppo_learner as learner
from schema10_torch import EMA


class Tiny(torch.nn.Module):
    width = 2

    def __init__(self):
        super().__init__()
        self.ctx_skip = torch.nn.Parameter(torch.eye(2))
        self.aux_weight = torch.nn.Parameter(torch.randn(6, 2))
        self.identity = torch.nn.Parameter(torch.randn(3, 2))

    def forward(self, x, *, training_heads, **kwargs):
        ctx = x @ self.ctx_skip
        v, m = ctx.unbind(1)
        return ctx, v, m, torch.stack((ctx, -ctx), dim=1), ctx @ self.aux_weight.T, ctx

    def gauss_labels(self, x):
        return torch.stack((x, -x), dim=1).softmax(-1)


class Batch:
    fast_packed = False

    def __init__(self, rows, *args, **kwargs):
        self.x = torch.tensor(rows, dtype=torch.float32)

    def select(self, ix):
        return (self.x[ix],)

    def token_counts(self, n):
        return np.ones((n, 3))

    def map_select_mask(self):
        return np.zeros(len(self.x), bool)


def shard(b=23, f=25):
    a = dict(aux_target=np.zeros((48, 6), np.float32), aux_mask=np.ones((48, 6), bool))
    a["aux_mask"][:, 2] = False
    if b:
        a.update(backfill_target=np.ones((b, 6), np.float32),
                 backfill_mask=np.tile(np.array([False]*3 + [True, False, True]), (b, 1)))
    if f:
        a.update(pf_x=True, pf_id=np.arange(f) % 3, pf_dead=(np.arange(f) == 0).astype(np.float32),
                 pf_hp=np.ones(f, np.float32))
    return a


def prepare(prefetched, *args, **kwargs):
    s = prefetched[0].result()
    x = np.arange(48)
    a = dict(aux_target=s["aux_target"], aux_mask=s["aux_mask"], action=x%2, value=x/48,
             logp=np.full(48, -.7), combat=x%3 == 0, macro_target=np.ones(48, np.float32),
             reward=x*0., parts=np.zeros((48, 4)), next_v=x*0., done=x<0, cut=x==47, step_limit=x<0)
    if "backfill_mask" in s:
        a["episode_aux"] = [([1., -2.], y, m) for y, m in zip(s["backfill_target"], s["backfill_mask"])]
    if "pf_x" in s:
        a["fight_aux"] = [([.2, .5], i, d, h) for i, d, h in zip(s["pf_id"], s["pf_dead"], s["pf_hp"])]
    return [[1., j/48] for j in x], a, np.sin(x), None


def run(traced):
    torch.manual_seed(672)
    net = Tiny()
    opt = learner.adam_optimizer(net.parameters(), learning_rate=.00005)
    setup_head(net, opt, {})
    ema = EMA(net)
    fut = Future()
    fut.set_result(shard())
    kwargs = dict(prefetched={0: fut}, gen=3, net=net, opt=opt, seen=SimpleNamespace(last={}),
                  rng=np.random.default_rng(42), ema=ema, rollout=SimpleNamespace(behavior_version=2, behavior_sha="x"))
    result = (audit.trace_frozen_update(**kwargs) if traced else learner.update(**kwargs, diagnostics=False))
    assert not net._forward_hooks and not opt._optimizer_step_pre_hooks and not opt._optimizer_step_post_hooks
    return (net.state_dict(), opt.state_dict(), opt.prefight.state_dict(), opt.prefight_adam.state_dict(),
            ema.shadow), result


def test_trace_preserves_learner_and_both_adam_states(monkeypatch):
    for k, v in dict(SCHEMA=13, GAMMA=1., MINIBATCH=2, HORIZON=2, GenerationBatch10=Batch, prepare=prepare).items():
        monkeypatch.setattr(learner, k, v)
    control, receipt = run(False)
    observed, report = run(True)
    torch.testing.assert_close(control, observed, rtol=0, atol=0)
    assert len(report["steps"]) == 48
    assert report["order_sha256"] == receipt["minibatch_order_sha256"]
    assert max(r["total_preclip"] for r in report["steps"]) == pytest.approx(receipt["gradient_norm_max"])
    for epoch in report["epochs"]:
        assert epoch["active"] == 13
        assert epoch["mean_risk_weight"] == pytest.approx(.01*13/24)
        assert epoch["mean_hp_weight"] == pytest.approx(.01*12/24)
    assert report["steps"][0]["backfill_weight"][5] == pytest.approx(.015)
    assert report["steps"][0]["head_grad"] == 0.
    assert report["steps"][11]["risk_per_row"] == .01
    assert report["steps"][11]["hp_per_survivor"] == 0.
    assert report["steps"][12]["risk_per_row"] == .005
    assert report["steps"][12]["prefight_shared"] > 0
    assert report["steps"][-1]["aux_grad"] == pytest.approx(receipt["aux_grad_norm"])
    assert int(next(iter(observed[3]["state"].values()))["step"]) == 26


@pytest.mark.parametrize("b,f", [(0, 0), (3, 0), (0, 1), (239, 481)])
def test_empty_or_mixed_suffix(b, f):
    order = np.tile(np.arange(48).reshape(24, 2), (2, 1, 1))
    batches = list(audit.plan([shard(b, f)], order))
    fights = [len(p[0]) if p else 0 for _, _, _, p in batches]
    assert fights == prefight_counts(b, f).tolist()*2
    assert sum(fights) == 2*f
    assert sum(len(m)-n for n, _, m, _ in batches) == 2*b
    if f == 481:
        assert fights[:24] == [0]*7+[1]+[30]*16
    order[0, 0, 0] = 4
    with pytest.raises(ValueError, match="permutations"):
        list(audit.plan([shard(b, f)], order))
