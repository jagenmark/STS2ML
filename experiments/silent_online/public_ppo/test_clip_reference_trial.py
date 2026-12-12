"""CPU checks for private reference scoring and two-epoch learner wiring."""
from pathlib import Path
from types import SimpleNamespace
import copy

import numpy as np
import pytest

import clip_reference_trial as trial

torch = pytest.importorskip("torch")


def test_weighted_clip_matches_outer_correction_and_gradient():
    from critic_reference import proximal_inputs

    actor = torch.tensor([-1., -2., -2., -1.5, -4., -1.], requires_grad=True)
    ref = torch.tensor([-.9, -1.5, -3., -2., -2., -.5], requires_grad=True)
    adv = torch.tensor([1., -2., -3., 1., 1., -1.], requires_grad=True)
    before = [x.detach().clone() for x in (actor, ref, adv)]
    expected = proximal_inputs(*(x.numpy() for x in before))
    base, scaled, stats = trial.corrected_inputs(actor, ref, adv)
    assert not base.requires_grad and not scaled.requires_grad
    np.testing.assert_array_equal(base.numpy(), expected[0])
    np.testing.assert_allclose(scaled.numpy(), expected[1], rtol=2e-6)
    assert stats["relative_ess"] == pytest.approx(expected[2].mean()**2 / np.square(expected[2]).mean())
    assert stats["rows"] == 6 and stats["maximum"] == pytest.approx(np.exp(2))
    now = base + torch.tensor([.3, .4, -.4, -.3, .05, -.07])
    now.requires_grad_()
    ratio = (now - base).exp()
    loss = torch.minimum(ratio * scaled, ratio.clamp(.8, 1.2) * scaled)
    plain = (now - actor.detach()).exp() * adv.detach()
    cap = (base - actor.detach()).exp() * ratio.clamp(.8, 1.2) * adv.detach()
    oracle = torch.minimum(plain, cap)
    torch.testing.assert_close(loss, oracle)
    torch.testing.assert_close(torch.autograd.grad(loss.sum(), now, retain_graph=True)[0],
                               torch.autograd.grad(oracle.sum(), now)[0])
    for src, original in zip((actor, ref, adv), before, strict=True):
        assert src.grad is None and torch.equal(src, original)


@pytest.mark.parametrize("index, value", [(0, .1), (1, .2), (0, -150.), (1, -150.),
                                           (0, float("-inf")), (2, float("nan")), (2, float("inf"))])
def test_bad_inputs(index, value):
    vectors = [torch.tensor([-2., -1.]) for _ in range(3)]
    vectors[index][1] = value
    with pytest.raises(ValueError):
        trial.corrected_inputs(*vectors)


def test_shape_and_precision():
    valid = torch.tensor([-.7, -.9])
    for bad in (valid[:0], valid[:1], valid[:, None], valid.double()):
        with pytest.raises(ValueError):
            trial.corrected_inputs(valid, bad, valid)
    with pytest.raises(ValueError):
        trial.corrected_inputs(*(valid[:0],) * 3)


@pytest.mark.parametrize("size", [1, 3, 5, 9])
def test_live_prefix_only_and_no_new_gradient(size):
    scores = torch.tensor([[2., 1.], [1., 2.], [3., 2.], [1., 1.], [1., 2.8], [float("nan"), 1.]])
    selected = torch.tensor([1, 0, 0, 0, 1])
    visited = []

    def select(ix):
        visited.extend(ix.tolist())
        return (scores[ix],)

    def model(inputs, all_values, bf16):
        assert all_values and not bf16 and not torch.is_grad_enabled()
        return (inputs,)

    lp = scores[:5].log_softmax(1)[torch.arange(5), selected]
    ad = torch.arange(-2, 3, dtype=torch.float32)
    ref, scaled, stats = trial.freeze_policy(model, SimpleNamespace(select=select), selected, lp, ad, size)
    assert visited == list(range(5))
    assert torch.equal(lp, ref) and torch.equal(ad, scaled)
    assert stats["relative_ess"] == 1 and stats["actor_kl"] == stats["outside"] == 0


def test_reject_unreviewed_learner():
    with pytest.raises(ValueError, match="Unreviewed"):
        trial.instrument("pass")


def reviewed_source():
    source = Path(__file__).with_name("ppo_learner.py").read_text(encoding="utf-8")
    if trial.source_sha(source) != trial.REVIEWED:
        pytest.skip("Private learner snapshot required for this historical experiment")
    return source


def test_only_change_surrogate_inputs():
    source = reviewed_source()
    text = trial.instrument(source)
    with pytest.raises(ValueError, match="Unreviewed"):
        trial.instrument(text)
    assert trial.instrument(source.replace("\n", "\r\n")) == text
    assert text.count("policy_base[ix_gpu]") == text.count("policy_advantage[ix_gpu]") == 1
    assert text[text.index("                obj = torch.minimum"):] == source[source.index("                obj = torch.minimum"):]


@pytest.mark.parametrize("lag, change", [(False, False), (True, False), (True, True)])
def test_two_epoch_integration(lag, change):
    """Run the actual learner with tiny deterministic menus and a backfill suffix."""
    from schema10_torch import EMA
    from schema13_model import initialize
    from schema13_torch import Net13
    from test_schema13 import synthetic, load_net
    import numeric

    if numeric.SCHEMA != 13:
        pytest.skip("Use PUBLIC_MODEL_SCHEMA=13")
    src = reviewed_source()
    pristine = {"__name__": "control"}
    candidate = {"__name__": "candidate"}
    exec(compile(src, "ppo_learner.py", "exec"), pristine)
    exec(compile(trial.instrument(src), "candidate.py", "exec"), candidate)
    n = 24
    rows = [synthetic(choices=3 + i % 2, combat=bool(i % 2)) for i in range(n)]
    action = np.arange(n) % 3
    combat = np.arange(n) % 2 == 1
    net = load_net(Net13, initialize(98, width=128, heads=4, layers=4))
    actor_net = copy.deepcopy(net)
    if change:
        with torch.no_grad():
            actor_net.policy_in.mul_(12)
    batch = pristine["GenerationBatch10"](rows, "cpu")
    with torch.no_grad():
        lp, values, macro = pristine["inspect_partition"](
            actor_net, batch.select(np.arange(n)), torch.from_numpy(action)
        )
    target = np.zeros((n, 6), np.float32)
    mask = np.ones_like(target, dtype=bool)

    def prepared(*args, **kwargs):
        a = dict(value=values.numpy(), macro_v=macro.numpy(), macro_target=macro.numpy() + .2,
                 logp=lp.numpy(), action=action, combat=combat, aux_target=target, aux_mask=mask,
                 reward=np.zeros(n), parts=np.zeros((n, 4)), next_v=np.zeros(n),
                 episode_aux=[(rows[0], target[0], mask[0])], done=np.zeros(n, bool),
                 cut=np.zeros(n, bool), step_limit=np.zeros(n, bool))
        ad = np.linspace(-1., 1., n, dtype=np.float32)
        return rows, a, ad, ad * .9

    def run(namespace):
        namespace.update(prepare=prepared, MINIBATCH=12)
        model = copy.deepcopy(net)
        opt = namespace["adam_optimizer"](model.parameters())
        ema = EMA(model)
        rollout = SimpleNamespace(behavior_version=42 - lag, behavior_sha="example")
        data = namespace["update"]({}, 42, model, opt, SimpleNamespace(last={}),
                                   np.random.default_rng(42), ema=ema, diagnostics=True,
                                   rollout=rollout, behavior_net=actor_net)
        return data, [*model.parameters(), *ema.shadow.values()]

    control, original = run(pristine)
    result, actual = run(candidate)
    assert control["minibatch_order_sha256"] == result["minibatch_order_sha256"]
    assert result["optimizer_steps"] == result["ema_steps"] == 4
    assert result["aux_backfill_rows"] == 1
    if lag:
        extra = result.pop("clip_reference")
        assert extra["actor"] == 41 and extra["learner"] == 42 and extra["rows"] == n
    if change:
        assert extra["outside"] > 0
        assert result["loss_mean"] != control["loss_mean"]
        assert any(not torch.equal(p, q) for p, q in zip(original, actual, strict=True))
    else:
        for p, q in zip(original, actual, strict=True):
            torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-5)
        assert result["loss_mean"] == pytest.approx(control["loss_mean"], abs=1e-6)
        if not lag:
            assert control == result
