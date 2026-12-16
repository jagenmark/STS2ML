"""Offline distributional critic gates. No simulator, device or live files."""
from copy import deepcopy
from dataclasses import replace
from functools import partial
import hashlib
import io
import math
import os
import zipfile

import pytest
import torch

from schema14_heads import configure_heads
from schema14_hl_migrate import convert, lift, migrate
from schema14_main import MODE_DLL
from schema14_packed import GpuGeneration
from schema14_pipeline import Pipeline, Plan, _factory
from schema14_training import ScratchTraining
from schema14_value import BINS, HEADS, SIGMA, V_MAX, V_MIN, WEIGHT, ValueBranch, value_spec
from test_schema14_mode import fixture, make_flat, run
from test_schema14_training import assert_identical


def test_integrated_labels_and_lift():
    net = ValueBranch(3, 4, 8, hl_gauss=True)
    t = torch.tensor([-1e20, -2., 0., 1.51, 4., 7.08, 1e20])
    p = net.labels(t)
    assert p.shape == (len(t), BINS) and p.dtype == torch.float32 and (p >= 0).all()
    torch.testing.assert_close(p.sum(1), torch.ones_like(t))
    assert p[0, 0] == p[-1, -1] == 1
    assert p[2, 16].item() == pytest.approx(.5 * math.erf(.25 / (SIGMA * math.sqrt(2))))
    torch.testing.assert_close((p @ net.centers)[1:-1], t[1:-1], atol=4e-6, rtol=0)
    w, b = lift(torch.ones(1, 1), torch.zeros(1))
    logits = t[:, None] @ w.T + b
    means = net.expectation(logits)
    torch.testing.assert_close(means[1:-1], t[1:-1], atol=8e-5, rtol=0)
    assert means[0] == net.centers[0] and means[-1] == net.centers[-1]
    assert V_MIN < means.min() and means.max() < V_MAX


def test_extreme_target_gradient_saturates_through_lifted_head():
    net = ValueBranch(3, 4, 8, hl_gauss=True)
    w, b = lift(torch.ones(1, 1), torch.zeros(1))
    x = torch.tensor([1.5], requires_grad=True)
    grads = []
    for outlier in (20., 1e8):
        logits = x[:, None] @ w.T + b
        ce = WEIGHT * net.cross_entropy(logits, torch.tensor([outlier]))
        gz, gx = torch.autograd.grad(ce, (logits, x))
        assert gz.norm() <= WEIGHT * math.sqrt(2)
        grads.append(gx)
    assert torch.equal(*grads) and 0 < grads[1].norm() < 3
    mse_grad, = torch.autograd.grad(.5 * (x - 1e8).square(), x)
    assert mse_grad.norm() > 1e6 * grads[1].norm()


@pytest.mark.parametrize("macro", [True, False])
def test_bf16_configuration_fp32_distributions_and_inactive_gradients(macro):
    rows, vocab, shape = fixture()
    model = _factory(vocab, 2, shape, True, hl_gauss=True)
    configure_heads(model, True)
    net = model.critic
    assert all(getattr(net, name).bf16 for name in HEADS)
    mask = torch.tensor([macro, macro])
    x = torch.randn(2, shape.width)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        v, c, logits = net(x, mask, private_encoded=torch.zeros_like(x), with_logits=True)
        loss = net.cross_entropy(logits[0], torch.ones_like(v, dtype=torch.bfloat16))
    assert all(t.dtype == torch.float32 for t in (v, c, *logits, loss))
    torch.testing.assert_close((v, c), net.public_values(x, mask), rtol=0, atol=0)
    if macro:
        assert torch.equal(v, c)
    loss.mean().backward()
    assert net.continuation_mlp[2].weight.grad is None
    assert (net.value_mlp[2].weight.grad is None) == macro
    assert (net.value_mlp_m[2].weight.grad is None) != macro


def test_packed_and_dense_targets_losses_and_gradients():
    rows, vocab, shape = fixture()
    rows[3] = replace(rows[3], reward=-1.)  # Avoid nearly zero combat variance.
    model = ScratchTraining(partial(_factory, vocab, 2, shape, True, hl_gauss=True),
                            seed=14, manifest="test").learner
    flat = make_flat(rows, vocab)
    gen = GpuGeneration(flat, "cpu")
    opts = dict(behavior_version=0, batch_size=3, gamma=1, combat_lambda=.95, macro_lambda=.95)
    t = model.targets(rows, **opts)
    packed = model.targets(flat, gpu_gen=gen, **opts)
    torch.testing.assert_close(vars(t), vars(packed), atol=4e-6, rtol=2e-5)
    order = torch.tensor([4, 1, 0, 2, 3])
    a, stats = model.loss(rows, t, order)
    no_policy, ce = model.loss(rows, replace(t, advantage=torch.zeros_like(t.advantage)), order)
    entropy_bonus = torch.where(ce["macro"], .05, .01) * ce["entropy"]
    torch.testing.assert_close(no_policy, WEIGHT * ce["hl_gauss_loss"] - entropy_bonus)
    checks = []
    b, other = model.loss(flat, packed, order, prepared=gen.slice(order), checks=checks)
    assert all(checks)
    torch.testing.assert_close(a, b, atol=4e-6, rtol=2e-5)
    torch.testing.assert_close(stats["hl_gauss_loss"], other["hl_gauss_loss"])
    changed = t.continuation.clone()
    changed[4] = 1000  # Macro row never trains the continuation head.
    assert torch.equal(a, model.loss(rows, replace(t, continuation=changed), order)[0])
    a.mean().backward()
    grads = {k: p.grad for k, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    b.mean().backward()
    torch.testing.assert_close(grads, {k: p.grad for k, p in model.named_parameters()},
                               atol=4e-6, rtol=2e-5)
    for name in HEADS:
        assert grads[f"critic.{name}.2.weight"].norm() > 0
    assert grads["critic.fut_out.weight"].norm() > 0
    with pytest.raises(ValueError, match="Nonfinite"):
        model.loss(rows, replace(t, returns=torch.full_like(t.returns, torch.inf)), order)


def test_migration_adam_ema_logits_and_bit_exact_next_update(tmp_path):
    rows, vocab, shape = fixture()
    factory = partial(_factory, vocab, 2, shape, True)
    old = run(vocab, shape, True)
    old.update(rows)
    old.queues["practice"].append({"seed": 42})
    old.streams[0] = dict(practice={"active": True})
    source = old.checkpoint()
    before = deepcopy(source)
    t = convert(source, factory)
    assert_identical(source, before)
    assert_identical(t, convert(before, factory))
    assert t["value_head"] == value_spec()
    new_factory = partial(factory, hl_gauss=True)
    new = ScratchTraining.resume(new_factory, t, manifest="test")
    assert_identical(new.checkpoint(), t)
    for key in ("behavior", "queues", "streams", "rng", "plan", "stage", "optimizer_steps"):
        assert_identical(t[key], before[key])
    obs = [row.observation for row in rows]
    for branch in ("raw", "ema"):
        a, b = factory(), new_factory()
        a.load_state_dict(source[branch])
        b.load_state_dict(t[branch])
        logits, *values = a(obs)
        actual, *decoded = b(obs)
        assert_identical(logits, actual)
        torch.testing.assert_close(values, decoded, atol=3e-6, rtol=0)
    params = dict(new.learner.named_parameters())
    replaced = []
    for k, p in old.learner.named_parameters():
        if k.startswith("critic.") and ".2." in k:
            assert params[k] not in new.optimizer.state
            replaced.append(k)
        else:
            for branch in ("raw", "ema"):
                assert_identical(t[branch][k], source[branch][k])
            assert_identical(old.optimizer.state[p], new.optimizer.state[params[k]])
    assert len(replaced) == 6
    report = new.update(make_flat(rows, vocab))
    assert report["hl_gauss_loss"] > 0 and math.isfinite(report["loss"])
    assert report["value_outside_rows"] == report["continuation_outside_rows"] == 0
    for name in replaced:
        state = new.optimizer.state[params[name]]
        assert state["step"] == 2 and state["exp_avg"].shape == params[name].shape
        assert state["exp_avg_sq"].isfinite().all() and state["exp_avg_sq"].sum() > 0
    path = tmp_path / "test.pt"
    torch.save(new.checkpoint(), path)
    copy = ScratchTraining.resume(new_factory, torch.load(path, weights_only=True), manifest="test")
    rows = [replace(r, behavior_version=1) for r in rows]
    assert new.update(rows) == copy.update(rows)
    assert_identical(new.checkpoint(), copy.checkpoint())
    with pytest.raises(ValueError, match="value head"):
        ScratchTraining.resume(factory, t, manifest="test")
    with pytest.raises(ValueError, match="scalar source"):
        convert(t, factory)
    t["value_head"]["sigma"] *= 2
    with pytest.raises(ValueError, match="value head"):
        ScratchTraining.resume(new_factory, t, manifest="test")
    source["optimizer"]["param_groups"][0]["params"].reverse()
    with pytest.raises(ValueError, match="Adam"):
        convert(source, factory)


@pytest.mark.skipif(not MODE_DLL.exists(), reason="Private mode DLL required")
def test_offline_pipeline_migration_archive_and_resume(tmp_path):
    from schema14_ema_archive import load_ema, save_ema
    from schema14_report import value_reader
    from schema14_tensor import build_vocab
    from schema14_actions import encode_actions
    from schema14_public import encode_public
    from test_schema14_pipeline import Lane
    from schema14_pipeline import Shape

    frame = Lane().reset("test")
    public = encode_public(frame.state)
    vocab = build_vocab([(public, encode_actions(frame.state, frame.actions, public))])
    options = dict(mode_emb=True, dll=MODE_DLL, shape=Shape(32, 2, 4, 64), seed=14,
                   private_vocab=("ENCOUNTER.A",), capture_private=True, vocab=vocab,
                   runtime_id="fixture", plan=Plan(initial_rows=8, effective_rows=4, micro_rows=2))
    original = Pipeline([Lane(), Lane()], **options)
    original.run_block(2)
    src, dst = tmp_path / "v2.pt", tmp_path / "converted.pt"
    original.save(src)
    kwargs = dict(manifest=original.manifest)
    assert migrate(src, dst, **kwargs) == 2
    with pytest.raises(FileExistsError):
        migrate(src, dst, **kwargs)
    with pytest.raises(ValueError, match="offline"):
        migrate(tmp_path / "public-ppo-schema14-v114-main" / "v2.pt", dst, **kwargs)
    with pytest.raises(ValueError, match="value head"):
        Pipeline([Lane(), Lane()], resume=dst, **options)
    new = Pipeline([Lane(), Lane()], resume=dst, hl_gauss=True, **options)
    t = new.run.checkpoint()
    c = new.contract
    assert_identical(t["streams"], original.run.streams)
    report = dict(schema=14, checkpoint="v2", timestamp=123, games=192, weights="ema",
                  manifest=new.manifest, decisions=t["decisions"], half_life=t["plan"]["half_life"])
    path = save_ema(tmp_path / "archive", c, t, report)
    slim = load_ema(path)["training"]
    x, mask = torch.randn(3, 32), torch.tensor([True, False, True])
    torch.testing.assert_close(value_reader(c, original.run.checkpoint()).public_values(x, mask),
                               value_reader(c, slim).public_values(x, mask), atol=4e-6, rtol=0)
    assert new.step()["hl_gauss_loss"] > 0
    new.save(tmp_path / "v3.pt")
    resumed = Pipeline([Lane(), Lane()], resume=tmp_path / "v3.pt", hl_gauss=True, **options)
    assert new.step() == resumed.step()
    assert_identical(new.run.checkpoint(), resumed.run.checkpoint())
    invalid = torch.load(src, weights_only=True)
    invalid["training"]["streams"][0]["step"] += 1
    torch.save(invalid, src)
    with pytest.raises(ValueError, match="source stream"):
        migrate(src, tmp_path / "bad.pt", **kwargs)
    assert not (tmp_path / "bad.pt").exists()


@pytest.mark.skipif(not os.getenv("S14_HL_ARCHIVE"), reason="Offline v14592 EMA zip required")
@torch.no_grad()
def test_archived_ema_on_public_menus(monkeypatch):
    from schema14_actions import encode_actions
    from schema14_main import MODE_MANIFEST
    from schema14_native import NativeActor
    from schema14_pipeline import Shape
    from schema14_public import encode_public
    from schema14_report import value_reader
    from schema14_tensor import collate_public
    from test_schema14_integration import archived_menus

    with zipfile.ZipFile(os.environ["S14_HL_ARCHIVE"]) as archive:
        data = archive.read("ema-archive/v14592.pt")
    assert hashlib.sha256(data).hexdigest() == "4f032a5a5bb23244e2398c2e091eb660bf750ef78a4b1c791ba6cbd9d4fe3bcd"
    saved = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    c, t = saved["contract"], saved["training"]
    assert t["manifest"] == MODE_MANIFEST
    assert hashlib.sha256(MODE_DLL.read_bytes()).hexdigest() == c["dll"]
    with torch.device("meta"):
        actor = _factory(c["vocab"], len(c["private_vocab"]), Shape(), True).actor
    weights = {k.removeprefix("actor."): v for k, v in t["ema"].items() if k.startswith("actor.")}
    native = NativeActor(MODE_DLL, actor.trunk, actor.policy, behavior=weights)
    before = value_reader(c, t)
    ema = dict(t["ema"])
    for head in HEADS:
        w, b = (f"critic.{head}.2.{part}" for part in ("weight", "bias"))
        ema[w], ema[b] = lift(ema[w], ema[b])
    after = value_reader(c, dict(ema=ema, value_head=value_spec()))
    pairs = []
    for state, actions in archived_menus(monkeypatch):
        public = encode_public(state)
        pairs.append((public, encode_actions(state, actions, public)))
    assert len(pairs) == 586
    errors = []
    for start in range(0, len(pairs), 16):
        batch = collate_public(pairs[start:start+16], c["vocab"])
        context = torch.from_numpy(native.forward(batch)["context"])
        old = torch.stack(before.public_values(context, batch["macro"]))
        new = torch.stack(after.public_values(context, batch["macro"]))
        errors.append((old - new).abs())
    error = torch.cat(errors, dim=1)
    print("v14592 public max absolute error", error.amax(1).tolist())
    assert error.max() < 1e-4
