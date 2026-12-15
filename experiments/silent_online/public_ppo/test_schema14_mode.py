"""Two-mode release gates. Synthetic and archived public menus, no simulator or GPU."""
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from functools import partial
import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from schema14_collect import FrozenBehavior, _digest, _sample
from schema14_main import DLL, MODE_DLL
from schema14_mode_migrate import KEY, extend, verify
from schema14_native import NativeActor
from schema14_packed import Encoder, GpuGeneration, compact
from schema14_pipeline import Shape, _factory
from schema14_rows import Decision
from schema14_shard import FlatBatch, decode_flat, encode
from schema14_tensor import build_vocab, collate_public
from schema14_training import Plan, ScratchTraining
from test_schema14_learner import observation


def fixture():
    rows = []
    for mode in (0, 1):
        a, b, cut = [observation(i, False, lane=mode, future=(1, 2)) for i in range(3)]
        for o in (a, b, cut):
            o.public["mode"] = mode
        rows.extend([Decision(a, 0, 0, -1.2, 0.), Decision(b, 1, 0, -1.1, .2, cut_successor=cut)])
    macro = observation(0, True, lane=2)
    macro.public["mode"] = 1
    rows.append(Decision(macro, 1, 0, -.5, .4, terminal=True))
    vocab = build_vocab([(r.observation.public, r.observation.actions) for r in rows])
    return rows, vocab, Shape(width=16, layers=1, heads=2, ffn=32)


def make_flat(rows, vocab):
    encoder = Encoder(vocab)

    def pack(o):
        return compact(o, encoder(o.public, o.actions)) if o else None

    shards = []
    for lane, collection in enumerate((rows[:2], rows[2:4], rows[4:])):
        data = [replace(r, observation=pack(r.observation), cut_successor=pack(r.cut_successor))
                for r in collection]
        payload = encode(data, dict(lane=lane, last_version=0, manifest="test"))
        shards.append(decode_flat(payload, lane, 0, "test")[0])
    return FlatBatch(shards)


def run(vocab, shape, mode):
    factory = partial(_factory, vocab, 2, shape, mode)
    return ScratchTraining(factory, seed=14, manifest="test", plan=Plan(
        initial_rows=5, effective_rows=5, micro_rows=3))


def test_same_combat_different_mode_all_three_gradients():
    rows, vocab, shape = fixture()
    obs = [rows[i].observation for i in (0, 2, 4)]
    legacy = run(vocab, shape, False).learner
    learner = run(vocab, shape, True).learner
    torch.testing.assert_close(learner(obs), legacy(obs), atol=0, rtol=0)
    table = learner.actor.trunk.mode_emb.weight
    assert not table.count_nonzero()
    with torch.no_grad():
        table[0].copy_(torch.linspace(-1., 1., shape.width))
        table[1].fill_(.25)
        learner.critic.fut_out.weight.normal_()
    logits, value, continuation = learner(obs)
    assert not torch.equal(logits[0].log_softmax(0), logits[1].log_softmax(0))
    assert value[0] != value[1] and continuation[0] != continuation[1]
    assert continuation[2] == value[2]
    for i in range(2):
        for loss in (logits[i].log_softmax(0)[0], value[i], continuation[i]):
            grad, = torch.autograd.grad(loss, table, retain_graph=True)
            assert grad[i].norm() > 0 and not grad[1-i].count_nonzero()
    changed = [replace(o, future_ids=(2, 2), future_slots=(0, 0)) for o in obs]
    other, new_value, _ = learner(changed)
    torch.testing.assert_close(logits, other, atol=0, rtol=0)
    assert not torch.equal(new_value, value)


@pytest.mark.parametrize("compiled", [False, True])
def test_packed_targets_cuts_ppo_and_gradient(compiled):
    rows, vocab, shape = fixture()
    learner = run(vocab, shape, True).learner
    with torch.no_grad():
        learner.actor.trunk.mode_emb.weight.normal_()
    other = deepcopy(learner)
    flat = make_flat(rows, vocab)
    assert flat.mode.tolist() == [0, 0, 1, 1, 1, 0, 1]
    gen = GpuGeneration(flat, "cpu")
    if not compiled:
        gen._slice_c = None
    elif gen._slice_c is None:
        pytest.skip("Install the source-matched slicer")
    opts = dict(behavior_version=0, batch_size=3, gamma=1, combat_lambda=.95, macro_lambda=.95)
    expected = learner.targets(rows, **opts)
    targets = other.targets(flat, gpu_gen=gen, **opts)
    torch.testing.assert_close(vars(targets), vars(expected), atol=3e-6, rtol=2e-5)
    order = torch.tensor([3, 0, 2, 4, 1])
    a, _ = learner.loss(rows, expected, order)
    checks = []
    b, _ = other.loss(flat, targets, order, prepared=gen.slice(order), checks=checks)
    assert all(checks)
    torch.testing.assert_close(a, b, atol=3e-6, rtol=2e-5)
    a.mean().backward()
    b.mean().backward()
    torch.testing.assert_close(learner.actor.trunk.mode_emb.weight.grad,
                               other.actor.trunk.mode_emb.weight.grad, atol=2e-6, rtol=2e-5)
    flat.mode[-1] = 0
    with pytest.raises(ValueError, match="successor"):
        flat.validate(0)


def test_adam_remap_by_name_restart_and_lag():
    rows, vocab, shape = fixture()
    old = run(vocab, shape, False)
    old.update(rows)
    state = old.checkpoint()
    before = deepcopy(state)
    invalid = deepcopy(state)
    invalid["optimizer"]["param_groups"][0]["params"].reverse()
    with pytest.raises(ValueError, match="Adam parameter IDs"):
        extend(invalid, vocab, 2, shape)
    extend(state, vocab, 2, shape)
    factory = partial(_factory, vocab, 2, shape, True)
    new = ScratchTraining.resume(factory, state, manifest="test")
    verify(state, new.checkpoint())
    named = dict(new.learner.named_parameters())
    for name, old_param in old.learner.named_parameters():
        verify(old.optimizer.state[old_param], new.optimizer.state[named[name]])
    assert named[KEY] not in new.optimizer.state
    for branch in ("raw", "ema", "behavior"):
        key = KEY.removeprefix("actor.") if branch == "behavior" else KEY
        assert not state[branch][key].count_nonzero()
        verify(before[branch], {k: v for k, v in state[branch].items() if k != key})
    obs = [r.observation for r in rows]
    torch.testing.assert_close(old.learner(obs), new.learner(obs), atol=0, rtol=0)
    new.update(rows)
    assert named[KEY].count_nonzero() and new.ema[KEY].count_nonzero()
    assert not new.behavior["trunk.mode_emb.weight"].count_nonzero()
    restored = ScratchTraining.resume(factory, new.checkpoint(), manifest="test")
    rows = [replace(r, behavior_version=1) for r in rows]
    assert new.update(rows) == restored.update(rows)
    verify(new.checkpoint(), restored.checkpoint())


@pytest.mark.skipif(not MODE_DLL.exists(), reason="Private mode DLL required")
def test_native_overlap_policy_and_publication():
    from schema14_cpu import configure
    from schema14_gfx import public_weights
    from schema14_workers import _load, _panel, overlap_extension
    from test_schema14_native import examples
    pairs = list(examples())
    pairs += [deepcopy(pairs[0])]
    pairs[-1][0]["mode"] = 0
    vocab = build_vocab(pairs)
    batch = collate_public(pairs, vocab)
    before = run(vocab, Shape(), False).learner.actor
    after = run(vocab, Shape(), True).learner.actor
    legacy = NativeActor(DLL, before.trunk, before.policy)
    actor = NativeActor(MODE_DLL, after.trunk, after.policy)
    with pytest.raises(ValueError, match="ABI"):
        NativeActor(DLL, after.trunk, after.policy)
    with pytest.raises(ValueError, match="mode"):
        actor.forward(dict(batch, mode=torch.tensor([0, 1, 2])))
    with pytest.raises(ValueError, match="keys"):
        actor.forward(dict(batch, future_ids=torch.ones(3)))
    for k, x in legacy.forward(batch).items():
        np.testing.assert_array_equal(x, actor.forward(batch)[k])
    encoder = Encoder(vocab)
    if os.getenv("S14_TEST_CPU_BUNDLE"):
        configure(encoder, vocab, os.environ["S14_TEST_CPU_BUNDLE"], single=True)
    for pair in pairs:
        old = legacy.encode_and_score(encoder, *pair)[1]
        new = actor.encode_and_score(encoder, *pair)[1]
        assert old.tobytes() == new.tobytes()
        assert _sample(old, np.random.default_rng(42)) == _sample(new, np.random.default_rng(42))
    with torch.no_grad():
        after.trunk.mode_emb.weight[0].copy_(torch.linspace(-.5, .5, 256))
        after.trunk.mode_emb.weight[1].fill_(.125)
        context, expected = after(batch)
    actor = NativeActor(MODE_DLL, after.trunk, after.policy)
    frozen = FrozenBehavior(actor, 7, "test", _digest(vocab))
    with _panel(frozen) as panel, _load(panel, MODE_DLL, len(vocab), actor.config,
                                       "test", frozen.vocab_hash) as worker:
        result = worker.actor.forward(batch)
        torch.testing.assert_close(torch.from_numpy(result["context"]), context, atol=1e-5, rtol=0)
        torch.testing.assert_close(torch.from_numpy(result["logits"]), expected, atol=1e-5, rtol=0)
        data, offsets = public_weights(worker.actor)
        start = offsets["mode_emb.weight"] // 4
        np.testing.assert_array_equal(data[start:start+512].reshape(2, 256),
                                      after.trunk.mode_emb.weight.detach().numpy())
        with closing(overlap_extension().Scorer(worker.actor)) as queue:
            for pair in pairs:
                x, logits = worker.actor.encode_and_score(encoder, *pair)
                menu = SimpleNamespace(batch=x, forced=None)
                token = queue.start(worker.actor, menu)
                actual, = queue.finish([(0, menu, token)])
                assert logits.tobytes() == actual.tobytes()
                assert logits.tobytes() == worker.actor.forward(x)["logits"].tobytes()


@pytest.mark.skipif(not MODE_DLL.exists() or not os.getenv("S14_TEST_CPU_BUNDLE"),
                    reason="Private opt4 release gate")
def test_real_worker_restores_practice_cut_and_full_game(monkeypatch):
    from schema14_practice import RULE
    from schema14_selection import SELECTOR
    from test_schema14_cpu import fixture_vocab, _job
    import schema14_workers as workers
    vocab = fixture_vocab()
    actor = run(vocab, Shape(), True).learner.actor
    with torch.no_grad():
        actor.trunk.mode_emb.weight[0].fill_(.5)
    frozen = FrozenBehavior(NativeActor(MODE_DLL, actor.trunk, actor.policy), 7, "fixture", _digest(vocab))
    contract = dict(vocab=vocab, seed=41, private_vocab=("ENCOUNTER.A",), capture_private=True,
                    shape=dict(vars(Shape()), mode_emb=True), dll=hashlib.sha256(MODE_DLL.read_bytes()).hexdigest())
    for key, value in dict(PRACTICE=RULE, RESTORE="1", SELECTOR=SELECTOR, SINGLE="1",
                           GROUP_CACHE="1", OVERLAP_NATIVE="1", CPU=os.environ["S14_TEST_CPU_BUNDLE"]).items():
        monkeypatch.setenv("STS2_S14_" + key, value)
    real = workers.encode
    seen = []

    def observe(rows, stream):
        modes = [r.observation.public["mode"] for r in rows]
        assert modes.count(0) == stream["practice_counts"][0]
        if rows[-1].cut_successor:
            assert rows[-1].cut_successor.public["mode"] == modes[-1]
        seen.append((stream["lane"], modes))
        return real(rows, stream)

    monkeypatch.setattr(workers, "encode", observe)
    _, streams = _job(MODE_DLL, contract, frozen, {}, 1, 43)
    assert streams[0]["practice"]["active"]
    assert seen[0][0] == 0 and set(seen[0][1]) == {0, 1}
    assert all(set(m) == {1} for i, m in seen if i != 0)
    seen.clear()
    expected = _job(MODE_DLL, contract, frozen, streams, 2, 13)
    assert seen[0][1][0] == 0
    monkeypatch.setenv("STS2_S14_OVERLAP_NATIVE", "0")
    assert _job(MODE_DLL, contract, frozen, streams, 2, 13) == expected


@pytest.mark.skipif(not os.getenv("S14_MODE_SOURCE"), reason="Offline migration pair required")
@torch.no_grad()
def test_checkpoint_pair_on_archived_menus(monkeypatch):
    from schema14_cpu import configure
    from schema14_main import actor_dll
    from schema14_mode_migrate import identity
    from schema14_report import value_reader
    from test_schema14_integration import archived_menus

    control, treatment = [torch.load(os.environ[key], mmap=True, weights_only=True, map_location="cpu")
                          for key in ("S14_MODE_SOURCE", "S14_MODE_COPY")]
    original, converted = control["training"], treatment["training"]
    assert original["version"] == converted["version"]
    for field in ("version", "decisions", "optimizer_steps", "behavior_version", "rng", "queues"):
        verify(original[field], converted[field])
    for i, stream in original["streams"].items():
        def payload(d):
            assert d["sha256"] == _digest({k: v for k, v in d.items() if k != "sha256"})
            return {k: v for k, v in d.items() if k not in ("sha256", "manifest")}
        verify(payload(stream), payload(converted["streams"][i]))
    for branch in ("raw", "ema", "behavior"):
        key = KEY.removeprefix("actor.") if branch == "behavior" else KEY
        assert not converted[branch][key].count_nonzero()
        verify(original[branch], {k: v for k, v in converted[branch].items() if k != key})
    encoder = Encoder(original["vocab"])
    configure(encoder, original["vocab"], os.environ["S14_TEST_CPU_BUNDLE"], single=True)
    examples, counts = [], {False: 0, True: 0}
    for state, actions in archived_menus(monkeypatch):
        if state["decision"] not in ("combat_play", "card_reward") or len(actions) < 2:
            continue
        macro = state["decision"] == "card_reward"
        if counts[macro] == 8:
            continue
        public = encoder.compiled.encode_public(json.loads(json.dumps(state)))
        menu = encoder.encode_actions(state, actions, public)
        for mode in ((1,) if macro else (0, 1)):
            examples.append(encoder(dict(public, mode=mode), menu))
        counts[macro] += 1
        if min(counts.values()) == 8:
            break
    assert len(examples) == 24
    for branch in ("raw", "ema", "behavior"):
        outputs = []
        for state in (control, treatment):
            c, t = state["contract"], state["training"]
            assert identity(c) == t["manifest"]
            dll = actor_dll(t["manifest"])
            assert c["dll"] == hashlib.sha256(dll.read_bytes()).hexdigest()
            with torch.device("meta"):
                template = _factory(c["vocab"], len(c["private_vocab"]), Shape(),
                                    c["shape"].get("mode_emb", False))
            public = t[branch] if branch == "behavior" else {
                k.removeprefix("actor."): v for k, v in t[branch].items() if k.startswith("actor.")}
            actor = NativeActor(dll, template.actor.trunk, template.actor.policy, behavior=public)
            critic = value_reader(c, {"ema": t[branch]}) if branch != "behavior" else None
            rng = np.random.default_rng(42)
            results = []
            for batch in examples:
                out = actor.forward(batch)
                logits = actor._score_encoded(batch)
                assert logits.tobytes() == out["logits"].tobytes()
                row = [out["context"].tobytes(), logits.tobytes(), int(logits.argmax()), _sample(logits, rng)]
                if critic is not None:
                    row.extend(critic(torch.from_numpy(out["context"]), torch.from_numpy(batch["macro"]),
                                      future_ids=torch.tensor([[1]]), future_slots=torch.tensor([[0]])))
                results.append(row)
            outputs.append(results)
            del actor, critic
        verify(*outputs)


def test_decision_mode_is_episode_state_not_lane_domain_or_recipe():
    from schema14_collect import Collector
    from test_schema14_collect import Fixture, _example, _frame
    vocab = build_vocab([_example(_frame(i)) for i in (0, 1)])
    c = Collector(Fixture(), lane=0, seed=111, vocab=vocab, manifest="test")
    c._reset()
    c._frame, c._step = _frame(1), 1
    for active, second, expected in ((None, None, 1), ({"human_source": "test"}, None, 0),
                                     ({"chain": True}, None, 0), ({"chain": True}, {}, 0),
                                     (None, None, 1)):
        c.practice = SimpleNamespace(active=active, second=second, reserved=True)
        for encoder in (None, Encoder(vocab)):
            obs, batch, _ = c._observe(encoder)
            assert not obs.public["macro"] and obs.public["mode"] == expected
            assert batch["mode"].tolist() == [expected]
            assert not {"human_source", "chain", "future_ids", "future_slots"} & batch.keys()


@pytest.mark.skipif(not MODE_DLL.exists(), reason="Private mode DLL required")
def test_flat_pipeline_counts_exclude_cuts_and_reject_mismatch():
    from schema14_pipeline import Pipeline
    rows, vocab, shape = fixture()
    pipeline = Pipeline(1, remote=True, dll=MODE_DLL, vocab=vocab, seed=14, private_vocab=("a", "b"),
                        shape=shape, runtime_id="test", mode_emb=True,
                        plan=Plan(initial_rows=5, effective_rows=5, micro_rows=3))
    def batch(*_):
        return make_flat(rows, vocab), {0: dict(practice_counts=[count, 0])}, 0
    pipeline._collect = batch
    count = 2
    receipts = []
    pipeline.step(on_update=receipts.append)
    result, = receipts
    assert (result["mode_full_rows"], result["mode_full_combat_rows"],
            result["practice_rows"], result["mode_practice_rows"]) == (3, 2, 2, 2)
    assert result["mode_emb"] and result["mode_distance"] > 0
    count = 3
    with pytest.raises(ValueError, match="practice rows"):
        pipeline.step()
    assert pipeline.run.version == 1
