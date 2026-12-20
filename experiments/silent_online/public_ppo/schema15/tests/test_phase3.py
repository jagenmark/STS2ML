"""CPU-only Phase 3 tests. No live checkpoint, collection or paired games."""

from collections import Counter
from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from schema14_env import Action, Frame, _codec
from schema14_calc import vocabulary
from schema14_macro import MapMemory
from schema14_private import from_initial_save

from .. import distill_collect as collect, distill_shards as ds
from .. import distill_train as train, distill_eval as screen
from ..coverage_gate import panel
from ..packed_model import PackedSchema15Model
from ..native_actor import NativeActor
from .fixtures import fight, event, view


@pytest.fixture(scope="module", autouse=True)
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield
    torch.set_num_threads(previous)


TEACHERS = [dict(hash="1" * 64, weight=1.0)]
TRAIN = "S15_FIT_00000001"
VAL = "S15_FIT_00000000"


def example(macro=False, *, single=False, valid=True, seed=TRAIN):
    d = view(event() if macro else fight())
    d = replace(d, bindings=tuple(Action(a.kind, a.args) for a in d.bindings))
    if single:
        d = replace(d, **{k: getattr(d, k)[:1] for k in ("menu", "refs", "bindings", "event_bias")})
    n = 1 if macro else 2
    probs = torch.randn(n, 56).softmax(-1).numpy()
    return ds.Row(
        d,
        seed,
        seed,
        0,
        0,
        None,
        0,
        0,
        torch.randn(len(d.menu)).log_softmax(0).numpy(),
        np.full(n, 3.0, dtype="f"),
        ((1, 2), (0, 1)) if valid else (),
        probs if valid else None,
        probs @ ds.CENTERS if valid else None,
    )


def test_seeds_and_inherited_split(tmp_path):
    checksum = ds.freeze_seeds(tmp_path)
    assert checksum == ds.freeze_seeds(tmp_path)
    panels = ds.read(tmp_path / "seeds.json")["panels"]
    assert {k: len(v) for k, v in panels.items()} == dict(
        block1=192, block2=192, safety=192, monitoring=192, final=1024
    )
    held = sum(panels.values(), [])
    assert len(set(held)) == len(held)
    for seed in held + [f"S14_EVAL_{i:07d}" for i in range(192)]:
        with pytest.raises(ValueError):
            ds.split(seed, seed, "FIT")
    for stream in ("FIT", "SIZE"):
        seeds = [f"S15_{stream}_{i:08d}" for i in range(1000)]
        assert Counter(ds.split(s, s, stream) for s in seeds) == dict(train=950, validation=50)
    r = example()
    opening = replace(r, decision=replace(r.decision, mode=0), opening="a" * 64)
    opening.validate(ds.header(TEACHERS, "FIT", "train"))
    with pytest.raises(ValueError):
        replace(opening, seed=VAL).validate(ds.header(TEACHERS, "FIT", "validation"))
    with pytest.raises(ValueError):
        opening.validate(ds.header(TEACHERS, "FIT", "validation"))
    (tmp_path / "seeds.json").write_text("{}")
    with pytest.raises(ValueError):
        ds.freeze_seeds(tmp_path)


def test_arch16_replay_and_sparse_estimate():
    """Size real public trees with synthetic, deliberately uncorrelated 56-bin labels."""
    vocab, _ = vocabulary()
    enc = collect.Encoder(vocab)
    collect.configure(enc, vocab, ds.bundle.ROOT / "perf06-s14-20261216-opt4-mode")
    teacher = SimpleNamespace(encoder=enc, contract=dict(vocab=vocab, private_vocab=("EVENT.A",)))
    env = SimpleNamespace(
        sequence_state=lambda s: r["state"],
        event_state=lambda s: r["state"],
        route_facts=lambda f: f,
    )
    dual = collect.Dual(env, teacher)
    dual.control._record = from_initial_save(None, lane=0, trajectory=0, vocab=("EVENT.A",))
    samples = []
    rng = np.random.default_rng(99)
    h = ds.header(TEACHERS, "FIT", "train")
    for i, r in enumerate(panel()):
        if not r["teacher"]["steps"] or i == 0:
            env.macro_memory = MapMemory()
            dual.cache = collect.Addresses(_codec().json.encode, enc.encode_actions)
        env.source = r["source"]
        frame = Frame(**dict(r["teacher"], actions=r["actions"]))
        obs, b, d = dual.observe(frame)
        env.macro_memory.advance(frame.state, frame.actions[r["pick"]], r["after"])
        n = 1 if d.macro else 2
        probs = rng.random((n, 56), dtype="f")
        probs /= probs.sum(1, keepdims=True)
        lp = torch.randn(len(d.menu)).log_softmax(0).numpy()
        samples.append(
            ds.Row(
                d,
                TRAIN,
                TRAIN,
                0,
                i,
                None,
                0,
                0,
                lp,
                rng.random(n, dtype="f"),
                ((1, 2), (0, 1)),
                probs,
                probs @ ds.CENTERS,
            )
        )
    data = ds.encode(samples, h)
    estimate = ds.estimate([dict(rows=len(samples), bytes=len(data))])
    print("Synthetic targets on frozen panel", len(samples), estimate)
    assert 0 < estimate["gib_5m"] < 8
    for a, b in zip(samples, ds.decode(data, h), strict=True):
        assert a.decision == b.decision
        for key in ("public", "probs", "privileged", "logp"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


def test_alignment_rejects_drift():
    d = example().decision
    actions = d.bindings
    refs = {("address", i): i for i in range(len(d.board))}
    obs = SimpleNamespace(
        actions=dict(bindings=actions, refs=d.refs), public=dict(mode=1, macro=False, refs=refs)
    )
    batch = dict(refs=d.refs, macro=[False], mode=[1])
    collect.align(actions, obs, batch, d, refs, 1)
    for bad in (
        dict(mode=[0]),
        dict(legal=[False] * len(actions)),
        dict(event_bias=[1] * len(actions)),
        dict(refs=d.refs[:-1]),
    ):
        with pytest.raises(ValueError):
            collect.align(actions, obs, batch | bad, d, refs, 1)
    with pytest.raises(ValueError):
        collect.align(actions[::-1], obs, batch, d, refs, 1)
    with pytest.raises(ValueError):
        collect.align(actions, obs, batch, replace(d, mode=0), refs, 1)
    with pytest.raises(ValueError):
        collect.align(actions, obs, batch, d, {k: i + 1 for k, i in refs.items()}, 1)


def test_ensemble_and_integrity():
    h = ds.header(
        [
            dict(hash="1" * 64, weight=dict(combat=0.7, macro=0.3)),
            dict(hash="2" * 64, weight=dict(combat=0.3, macro=0.7)),
        ],
        "FIT",
        "train",
    )
    a = example(True)
    b = replace(example(True), teacher_id=1, public=a.public + 1)
    mixed = ds.ensemble([a, b], h)
    np.testing.assert_allclose(
        np.exp(mixed.logp), 0.3 * np.exp(a.logp) + 0.7 * np.exp(b.logp), rtol=1e-6
    )
    for key in ("public", "probs", "privileged"):
        np.testing.assert_allclose(
            getattr(mixed, key), 0.3 * getattr(a, key) + 0.7 * getattr(b, key), atol=2e-6
        )
    with pytest.raises(ValueError):
        ds.ensemble(
            [a, replace(b, decision=replace(b.decision, bindings=b.decision.bindings[::-1]))], h
        )
    with pytest.raises(ValueError):
        ds.header([dict(hash="1" * 64, weight=dict(combat=1, macro=0))], "FIT", "train")
    with pytest.raises(ValueError):
        ds.ensemble([a, a], h)
    data = ds.encode([mixed, example(single=True, valid=False)], h)
    with pytest.raises(ValueError, match="checksum"):
        list(ds.decode(data[:-1], h))
    with pytest.raises(ValueError, match="header"):
        list(ds.decode(data, ds.header(TEACHERS, "FIT", "train")))
    with pytest.raises(ValueError):
        ds.encode([replace(a, logp=a.logp + 1)], h)


def test_exact_losses_counts_and_masks():
    rows = [example(), example(True), example(single=True), example(valid=False)]
    batch, labels = train.pack(rows, "cpu")
    b = batch.public
    counts = train.counts(rows)
    assert counts.tolist() == [2, 1, 3, 1, 3, 2, 1, 2]
    logits = torch.randn_like(labels[0], requires_grad=True)
    z = torch.randn(4, 2, 56, requires_grad=True)
    public = torch.randn_like(z, requires_grad=True)
    centers = torch.from_numpy(ds.CENTERS)
    t = train.sums(logits, z, public, centers, b.legal, b.macro, batch.private[0].any(1), labels)
    loss = train.objective(t, counts)
    policy = []
    for i, r in enumerate(rows):
        lt = torch.tensor(r.logp)
        policy.append((lt.exp() * (lt - logits[i, : len(lt)].log_softmax(0))).sum())
    ce = []
    mse = []
    for ids, j in (([0, 2, 3], 0), ([1], 0), ([0, 2, 3], 1)):
        ce.append(
            torch.stack(
                [
                    -(torch.tensor(rows[i].probs[j]) * z[i, j].log_softmax(0)).sum()
                    for i in ids
                    if rows[i].private
                ]
            ).mean()
        )
        mse.append(
            torch.stack(
                [((public[i, j].softmax(0) @ centers) - rows[i].public[j]).square() for i in ids]
            ).mean()
        )
    expected = (policy[0] + 2 * policy[1] + policy[3]) / 4 + 0.1 * sum(ce) / 3 + 0.1 * sum(mse) / 3
    torch.testing.assert_close(loss, expected)
    metrics = train.report(t.detach().numpy(), counts)
    for key, kl in zip(train.DOMAINS, ((policy[0] + policy[3]) / 2, policy[1]), strict=True):
        m = metrics["policy"][key]
        assert m["kl"] == pytest.approx(m["ce"] - m["entropy"], abs=1e-6)
        assert m["kl"] == pytest.approx(kl.item(), abs=1e-6)
    loss.backward()
    assert logits.grad[2].count_nonzero() == 0
    assert public.grad[2].count_nonzero() > 0 and z.grad[2].count_nonzero() > 0
    assert (
        z.grad[3].count_nonzero()
        == public.grad[1, 1].count_nonzero()
        == z.grad[1, 1].count_nonzero()
        == 0
    )
    assert public.grad[3].count_nonzero() > 0
    assert not train.report(np.zeros(16), np.zeros(8, int))["passed"]


def test_private_gradient_timing_and_microbatch_aggregation():
    rows = [example(), example(True), example(single=True, valid=False)]
    model = PackedSchema15Model(train.SHAPES_BY_NAME[ds.DEFAULT])
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    n = train.counts(rows)
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        batch, labels = train.pack(rows, "cpu")
        out = model.critic
        pooled = out.pool(*batch.private)
        pooled.retain_grad()
        policy = model.policy(batch.public)
        macro = batch.public.macro
        z = torch.stack(out(policy.context, macro, pooled), 1)
        public = torch.stack(out(policy.context, macro), 1)
        t = train.sums(
            policy.logits,
            z,
            public,
            out.centers,
            batch.public.legal,
            macro,
            batch.private[0].any(1),
            labels,
        )
        loss = train.objective(t, n)
        with torch.no_grad():
            separate = sum(
                train.objective(train.terms(model, *train.pack([r], "cpu")), n) for r in rows
            )
            torch.testing.assert_close(separate, loss, atol=2e-6, rtol=2e-6)
        loss.backward()
        assert out.fut_out.weight.grad.norm() > 0
        assert bool(pooled.grad.norm() > 0) == bool(i)
        opt.step()


def test_training_export_and_screen(tmp_path):
    seeds = ds.freeze_seeds(tmp_path)
    folder = tmp_path / "fit"
    folder.mkdir()
    items = {}
    torch.manual_seed(train.SEED)
    teacher = PackedSchema15Model(train.SHAPES_BY_NAME[ds.DEFAULT])
    for part, seed in (("train", TRAIN), ("validation", VAL)):
        rows = [example(i % 2 == 1, seed=seed) for i in range(4)]
        batch, _ = train.pack(rows, "cpu")
        with torch.no_grad():
            p, z = teacher(batch)
            for i, r in enumerate(rows):
                n = len(r.public)
                probs = torch.stack(z, 1)[i, :n].softmax(-1).numpy()
                rows[i] = replace(
                    r,
                    step=i,
                    logp=p.logits[i, : len(r.logp)].log_softmax(0).numpy(),
                    public=probs @ ds.CENTERS,
                    probs=probs,
                    privileged=probs @ ds.CENTERS,
                )
        items[part] = [ds.save_shard(folder, ds.header(TEACHERS, "FIT", part), 0, rows)]
    ds.write_json(
        folder / "index.json",
        dict(
            contract=ds.contract(),
            seeds=seeds,
            stream="FIT",
            teachers=TEACHERS,
            items=items,
            stats=dict(rows=8),
        ),
    )
    result = train.train(tmp_path, passes=1, effective=2, micro=1)
    assert result["steps"] == 2
    screen.check_offline(result["metrics"])
    out = tmp_path / ("student-" + ds.DEFAULT)
    for name, value in result["files"].items():
        assert ds.sha(out / "rollback" / name) == value
        if name.endswith(".bin"):
            native = NativeActor((out / name).read_bytes())
            assert native.shape == (4, 256, 768)
            pred = native.predict([rows[0].decision])
            assert pred.legal.all() and np.isfinite(pred.logits).all()
        else:
            assert torch.load(out / name, map_location="cpu", weights_only=True)["optimizer"][
                "state"
            ]
    assert screen.decision([(True, True)] * 96 + [(False, False)] * 96)["decision"] == "pass"


@pytest.mark.parametrize(
    "n,wins,loss,expected",
    [
        (192, 87, 9, "pass"),
        (192, 86, 0, "stop"),
        (192, 90, 10, "expand"),
        (192, 90, 15, "expand"),
        (192, 90, 16, "stop"),
        (384, 173, 19, "pass"),
        (384, 173, 20, "stop"),
        (384, 172, 0, "stop"),
    ],
)
def test_unrounded_gate(n, wins, loss, expected):
    pairs = (
        [(True, True)] * (wins - 1)
        + [(False, True)]
        + [(True, False)] * (loss + 1)
        + [(False, False)] * (n - wins - loss - 1)
    )
    result = screen.decision(pairs)
    assert result["decision"] == expected
    assert result["student"] == wins / n and result["delta"] == -loss / n
    assert result["discordant"] == loss + 2
    lo, hi = result["paired_95"]
    assert lo < result["delta"] < hi
    assert math.isfinite(lo + hi)


def test_extract_readonly_archive(tmp_path, monkeypatch):
    from schema14_ema_archive import load_ema
    import hashlib
    import json
    from schema14_value import value_spec

    dll = tmp_path / "mock.dll"
    dll.write_bytes(b"fixture")
    contract = dict(vocab={}, slots=1152, private_vocab=["x"] * 167, dll=ds.sha(dll))
    identity = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    monkeypatch.setattr(collect, "actor_dll", lambda _: dll)
    monkeypatch.setattr(collect, "CALC_MANIFEST", identity)
    source = tmp_path / collect.NAME
    weights = {name + ".weight": torch.tensor([1.0]) for name in ("actor", "critic", "aux_heads")}
    training = dict(
        version=32096,
        decisions=123,
        manifest=identity,
        vocab={},
        value_head=value_spec(),
        plan=dict(half_life=40000000),
        ema=weights,
    )
    torch.save(dict(contract=contract, training=training), source)
    sha = ds.sha(source)
    path = collect.extract(tmp_path, source)
    assert collect.extract(tmp_path, source) == path and ds.sha(source) == sha
    assert set(load_ema(path)["training"]["ema"]) == {"actor.weight", "critic.weight"}
    assert ds.read(path.with_suffix(".json"))["source_sha256"] == sha
    with path.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        collect.extract(tmp_path, source)


def test_opening_restore_and_bridge():
    from schema14_env import _Progress
    from schema14_practice import signature

    player = dict(hp=31, max_hp=70, potions=[dict(id="POTION.FIRE_POTION")])
    state = dict(
        decision="combat_play",
        context=dict(act=3, floor=16, room_type="Boss"),
        enemies=[dict(id="MONSTER.TEST", hp=10, max_hp=10)],
        player=player,
    )
    end = Action("end_turn", {})
    frame = Frame(state, (end,), 0.0, False, False, False, 0)
    progress = _Progress()
    progress.bosses = {(1, 16), (2, 16), (3, 16)}
    env = SimpleNamespace(
        _progress=progress,
        _seed=TRAIN,
        commands=[end.command()],
        _history=[],
        _decision=lambda s: s,
        _host=SimpleNamespace(request=lambda _: state),
    )
    teacher = SimpleNamespace(
        encoder=SimpleNamespace(encode_actions=None),
        contract=dict(vocab=vocabulary()[0], private_vocab=("ENCOUNTER.A",)),
    )
    dual = collect.Dual(env, teacher)
    record = from_initial_save(None, lane=0, trajectory=0, vocab=("ENCOUNTER.A",))
    dual.control._record = replace(
        record, future_ids=(1,), future_slots=(0,), missing=record.missing[1:]
    )
    entry = dual.offer(frame)
    assert entry["digest"] == signature(frame)

    def publish(state):
        env.frame = replace(frame, state=state)
        return env.frame

    env._publish = publish
    restored = dual.start(TRAIN, 9, entry)
    assert restored.state["player"] == player
    assert dual.control._record.trajectory == 9 and dual.control._record.future_ids == (1,)
    with pytest.raises(ValueError):
        dual.start(TRAIN, 10, dict(entry, digest="0" * 64))
    dual.start(TRAIN, 11, entry)
    env._progress.paid_first = True
    reward = replace(
        frame, state=dict(decision="card_reward"), actions=(Action("skip_card_reward", {}),)
    )
    edge = replace(
        frame, state=dict(decision="map_select"), actions=(Action("select_map_node", {}),)
    )
    second = replace(frame, state=dict(state, player=dict(player, hp=17, potions=[])))
    calls = []
    env.step = lambda a: reward

    def step(cmd):
        calls.append(cmd["action"])
        return edge.state if len(calls) == 1 else second.state

    env._host.step = step
    env._publish = lambda s: edge if s is edge.state else second
    assert dual.step(end) is second
    assert calls == ["skip_card_reward", "select_map_node"]
    assert dual.control.practice.second is not None


def test_all_offline_cells_required():
    counts = np.ones(8, int)
    t = np.zeros(16)
    t[:2] = 0.05
    t[10:] = 0.25**2
    screen.check_offline(train.report(t, counts))
    for j in range(8):
        missing = counts.copy()
        missing[j] = 0
        with pytest.raises(ValueError):
            screen.check_offline(train.report(t, missing))
        bad = t.copy()
        bad[j if j < 2 else j + 8] += 1e-6
        with pytest.raises(ValueError):
            screen.check_offline(train.report(bad, counts))
