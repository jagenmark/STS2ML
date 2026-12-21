"""CPU-only Phase 3 tests. No live checkpoint, collection or paired games."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import sys
import threading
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
    for weight in (0.0, 0.5):
        torch.testing.assert_close(
            train.objective(t, counts, weight),
            (policy[0] + 2 * policy[1] + policy[3]) / 4 + weight * (sum(ce) + sum(mse)) / 3,
        )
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


def test_forest_objective_and_all_gradients():
    torch.manual_seed(42)
    rows = [example(), example(True), example(single=True), example(valid=False)]
    rows += [rows[0], example(True, valid=False)]
    model = PackedSchema15Model(train.SHAPES_BY_NAME[ds.DEFAULT])

    def run(forest):
        model.zero_grad(set_to_none=True)
        batch, labels = train.pack(rows, "cpu", forest=forest)
        stats = train.terms(model, batch, labels)
        loss = train.objective(stats, train.counts(rows), 0.5)
        loss.backward()
        grads = {k: v.grad for k, v in model.named_parameters() if v.grad is not None}
        return stats.detach(), loss.detach(), grads

    reference, loss, grads = run(False)
    actual, packed_loss, packed_grads = run(True)
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(packed_loss, loss, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(packed_grads, grads, atol=2e-6, rtol=2e-6)


def test_cosine_and_constant_schedule():
    rates = [train.learning_rate(i, 6, 1, 0.1, 2, "cosine") for i in range(1, 7)]
    assert rates[:2] == [0.5, 1.0]
    assert rates[3] == pytest.approx(0.55)
    assert rates[-1] == pytest.approx(0.1)
    assert rates[1:] == sorted(rates[1:], reverse=True)
    assert train.learning_rate(1, 1, 1, 0, 0, "cosine") == 1
    for i in range(1, 7):
        assert train.learning_rate(i, 6, 1, 0.1, 0, "constant") == 1
    assert train.learning_rate(6, 6, 1, 0.1, 0, "cosine") == pytest.approx(0.1)


def test_worker_order_and_checksums(tmp_path):
    h = ds.header(TEACHERS, "FIT", "train")
    items = [
        ds.save_shard(tmp_path, h, i, [example(j % 2 == 0) for j in range(3)]) for i in range(3)
    ]
    index = dict(teachers=TEACHERS, items=dict(train=items))
    path = tmp_path / "index.json"
    ds.write_json(path, index)
    expected = list(train.batches(tmp_path, index, "train", 4, 1))
    with ProcessPoolExecutor(
        2, initializer=train.init_worker, initargs=(tmp_path, ds.sha(path))
    ) as pool:
        batches = train.prepared(tmp_path, index, "train", 4, 1, 2, pool, 2)
        for rows, (counts, slices) in zip(expected, batches, strict=True):
            np.testing.assert_array_equal(counts, train.counts(rows))
            for i, (batch, labels) in enumerate(slices):
                ref, targets = train.pack(rows[2 * i : 2 * i + 2], "cpu", forest=True)
                torch.testing.assert_close(labels, targets, atol=0, rtol=0)
                assert torch.equal(batch.public.sparse.layout_id, ref.public.sparse.layout_id)
        items[0]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="checksum"):
            list(train.prepared(tmp_path, index, "train", 4, 1, 2, pool, 2))


def test_export_best_cli(tmp_path, monkeypatch):
    seeds = ds.freeze_seeds(tmp_path)
    folder = tmp_path / "fit"
    folder.mkdir()
    items = {}
    for part, seed in (("train", TRAIN), ("validation", VAL)):
        rows = [example(macro, seed=seed) for macro in (True, False)]
        items[part] = [ds.save_shard(folder, ds.header(TEACHERS, "FIT", part), 0, rows)]
    ds.write_json(
        folder / "index.json",
        dict(
            contract=ds.contract(),
            seeds=seeds,
            stream="FIT",
            teachers=TEACHERS,
            items=items,
            stats=dict(rows=4),
        ),
    )
    args = (
        "train --passes 2 --micro 1 --effective 2 --lr 0.0005 --min-lr 0.00005 "
        "--warmup-steps 1 --schedule cosine --value-weight 0.5 --export-best "
        "--out-dir student-v2"
    ).split()
    monkeypatch.setattr(sys, "argv", [*args, "--root", str(tmp_path)])
    train.main()
    out = tmp_path / "student-v2"
    selected = ds.read(out / "selected.json")
    assert selected["export_best"] and selected["metrics"]["passed"] is False
    assert selected["lr"] == 5e-4 and selected["min_lr"] == 5e-5
    assert selected["value_weight"] == 0.5 and selected["effective"] == 2
    assert selected["schedule"] == "cosine" and selected["warmup_steps"] == 1
    assert selected["metrics"]["mean_kl"] == min(
        ds.read(out / f"pass-{i}.json")["metrics"]["mean_kl"] for i in (1, 2)
    )
    assert set(selected["files"]) == {"actor-fp32.bin", "actor-bf16.bin", selected["checkpoint"]}
    with pytest.raises(ValueError, match="Offline gates"):
        screen.check_offline(selected["metrics"])
    with pytest.raises(FileExistsError):
        train.main()
    with pytest.raises(ValueError):
        train.student_path(tmp_path, ds.DEFAULT, "../outside")

    def stop_before_games(path):
        raise RuntimeError("verified selection")

    monkeypatch.setattr(screen, "Teacher", stop_before_games)
    monkeypatch.setattr(
        sys, "argv", ["eval", "--root", str(tmp_path), "--student-dir", "student-v2"]
    )
    with pytest.raises(RuntimeError, match="verified selection"):
        screen.main()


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
    assert result["trainer"] == ds.sha(Path(train.__file__))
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


def test_journal_resume_torn_tail_and_shard_integrity(tmp_path, monkeypatch):
    config = dict(workers=2, total=100)
    calls = []

    def fixture(job):
        _, seed, episode, limit, restore = job
        calls.append(episode)
        n = min(10, limit)
        ticket = None if restore else dict(digest=f"{episode:064x}", seed=seed)
        return seed.encode(), n, dict(aligned_rows=n), ticket

    monkeypatch.setattr(collect, "collect_episode", fixture)
    journal = tmp_path / "journal.jsonl"
    with ThreadPoolExecutor(2) as pool, journal.open("a+b") as log:
        records = collect.recover(log, tmp_path, config)
        collect.schedule(pool, tmp_path, log, records, [collect.fresh_jobs("SIZE", 2, 0, 40)])
        assert sorted(calls) == [0, 2, 4, 6]
        prefix = journal.read_bytes()
        log.write(b'{"sha25')
        log.flush()
        records = collect.recover(log, tmp_path, config)
        assert journal.read_bytes() == prefix
        collect.schedule(
            pool, tmp_path, log, records, [collect.fresh_jobs("SIZE", 2, i, 40) for i in range(2)]
        )
        assert sorted(calls) == list(range(8))
        collect.schedule(
            pool, tmp_path, log, records, collect.linked_lanes(records, "SIZE", 2, 100)
        )
        stats, items, openings = collect.summarize(records, "SIZE", 100)
        assert stats["practice"] == 20 and stats["validation_practice_rows"] == 2
        assert stats["aligned_rows"] == 100 and len(openings) == 8
        assert len(set(calls)) == len(calls)
        assert all(json.loads(line)["record"] for line in journal.read_bytes().splitlines())
        assert collect.recover(log, tmp_path, config) == records
        with pytest.raises(ValueError, match="configuration"):
            collect.recover(log, tmp_path, dict(config, workers=3))
        (tmp_path / items["train"][0]["name"]).write_bytes(b"bad")
        with pytest.raises(ValueError, match="file mismatch"):
            collect.recover(log, tmp_path, config)


def test_opening_cap_and_split_preserving_fallback():
    ticket = dict(seed=VAL, digest="1" * 64)
    jobs = collect.linked_jobs("FIT", 12, 0, 100, [ticket], "validation")
    job = next(jobs)
    for _ in range(collect.MAX_REPEATS):
        assert job[4] == ticket and job[1] == VAL
        job = jobs.send(dict(item=dict(rows=1)))
    assert job[4] is None and ds.split(job[1], job[1], "FIT") == "validation"
    assert job[3] == 100 - collect.MAX_REPEATS


def test_timeout_restarts_only_the_failed_episode(monkeypatch):
    closed = []

    @contextmanager
    def host(*args):
        try:
            yield len(closed)
        finally:
            closed.append(True)

    monkeypatch.setattr(collect, "session", host)
    monkeypatch.setattr(collect, "guard", lambda: None)
    worker = collect.Worker.__new__(collect.Worker)
    worker.root = worker.teacher = worker.dual = None
    with ExitStack() as worker.stack:

        def run(dual, seed):
            if dual == 0:
                raise TimeoutError
            return dual, seed

        assert worker.run(run, TRAIN) == ((1, TRAIN), 1)
        assert worker.run(run, VAL) == ((1, VAL), 0)
        assert len(closed) == 1
        with pytest.raises(ValueError):
            worker.run(lambda _: int("alignment failure"))
        assert len(closed) == 1

        def timeout(_):
            raise TimeoutError

        with pytest.raises(TimeoutError):
            worker.run(timeout)
        assert len(closed) == 4


def test_prefetch_order_errors_and_validation_boundary(monkeypatch):
    row = example()
    calls = []
    consumer = threading.get_ident()

    def load(folder, h, item):
        assert threading.get_ident() != consumer
        if item == 3:
            raise ValueError("checksum")
        return [item]

    monkeypatch.setattr(ds, "load_shard", load)
    it = train.prefetch(None, None, [1, 2, 3])
    assert next(it) == [1] and next(it) == [2]
    with pytest.raises(ValueError, match="checksum"):
        next(it)
    monkeypatch.setattr(type(row.decision), "validate", lambda d: calls.append(d))
    train.pack([row], "cpu")
    train.pack([row], "cpu", validate=False)
    assert calls == [row.decision]


@pytest.mark.parametrize("verdict,code", [("pass", 0), ("stop", 1), ("expand", 2)])
def test_screen_cli_verdict(monkeypatch, verdict, code):
    def fake(*args):
        assert args[-1] == 12
        return dict(decision=verdict)

    monkeypatch.setattr(sys, "argv", ["screen", "--workers", "12"])
    monkeypatch.setattr(screen, "screen", fake)
    assert screen.main() == code


def test_paired_workers_preserve_order_and_reuse_results(tmp_path, monkeypatch):
    tasks = []

    def paired(task):
        tasks.append(task)
        return task[0] % 2 == 0, False

    monkeypatch.setattr(screen, "paired", paired)
    seeds = ["one", "two", "three"]
    with ThreadPoolExecutor(2) as pool:
        for _ in range(2):
            assert list(screen.block(pool, tmp_path, {}, seeds, 192)) == [
                (True, False),
                (False, False),
                (True, False),
            ]
        assert sorted(tasks) == list(enumerate(seeds, 192))
        with pytest.raises(ValueError, match="Wrong paired"):
            list(screen.block(pool, tmp_path, {}, seeds[::-1], 192))


def test_step_limit_is_not_a_loss(monkeypatch):
    monkeypatch.setattr(collect, "guard", lambda: None)
    row = example()
    d = row.decision
    start = SimpleNamespace(done=False, state={})
    result = SimpleNamespace(done=True, step_limit=True, won=False)
    teacher = SimpleNamespace(
        actor=SimpleNamespace(forward=lambda _: dict(logits=np.zeros(len(d.menu), "f"))),
        labels=lambda *args: row,
    )
    dual = SimpleNamespace(
        teacher=teacher,
        start=lambda *args: start,
        observe=lambda _: (None, None, d),
        control=SimpleNamespace(practice=SimpleNamespace(second=None)),
        step=lambda _: result,
    )
    _, stats, _ = collect.episode_rows(dual, TRAIN, 0, None, 1)
    assert stats["step_limits"] == 1 and not stats["losses"] and not stats["quota_cuts"]


def test_native_export_rejects_probability_drift(monkeypatch):
    row = example().decision
    reference = SimpleNamespace(probabilities=torch.tensor([0.75, 0.25]))
    native = SimpleNamespace(
        legal=np.ones((1, 2), bool), logits=np.zeros((1, 2)), probabilities=np.array([[0.5, 0.5]])
    )
    monkeypatch.setattr(train, "load_actor", lambda _: lambda d: reference)
    monkeypatch.setattr(
        train, "NativeActor", lambda _: SimpleNamespace(bf16=True, predict=lambda ds: native)
    )
    with pytest.raises(AssertionError):
        train.smoke(b"", [row], True)
