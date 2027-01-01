"""Small, bounded public transport and training-boundary checks. No simulator starts."""

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from . import forest, model
from .test_model import records


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent))
    try:
        forest.require_extension()
    except FileNotFoundError:
        pytest.skip("No matching prebuilt S15 encoder")
    from . import collector, learner
    return collector, learner


def test_player_template_keeps_all_powers_and_live_scalars(modules):
    collector, _ = modules
    encode = forest.require_extension().fast_encode
    cache = collector.CollectorRows(encode)
    original = collector.oc.FastRows(encode)
    raw = {"id": "POWER.STRENGTH_POWER", "amount": 1}
    powers = [raw]
    for i, amount in enumerate((1, 1, 3, 3, 0, 1)):
        raw.update(amount=amount, visible=i != 4)
        info = dict(hp=53 - i, max_hp=70, block=i * 3, hp_fraction=(53 - i) / 70)
        row = cache.player(info, {}, powers)
        assert row == original.player(info, {}, powers)
        assert row is cache.player(info.copy(), {}, powers)
    with pytest.raises(ValueError):
        cache.player(dict(info, unknown=0), {}, powers)
    raw["unexpected"] = True
    with pytest.raises(ValueError):
        cache.player(info, {}, powers)


def build(rows, key):
    cache = SimpleNamespace(payloads=forest.require_extension().new_cache())
    stream = forest.StreamBlock(len(rows), key)
    staged = [stream.push(d, cache) for d in rows]
    assert all((s is None) == (len(d.base.menu) == 1) for d, s in zip(rows, staged, strict=True))
    block = stream.finish()
    with pytest.raises(ValueError, match="consumed"):
        stream.finish()
    return block


def assert_side(public, rows):
    reference = model.Side.from_decisions(rows)
    for k in ("context", "actions", "owner"):
        assert torch.equal(getattr(public.side, k), getattr(reference, k))
    assert public.mode.tolist() == [d.base.mode for d in rows]
    assert public.macro.tolist() == [d.macro for d in rows]
    assert public.menu.offsets.diff().tolist() == [len(d.base.menu) for d in rows]


def test_forest_shared_memory_and_permuted_batches(modules):
    collector, learner = modules
    a, fight, b, shop = records()
    alias = replace(a, context={"travel.hp": 0}, actions=({}, {"path.forced_elite": 0}))
    rows = (a, fight, b, shop, alias, fight, a, fight)
    keys = [(7, 0, 0), (7, 8, 0)]
    with ExitStack() as stack:
        shards = collector.oc.Shards(stack)
        rollout = learner.runner.Rollout(7, 4)
        stack.callback(rollout.close)
        for key, part in zip(keys, (rows[:4], rows[4:]), strict=True):
            shards.add(key[1:], build(part, key))
        rollout.accept(shards.descriptors)
        blocks = [rollout.pop(k[1:]) for k in keys]
        assert not rollout.blocks
    with pytest.raises(ValueError, match="reordered"):
        forest.merge(blocks, keys[::-1], np.arange(len(rows)))
    with pytest.raises(ValueError, match="permutation"):
        forest.merge(blocks, keys, [0] * len(rows))
    indices = [5, 1, 7, 0, 6, 4, 3, 2]
    merged = forest.merge(blocks, keys, indices)
    actor = model.Actor()
    with torch.no_grad():
        actor.s16.context.normal_(0, 0.02)
        actor.s16.action.normal_(0, 0.02)
        for lo, hi in [(0, 3), (3, 6), (0, 8), (2, 7), (7, 8)]:
            selected = [rows[i] for i in indices[lo:hi]]
            p = learner.mix.Bounds().check(merged.public(lo, hi), "unit")
            assert_side(p, selected)
            packed = model.collate(selected).public
            torch.testing.assert_close(
                model.packed_policy(actor, p).logits, model.packed_policy(actor, packed).logits,
                atol=2e-5, rtol=0,
            )
    bad = replace(blocks[0], context=blocks[1].context)
    with pytest.raises(ValueError, match="modified"):
        bad.validate(keys[0])
    edited = pickle.loads(pickle.dumps(blocks[1], protocol=5))
    edited.base.bias = edited.base.bias.copy()
    edited.base.bias[0] += 1
    with pytest.raises(ValueError, match="modified"):
        edited.validate(keys[1])


def test_resealed_sparse_columns_duplicates_and_invalid_permutations(modules):
    a, fight, *_ = records()
    key = (12, 3, 0)
    sample = replace(a, context={"travel.hp": 0}, actions=({}, {"path.forced_elite": 0}))
    block = build((sample, fight), key)
    block.validate(key)
    assert block.actions.lengths.tolist() == [0, 1]
    with pytest.raises(ValueError, match="duplicate block"):
        forest.merge([block, block], [key, key], [0, 1, 2, 3])
    for bad in ([0], [1, 1], [1, -1], [1, 2], [False, True], [[0, 1]], [1.0, 0.0]):
        with pytest.raises(ValueError, match="permutation"):
            forest.merge([block], [key], bad)
    c = block.context
    for malformed in (
        forest.Columns(np.array([2], np.int32), np.repeat(c.index, 2), np.repeat(c.values, 2)),
        replace(c, index=np.array([65535], np.uint16)),
        replace(c, values=np.array([np.nan], np.float32)),
        replace(c, values=np.array([np.inf], np.float32)),
        replace(c, values=np.array([23.0], np.float32)),
        replace(c, lengths=np.array([0, 1], np.int32)),
        replace(c, lengths=np.array([1.0], np.float32)),
    ):
        damaged = replace(
            block, context=malformed,
            sha256=forest._digest(key, block.base, malformed, block.actions),
        )
        with pytest.raises(ValueError, match="public"):
            damaged.validate(key)


def test_all_combat_or_empty_macro_columns(modules):
    a, fight, *_ = records()
    absent = replace(a, context={}, actions=({}, {}))
    for rows in [(fight, fight), (absent, fight)]:
        k = (8, 0, 0)
        block = build(rows, k)
        p = forest.merge([block], [k], [1, 0]).public(0, 2)
        assert_side(p, rows[::-1])
        assert not p.side.context.count_nonzero() and not p.side.actions.count_nonzero()


def test_small_shuffled_staging_with_cuts_and_private_separation(modules, monkeypatch):
    _, learner = modules
    # Keep S15's three lanes per group and all 24 independent owner namespaces.
    # Reduce the slice length only in this CPU fixture, never in update().
    mix = learner.mix
    monkeypatch.setattr(mix, "MICRO", 2)
    monkeypatch.setattr(mix, "CHUNK", 1)
    count = 4
    rollout = learner.runner.Rollout(0, count)
    rollout.generation = 0
    rollout.pop = rollout.blocks.pop
    reference = []
    cuts = []
    choices = []
    sample = records()
    for i in range(24):
        rows = [sample[(i + j) % 4] for j in range(count)]
        reference.extend(rows)
        rollout.blocks[i, 0] = build(rows, (0, i, 0))
        action = np.array([len(d.base.menu) - 1 for d in rows], np.int64)
        choices.extend(action.tolist())
        cut = sample[i % 4] if i % 3 else None
        if cut is not None:
            cuts.append(cut)
        aux = np.ones((count, 12), np.float32)
        aux[:, 1] = i
        private = np.full((2, count + int(cut is not None), 1), i + 1, np.int16)
        private[1, :, :] = 1
        rollout.lanes[i] = dict(
            macro=np.array([d.macro for d in rows], bool), choice=action, aux=aux,
            practice=sum(d.base.mode == 0 for d in rows),
            private=private, cut=cut, terminal=np.array([False] * 3 + [cut is None]),
        )
    monitor = SimpleNamespace(check=lambda: None)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        student = learner.ppo.ScratchLearner(model.PackedModel())
        training, perm, predictions, macro = learner.stage(rollout, student, monitor, "cpu")
        assert predictions.shape == (len(reference) + len(cuts), 3)
        assert macro.tolist() == [d.macro for d in reference + cuts]
        assert not rollout.blocks and len(training) == 48
        assert torch.isfinite(predictions).all()
        assert sorted(perm.tolist()) == list(range(len(reference)))
        for part, ids in zip(training, perm.split(mix.MICRO), strict=True):
            assert_side(part.public, [reference[i] for i in ids])
            assert part.choices.tolist() == [choices[i] for i in ids]
            assert torch.equal(part.aux[:, 1], ids // count)
            assert torch.equal(part.private[0][:, 0], ids // count + 1)
            assert part.public.tags.untyped_storage().data_ptr() != part.aux.untyped_storage().data_ptr()
        labels = torch.arange(len(reference) * 6).reshape(-1, 6)
        attached = mix.attach(training, labels, perm)
        assert torch.equal(torch.cat([b.targets for b in attached]), labels[perm])
        with pytest.raises(ValueError, match="geometry"):
            learner.update(rollout, student, {}, monitor, device="cpu")
