"""Exercise the S16 barrier and complete update together with bounded CPU fixtures."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import zlib

import numpy as np
import pytest
import torch

from . import forest, model, native, streams
from .test_model import records


def _fresh(oc, lane, count):
    c = oc.Collector(
        SimpleNamespace(), lane=lane, seed=141 + lane, vocab=oc.vocabulary()[0],
        private_vocab=oc.build_private_vocab(oc._COMBAT_RUNTIME, combat_v2=True),
        manifest=oc.manifest_hash(), capture_private=True, aux234=True,
    )
    c._identity["schema"] = 15
    c.practice = oc.FreshOnly()
    c._last_version, c._trajectory = 0, 1
    result = dict(
        stream=streams.wrap(c.checkpoint(), None), aux=np.ones((count, 12), np.float32),
        private=np.ones((2, count, 1), np.int16), cut=None, choice=np.zeros(count, np.int64),
        macro=np.ones(count, bool), practice=0, replay=0,
        logp=np.full(count, -np.log(2), np.float32), episodes=[],
        terminal=np.zeros(count, bool), reward=np.zeros(count, np.float32),
    )
    result["terminal"][-1] = True
    return result


def test_reject_invalid_owners_and_labels_before_advancing_bank(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from . import collector, learner

    r = _fresh(collector.oc, 0, 4)
    learner._validate_lane(r, 0, 0, 4, True)
    for key, index, value in (
        ("logp", 0, 1), ("choice", 2, -1), ("reward", 1, np.inf),
        ("terminal", -1, False), ("aux", (1, 3), np.nan), ("private", (0, 1, 0), -1),
    ):
        damaged = deepcopy(r)
        damaged[key][index] = value
        with pytest.raises(ValueError):
            learner._validate_lane(damaged, 0, 0, 4, True)
    for data in (dict(r, practice=1), dict(r, replay=1), dict(r, logp=r["logp"].astype(float))):
        with pytest.raises(ValueError):
            learner._validate_lane(data, 0, 0, 4, True)
    d = records()[0]
    score = r["logp"][:2].copy()
    learner._validate_panel({(0, 1): (d, score)}, {0: r})
    for invalid in (np.log([0.75, 0.25]).astype(np.float32), score[:1], score * 2, score * np.nan):
        with pytest.raises(ValueError, match="panel"):
            learner._validate_panel({(0, 1): (d, invalid)}, {0: r})

    class BadPeer:
        def __init__(self, group):
            self.group = group

        def send(self, job):
            assert job[0] == 0

        def recv(self):
            assert self.group == 0
            owners = (0, 8, 16)
            damaged = deepcopy(r)
            damaged["stream"]["sha256"] = "0" * 64
            return dict.fromkeys(owners, damaged), {(i, 0): None for i in owners}, {}, {}, [], []

    runner = learner.runner
    monkeypatch.setattr(learner.mix, "MICRO", 2)
    monkeypatch.setattr(runner, "PER_LANE", 4)
    monkeypatch.setattr(runner, "wait", lambda pending, timeout: sorted(pending, key=lambda x: x.group))
    monitor = SimpleNamespace(cancel=Event(), check=lambda: None)
    peers = {BadPeer(i): (i, None) for i in range(8)}
    groups = learner.Groups(peers, monitor, runner.FreshBank(None, 0))
    with pytest.raises(ValueError, match="checksum"):
        groups.collect(0, native.MAGIC, 4, 4)
    assert monitor.cancel.is_set() and isinstance(monitor.failure, ValueError)
    assert groups.bank.generation == 0 and not groups.streams
    with pytest.raises(ValueError, match="settings"):
        groups.collect(0, native.MAGIC, 4, 4)


def test_synchronous_worker_protocol_holds_shards_through_panel_reply(monkeypatch):
    if "S16_ABI2" not in os.environ:
        pytest.skip("Requires the pinned isolated ABI 2 library")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from . import collector, learner

    library = native.Library(Path(os.environ["S16_ABI2"]), os.environ["S16_ABI2_SHA256"])
    oc = collector.oc
    report = oc.Report()
    lanes = {
        i: SimpleNamespace(
            lane=i, vocab=oc.vocabulary()[0], manifest=oc.manifest_hash(),
            _identity={"vocab_hash": streams.digest(dict(oc.vocabulary()[0]))}, panel=object(),
        ) for i in (0, 8, 16)
    }

    def collect(actual, selection, shards, behavior, cancel, **kw):
        assert actual is lanes and selection is report and behavior.version == 3
        assert kw == dict(generation=4, tickets=[], count=4, block_size=4, temperature=1.0)
        assert behavior.actor.bf16 and behavior.actor.shape == learner.SHAPE
        for i in actual:
            shards.add((i, 0), (i, "immutable"))
        sample = oc.Panel(4, 0)
        sample.offer(1, (0, 1), records()[0], [1., 2.])
        return {i: {} for i in lanes}, sample

    class Connection:
        def __init__(self, publication):
            self.messages = iter([(3, 4, publication, [], 4, 4, 1.), {(0, 1)}, None])
            self.phase = 0

        def recv(self):
            return next(self.messages)

        def send(self, response):
            if self.phase == 0:
                assert response == "ready"
            elif self.phase == 1:
                batch, shards, _, _, counts, keys = response
                assert set(batch) == set(lanes) and counts == [0, 1]
                assert keys[1][0][1] == (0, 1)
                self.rollout = learner.runner.Rollout(3, 4)
                self.rollout.accept(shards)
            else:
                assert self.phase == 2 and list(response) == [(0, 1)]
                assert all(self.rollout.pop((i, 0)) == (i, "immutable") for i in lanes)
            self.phase += 1

        def close(self):
            self.closed = True

    monkeypatch.setattr(collector, "collect", collect)
    with ExitStack() as stack, torch.random.fork_rng(devices=[]):
        blob = learner.inference.export_actor(model.Actor(learner.SHAPE, bf16=True))
        shared = learner.runner.SharedMemory(create=True, size=len(blob))
        stack.callback(shared.close)
        shared.buf[:] = blob
        conn = Connection((shared.name, len(blob), zlib.crc32(blob)))
        collector.worker(conn, Event(), lanes, report, learner.SHAPE, library)
        assert conn.closed and conn.phase == 3 and not conn.rollout.blocks
        assert all(c.panel is None for c in lanes.values())


class Peer:
    """A synchronous test peer. Send real publications, blocks, legal scores and panels."""

    def __init__(self, group, owner):
        self.group = group
        self.owner = owner

    def send(self, message):
        if isinstance(message, set):
            self.reply = {
                k: (d, logp) for bucket in self.panel.samples
                for _, k, d, logp in bucket if k in message
            }
            return
        from schema14_collect import _sample

        f = self.owner
        oc = f.collector.oc
        version, generation, publication, tickets, count, size, temperature = message
        assert count == size == 4 and not tickets and temperature == 1
        self.panel = oc.Panel(generation, self.group)
        shards = oc.Shards(f.storage)
        output = {}
        vocab, _ = oc.vocabulary()
        private = oc.build_private_vocab(oc._COMBAT_RUNTIME, combat_v2=True)
        with oc.SharedMemoryOwner(publication) as data:
            assert data == f.blob
        actor = native.NativeActor(data, f.library)
        assert actor.bf16 and actor.shape == f.learning.SHAPE
        score = f.collector.Scorer(actor)
        try:
            for i in range(self.group, 24, 8):
                c = oc.Collector(
                    SimpleNamespace(), lane=i, seed=141 + i, vocab=vocab, private_vocab=private,
                    manifest=oc.manifest_hash(), capture_private=True, aux234=True,
                )
                c.panel, c.practice = self.panel, oc.FreshOnly()
                c._identity["schema"] = 15
                c._last_version, c._trajectory = version, 1
                block = forest.StreamBlock(count, (generation, i, 0))
                cache = SimpleNamespace(payloads=forest.require_extension().new_cache())
                rows = [f.rows[(i + j) % count] for j in range(count)]
                choices, logp = [], []
                for j, d in enumerate(rows):
                    staged = block.push(d, cache)
                    event = SimpleNamespace(batch=(c, j, d, staged))
                    token = score.start(actor, event)
                    logits, = score.finish([(i, event, token)])
                    index, prob = _sample(logits, c._rng)
                    choices.append(index)
                    logp.append(prob)
                shards.add((i, 0), block.finish())
                payload = np.ones((2, count, 1), np.int16)
                payload[0] = i + 1
                output[i] = dict(
                    stream=streams.wrap(c.checkpoint(), None), aux=np.ones((count, 12), np.float32),
                    private=payload, cut=None, choice=np.asarray(choices, dtype=np.int64),
                    macro=np.array([d.macro for d in rows], bool), practice=0, replay=0,
                    logp=np.asarray(logp, dtype=np.float32), episodes=[],
                    terminal=np.array([False, False, False, True]),
                    reward=np.array([0, 0, 0, 1 if i % 2 else -1], np.float32),
                )
        finally:
            score.close()
        priorities = [[(p, k) for p, k, _, _ in bucket] for bucket in self.panel.samples]
        self.reply = (
            output, shards.descriptors, dict(used=[], new=[], results=[]),
            {}, self.panel.counts, priorities,
        )

    def recv(self):
        value, self.reply = self.reply, None
        return value


def test_checked_groups_to_complete_ppo_update(monkeypatch):
    if "S16_ABI2" not in os.environ:
        pytest.skip("Set S16_ABI2 and S16_ABI2_SHA256 for the CPU scratch integration fixture")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from . import collector, learner as learning
    try:
        forest.require_extension()
    except FileNotFoundError:
        pytest.skip("No matching prebuilt S15 encoder")

    library = native.Library(Path(os.environ["S16_ABI2"]), os.environ["S16_ABI2_SHA256"])
    library.verify()
    runner, mix = learning.runner, learning.mix
    # Preserve 24 lanes, both epochs, eight owner groups and 16 micros per step.
    # This fixture has two rows per micro. Only the test geometry is scaled.
    scale = 256
    schedule = mix.epochs

    def epochs(size, version, effective):
        assert size == 48 and effective == 32
        with monkeypatch.context() as original:
            original.setattr(mix, "MICRO", 512)
            return iter(list(schedule(size, version, effective * scale)))

    monkeypatch.setattr(mix, "epochs", epochs)
    monkeypatch.setattr(mix, "CHUNK", 1)
    monkeypatch.setattr(mix, "MICRO", 2)
    monkeypatch.setattr(learning, "MICRO", 2)
    monkeypatch.setattr(runner, "PER_LANE", 4)
    monkeypatch.setattr(runner, "ROWS", 96)
    monkeypatch.setattr(runner, "wait", lambda pending, timeout: sorted(pending, key=lambda x: -x.group))
    with ExitStack() as storage, torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(16123)
        model16 = model.PackedModel(learning.SHAPE, bf16=True)
        learner = learning.ppo.ScratchLearner(model16, effective_rows=8192)
        assert learner.rows_for_update(1) == 8192
        monkeypatch.setattr(learner, "rows_for_update", lambda version: 32)
        with torch.no_grad():
            for p in model16.actor.s16.parameters():
                p.normal_(0, 0.02)
        ema = {k: v.detach().clone() for k, v in learner.ema5m.items()}
        blob = learning.snapshot(learner)
        owner = SimpleNamespace(
            storage=storage, library=library, collector=collector, learning=learning, blob=blob,
            rows=[replace(d, base=replace(d.base, mode=1)) for d in records()],
        )
        peers = {Peer(i, owner): (i, None) for i in range(8)}
        monitor = SimpleNamespace(cancel=Event(), check=lambda: None)
        groups = learning.Groups(peers, monitor, runner.FreshBank(None, 0))
        with pytest.raises(ValueError, match="settings"):
            groups.collect(4, blob, 4, 4)
        rollout = groups.collect(0, blob, 4, 4)
        storage.callback(rollout.close)
        assert groups.bank.generation == 1 and len(groups.streams) == 24
        assert len(rollout.blocks) == 24 and not monitor.cancel.is_set()
        assert sum(rollout.counts) == sum(len(d.base.menu) > 1 for d in owner.rows) * 24
        result = learning.update(rollout, learner, ema, monitor, device="cpu")
        assert result["rows"] == result["fresh"] == 96
        assert result["practice"] == result["seed_replay"] == result["lag"] == 0
        assert result["steps"] == 6 and result["epochs"] == 2 and result["terminal"] == 24
        assert result["version"] == learner.version == 1
        assert result["combat_decisions"] == 24 and result["macro_decisions"] == 72
        assert result["aux"]["aux_microbatches"] == 96
        assert not rollout.blocks and len(result["panel"]) == 3
        assert all(learner.optimizer.state[p]["step"].item() == 6 for p in model16.actor.s16.parameters())
        assert all(ema[k].count_nonzero() and learner.ema5m[k].count_nonzero() for k in model.MODEL_NEW)
        advanced = learning.snapshot(learner)
        assert advanced != blob

        # A concurrent generation may have started on the previous publication.
        # Its forest owners follow generation 1 while the policy stays at v0.
        lagged = groups.collect(0, blob, 4, 4)
        storage.callback(lagged.close)
        assert lagged.generation == 1 and lagged.version == 0
        assert groups.bank.generation == 2 and len(lagged.blocks) == 24
        for field, outside in (("generation", 0), ("version", -1), ("version", 2)):
            original = getattr(lagged, field)
            setattr(lagged, field, outside)
            with pytest.raises(ValueError, match="geometry or lag"):
                learning.update(lagged, learner, ema, monitor, device="cpu")
            setattr(lagged, field, original)
            assert learning.snapshot(learner) == advanced and len(lagged.blocks) == 24
        second = learning.update(lagged, learner, ema, monitor, device="cpu")
        assert not lagged.blocks and second["panel_versions"] == (0, 1)
        assert second["lag"] == 1 and second["version"] == learner.version == 2
        assert second["steps"] == 6 and second["aux"]["aux_microbatches"] == 96
        assert all(learner.optimizer.state[p]["step"].item() == 12 for p in model16.actor.s16.parameters())
        assert learning.snapshot(learner) != advanced and not monitor.cancel.is_set()
