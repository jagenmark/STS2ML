"""One-use, learner-only auxiliary labels in the local and worker transports."""
from copy import deepcopy
from dataclasses import replace
import os
from types import SimpleNamespace

import numpy as np
import pytest

from schema14_aux_wire import pack_targets, take_targets
from schema14_collect import Collector, FrozenBehavior, _digest
from schema14_packed import Encoder, compact
from schema14_rows import Decision, Observation
from schema14_shard import FlatBatch, decode, decode_flat, encode
from schema14_tensor import build_vocab


def _lane(lane):
    public = dict(macro=False, mode=lane, refs={}, records=[dict(hp=2)])
    menu = dict(bindings=[0, 1], refs=[(-1, -1), (-1, -1)],
                records=[dict(verb="play"), dict(verb="end")])
    enc = Encoder(build_vocab([(public, menu)]))

    def obs(i):
        return compact(Observation(lane, 8, i, public, menu, (), ()), enc(public, menu))

    rows = [Decision(obs(2), 1, 13, -1., 0.),
            Decision(obs(3), 0, 13, -1., 1., cut_successor=obs(4))]
    trace = dict(trajectory=[8, 8], step=[2, 3], terminal=[False, False], mode=[lane] * 2,
                 targets=[[1, 1, 1, lane * .5 + i * .25] + [0] * 8 for i in range(2)])
    stream = dict(lane=lane, manifest="aux", last_version=13)
    return rows, stream, trace


@pytest.mark.parametrize("flat", [False, True])
def test_shards_out_of_lane_order_exclude_bootstraps(flat):
    decoded, streams = [], {}
    for lane in (1, 0):
        rows, stream, trace = _lane(lane)
        stream["aux234"] = pack_targets(lane, 13, rows, trace)
        payload = encode(rows, stream)
        shard, streams[lane] = (decode_flat if flat else decode)(payload, lane, 13, "aux")
        decoded.append(shard)
    if flat:
        rows = FlatBatch(decoded)
        assert len(rows.lane) == 6 and len(rows) == 4
    else:
        rows = decoded[0] + decoded[1]
    streams = dict(sorted(streams.items()))
    targets = take_targets(rows, streams, 13)
    assert targets.dtype == np.float32 and targets.shape == (4, 12)
    np.testing.assert_array_equal(targets[:, 3], [.5, .75, 0., .25])
    assert streams == {i: _lane(i)[1] for i in (0, 1)}
    with pytest.raises(ValueError):
        take_targets(rows, streams, 13)


@pytest.mark.parametrize("field", ["trajectory", "step", "mode", "terminal", "action", "lane",
                                    "version", "size", "rows", "missing", "extra"])
def test_reject_misalignment_before_consuming_any_lane(field):
    streams, rows = {}, []
    for lane in (0, 1):
        batch, stream, trace = _lane(lane)
        if lane == 1 and field in trace:
            trace[field][0] = True if field == "terminal" else 0
        block = pack_targets(lane, 13, batch, trace)
        if lane == 1:
            if field == "action":
                batch[0] = replace(batch[0], action=0)
            elif field in ("version", "lane"):
                block[field] = 0
            elif field == "size":
                block["data"] = block["data"][:-4]
            elif field == "rows":
                batch.reverse()
            elif field == "extra":
                streams[2] = {}
        if lane != 1 or field != "missing":
            stream["aux234"] = block
        streams[lane] = stream
        rows.extend(batch)
    original = deepcopy(streams)
    with pytest.raises(ValueError):
        take_targets(rows, streams, 13)
    assert streams == original


@pytest.mark.parametrize("column,value", [(0, .5), (1, 0), (1, 2), (3, float("nan")),
                                           (5, 1), (6, 1), (8, 1), (10, 2)])
def test_bad_labels(column, value):
    from schema14_aux_training import validate_targets
    rows, stream, trace = _lane(1)
    trace["targets"][0][column] = value
    with pytest.raises(ValueError):
        stream["aux234"] = pack_targets(1, 13, rows, trace)
        labels = take_targets(rows, {1: stream}, 13)
        validate_targets(labels, np.zeros(len(rows), dtype=bool))


class _Fight:
    """A two-step full run ending in a boss-one defeat, with lazy resets."""

    def reset(self, seed):
        self._progress = SimpleNamespace(paid_first=False)
        self.seed = seed
        return self._frame(0)

    def _frame(self, step):
        state = dict(decision="combat_play", context=dict(act=3, room_type="Boss"),
                     player=dict(hp=27 - step, max_hp=54),
                     hand=[dict(id="CARD.A", can_play=True, target_type="AnyEnemy")],
                     enemies=[dict(id="MONSTER.ONE", hp=9, max_hp=10)])
        actions = (SimpleNamespace(kind="end_turn", args={}),
                   SimpleNamespace(kind="play_card", args=dict(card_index=0, target_index=0)))
        done = step == 2
        self.frame = SimpleNamespace(state=dict(decision="game_over") if done else state,
                                     actions=() if done else actions, steps=step, done=done,
                                     step_limit=False, won=False, reward=-float(done))
        return self.frame

    def step(self, action):
        assert any(action is a for a in self.frame.actions)
        return self._frame(self.frame.steps + 1)

    def snapshot(self):
        return dict(seed=self.seed, step=self.frame.steps)

    def restore(self, snapshot):
        self.reset(snapshot["seed"])
        return self._frame(snapshot["step"])


def _vocab():
    from schema14_actions import encode_actions
    from schema14_public import encode_public
    pairs = []
    game = _Fight()
    for frame in (game.reset("seed"), game._frame(1)):
        public = encode_public(frame.state)
        pairs.append((public, encode_actions(frame.state, frame.actions, public)))
    return build_vocab(pairs)


def test_trace_never_changes_draws_inputs_or_checkpoint_and_is_consumed_once():
    vocab = _vocab()
    kwargs = dict(lane=0, seed=5, manifest="aux", vocab=vocab)
    baseline, enabled = Collector(_Fight(), **kwargs), Collector(_Fight(), **kwargs, aux234=True)
    actor = SimpleNamespace(vocab=len(vocab), forward=lambda _: {"logits": [0., 1.]})
    behavior = FrozenBehavior(actor, 7, "aux", _digest(vocab))
    for count in (269, 1):
        rows = enabled.collect(count, behavior)
        assert rows == baseline.collect(count, behavior)
        assert enabled.checkpoint() == baseline.checkpoint()
        stream = dict(enabled.checkpoint(), aux234=enabled.take_aux())
        labels = take_targets(rows, {0: stream}, 7)
        assert stream == baseline.checkpoint()
        if count == 269:
            assert tuple(labels[0, :2]) == (1, 0) and tuple(labels[0, 10:]) == (1, 0)
            assert not labels[-128:, :4].any() and not labels[-256:, 10:].any()
            assert not labels[-1].any() and rows[-1].cut_successor is not None
            assert tuple(labels[0, 4:6]) == (1, 2)
        else:
            assert not labels.any()
        with pytest.raises(RuntimeError):
            enabled.take_aux()


def test_native_worker_cpu_pipeline_parity_across_resume_and_overlap(tmp_path):
    dll = os.getenv("S14_TEST_DLL")
    if not dll:
        pytest.skip("Set S14_TEST_DLL to an isolated native FP32 build")
    from schema14_native import _library, MODE_ABIS
    from schema14_pipeline import Pipeline, Plan, Shape
    from schema14_workers import Workers
    from test_schema14_training import assert_identical
    opts = dict(dll=dll, vocab=_vocab(), runtime_id="aux-fixture", seed=14,
                mode_emb=_library(dll).schema14_abi_version() in MODE_ABIS,
                shape=Shape(32, 2, 4, 64), plan=Plan(initial_rows=32, effective_rows=8, micro_rows=2))
    clean = Pipeline([_Fight(), _Fight()], **opts)
    serial = Pipeline([_Fight(), _Fight()], **opts, aux234=True)
    remote = Pipeline(2, remote=True, **opts, aux234=True)
    assert clean.manifest == remote.manifest == serial.manifest
    with Workers(remote, _Fight, 1) as remote.workers:
        measured = remote.run_block(3)
        assert measured[-1]["aux234"]["aux_microbatches"] == 32
        serial.run_block(3)
        assert_identical(remote.run.checkpoint(), serial.run.checkpoint())
        assert all("aux234" not in s for s in remote.run.streams.values())
        remote.save(tmp_path / "run.pt")
    resumed = Pipeline([_Fight(), _Fight()], **opts, aux234=True, resume=tmp_path / "run.pt")
    resumed.step()
    serial.step()
    assert_identical(resumed.run.checkpoint(), serial.run.checkpoint())
