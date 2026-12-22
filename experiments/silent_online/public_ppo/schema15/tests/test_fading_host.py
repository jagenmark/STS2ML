"""Run explicitly with S15_KICK_HOST=1 in a released simulator window."""

from contextlib import ExitStack
from threading import Event
import os

import pytest
import torch

from .. import fading_collect as labels, overlap_collect as oc
from ..kickstart import environment, STUDENT, initialize
from ..overlap_runner import SHAPES, snapshot
from ..packed_model import PackedSchema15Model


@pytest.mark.skipif(os.getenv("S15_KICK_HOST") != "1", reason="requires selection host")
def test_teacher_is_observational(tmp_path, monkeypatch):
    from schema14_collect import FrozenBehavior

    torch.set_num_threads(1)
    environment()
    model = PackedSchema15Model(SHAPES[1])
    initialize(model, STUDENT)
    blob = snapshot(model, SHAPES[1], 2)
    results = []
    rng = torch.get_rng_state()
    for enabled in (False, True):
        with ExitStack() as stack:
            lanes, report, enc = oc.make_group(stack, tmp_path, 7, SHAPES[1], {}, enabled)
            report.reset_batch([])
            actor = oc.NativeActor(blob)
            actor.vocab = len(lanes[7].vocab)
            behavior = FrozenBehavior(actor, 2, lanes[7].manifest, lanes[7]._identity["vocab_hash"])
            if enabled:
                frozen = stack.enter_context(labels.publication())
                teacher = stack.enter_context(labels.open_actor(frozen, lanes))
            for lane in lanes.values():
                lane.begin(oc.Panel(2, 7), oc.Shards(stack), 512)
                if enabled:
                    lane.teacher = labels.Labels(teacher, enc, lane)
            output = {}
            for i, rows, stream in oc.pipeline(
                lanes, 512, behavior, Event(), oc.Scorer(actor, None, 0.5)
            ):
                output[i] = (
                    stream["rng"],
                    [(r.action, r.behavior_logp, r.reward, r.terminal) for r in rows],
                )
                if enabled:
                    stats = lanes[i].teacher.finish(512)
                    assert min(stats["eligible"]) > 0
            results.append(output)
    assert torch.equal(rng, torch.get_rng_state())
    assert results[0] == results[1]
