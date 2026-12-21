"""Observation-only checks for cache coverage probes."""

from collections import defaultdict
from contextlib import ExitStack
import json
import shutil
import sys
from types import SimpleNamespace as NS

import pytest

from .. import projection
from ..accelerated import FastRows, kernels
from ..calc import Facts
from ..fast_search import Native
from ..native_actor import Staged
from ..perf15_cache import Mirror, aggregate, install
from .fixtures import commands, fight


def test_cache_mirror_distinguishes_validation_from_byte_reuse():
    stats = defaultdict(lambda: [0, 0])
    mirror = Mirror(stats)
    preview = NS(children=(), target=1)
    linked = NS(children=(preview,))
    decision = NS(board=[linked], menu=[])
    for _ in range(2):
        mirror.prepare(decision)
    assert stats["model.validate.stage"] == [0, 2]
    assert stats["model.stage.parts"] == [1, 1]
    assert stats["model.csr.board"] == [1, 1]
    wide = NS(children=[NS(children=(), target=None)] * 64)
    for _ in range(2):
        mirror.prepare(NS(board=[wide], menu=[]))
    assert stats["model.validate.stage"] == [1, 3]
    assert stats["model.csr.board"] == [1, 3]


@pytest.mark.skipif(sys.platform != "win32" or not shutil.which("g++"), reason="Native kernels")
def test_generation_hooks_preserve_packed_bytes_and_templates():
    state = fight()
    actions = commands(state)
    templates = {}
    cache = FastRows(json.dumps, templates=templates)
    baseline = FastRows(json.dumps)
    original = kernels().cards

    def observe(c):
        d = projection.project(
            state,
            actions,
            cache=c,
            calculate=True,
            facts=Facts(search=Native(solve=kernels().solve)),
        )
        assert all(a is b for a, b in zip(actions, d.bindings, strict=True))
        packed = tuple(a.tobytes() for a in Staged.accelerated(d, c).arrays)
        return d, packed

    expected = observe(baseline)
    with ExitStack() as stack:
        probe = install(stack)
        for _ in range(2):
            assert observe(cache) == expected
        second = FastRows(json.dumps, templates=templates)
        assert observe(second) == expected
        report = json.loads(json.dumps(probe.report(), allow_nan=False))
        lookups = report["lookups"]
        assert lookups["records.ctx"] == dict(hits=1, misses=2)
        assert lookups["native.cards.hand"]["hits"] > 0
        assert lookups["native.commands"]["hits"] > 0
        assert lookups["native.history.age"]["hits"] > 0
        assert report["times"]["validate"]["calls"] >= 3
        assert report["times"]["prepare_actor"]["calls"] == 3
        assert report["times"]["encode.card_batch"]["bytes"] > 0
        assert all(0 <= v["cpu_ns"] <= v["wall_ns"] for v in report["times"].values())
    assert templates is cache.templates is second.templates
    assert kernels().cards is original
    assert observe(cache) == expected
    total = aggregate([report, report])
    assert total["times"]["prepare_actor"]["calls"] == 6
    assert total["lookups"]["records.ctx"]["hit_rate"] == pytest.approx(1 / 3)
    assert total["lookups"]["records.ctx"]["misses"] == 4
