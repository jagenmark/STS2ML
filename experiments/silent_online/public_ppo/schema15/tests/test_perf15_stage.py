"""Only diagnostic hooks may change in a disposable build."""

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import pytest

from ..perf15_stage import instrument, wire_counts


def test_native_probe_is_additive_and_rejects_repeated_edits():
    folder = Path(__file__).resolve().parents[1]
    cpp = (folder / "native.cpp").read_text(encoding="utf8")
    stage = (folder / "native_stage.h").read_text(encoding="utf8")
    new, timed = instrument(cpp, stage)
    assert "if (count > 64) return;" in new
    assert "if (plan.size()<=64) parts.swap(plan);" in timed
    assert new.count("b.cached(row,specs,cached);") == 1
    assert timed.count("s.root(row,kind,w);") == 1
    with pytest.raises(ValueError):
        instrument(new, timed)


def test_wire_references_counted_before_materialization():
    counts = defaultdict(Counter)
    reply = dict(
        player=dict(deck=[0, [1, {"id": 2}], {}], relics=[3]),
        combat_state=dict(public_combat_history=[[4, {}], 4], draw_pile=[0, 1, None]),
    )
    before = deepcopy(reply)
    wire_counts(reply, counts)
    assert reply == before
    assert counts["deck"] == dict(hit=1, definition=1, inline=1)
    assert counts["relics"]["hit"] == 1
    assert counts["draw_pile"] == dict(hit=2, inline=1)
    assert counts["public_combat_history"] == dict(hit=1, definition=1)
