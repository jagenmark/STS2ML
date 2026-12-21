"""PERF-15 measures public records without changing the observation or scorer inputs."""

import json
from copy import deepcopy
from dataclasses import replace

from ..perf15_reuse import Reuse, Staged, _compare, _inputs, aggregate
from .fixtures import fight, view


def test_duplicate_moved_rebuilt_and_lookup_are_different():
    x, y, z = ("hand", "card", 1), ("hand", "card", 2), ("hand", "card", 3)
    old = [x, ("hand", "other", 4), y]
    metrics = _compare(old, [z, y, y])["hand"]
    assert metrics == dict(total=3, equal=2, identity=1, slot=2, lookup=3, rebuilt=1)
    assert _compare([x], [("other", x[1], 1)])["other"]["equal"] == 0


def test_same_turn_duplicate_rows_and_pooled_history():
    d = view(fight())
    staged = Staged(d)
    frozen = tuple(a.tobytes() for a in staged.arrays)
    probe = Reuse()
    for step in (0, 1):
        probe.observe(0, d, staged, step=step, turn=3, phase="combat_play")
    report = probe.report()
    assert report["counts"]["scored_equal_boards"] == 1
    assert report["transitions"]["combat_same_turn"]["base"]["equal"] == len(staged.nodes)
    assert sum(m["total"] for m in report["scored"]["tokens"].values()) == staged.input.board - 1
    assert report["scored"]["board"]["hand"]["identity"] == len(fight()["hand"])
    assert report["histograms"]["qkv"] == {f"{staged.input.board},0": 1}
    assert report["histograms"]["prior"] == {f"{staged.input.priors},0": 1}
    assert "rebuilt" not in report["all"]["tokens"]["history"]
    assert frozen == tuple(a.tobytes() for a in staged.arrays)


def test_same_child_with_changed_enemy_cannot_reuse_fused_preview():
    old = view(fight())
    state = fight()
    state["enemies"][0]["hp"] -= 1
    fresh = view(state)
    changed = replace(
        old,
        board=tuple(
            new if row.role == "enemy" else row
            for row, new in zip(old.board, fresh.board, strict=True)
        ),
    )
    probe = Reuse()
    for i, d in enumerate((old, changed)):
        probe.observe(0, d, Staged(d), step=i, turn=i + 1, phase="combat_play")
    report = probe.report()
    all_rows = report["all"]
    assert all_rows["base"]["preview"]["equal"] == all_rows["base"]["preview"]["total"]
    assert all_rows["fused"]["preview"].get("equal", 0) < all_rows["base"]["preview"]["total"]
    assert all_rows["tokens"]["hand"]["equal"] < all_rows["board"]["hand"]["equal"]
    assert report["transitions"]["combat_changed_turn"]["pairs"] == 1


def test_forced_frames_gaps_trajectories_and_lane_boundaries():
    d = view(fight())
    staged = Staged(d)
    forced = replace(
        d,
        menu=d.menu[-1:],
        bindings=d.bindings[-1:],
        event_bias=d.event_bias[-1:],
        refs=d.refs[-1:],
    )
    probe = Reuse()
    probe.observe(0, d, staged, trajectory=0, step=0, position=1)
    probe.observe(1, d, staged, trajectory=0, step=1, position=2)
    probe.observe(0, forced, None, trajectory=0, step=1, position=2)
    probe.observe(0, d, staged, trajectory=0, step=2, position=3)
    probe.observe(0, d, staged, trajectory=0, step=3, position=14)
    probe.observe(0, d, staged, trajectory=1, step=4, position=15)
    probe.observe(0, d, staged, trajectory=1, step=6, position=16)
    report = probe.report()
    assert report["counts"]["pairs"] == 2
    assert report["counts"]["scored_pairs"] == 0
    assert report["counts"]["breaks"] == 5
    assert report["scored"] == {}
    assert aggregate([report, json.loads(json.dumps(report))])["counts"]["pairs"] == 4


def test_packed_binary_differences_and_recreated_objects():
    d = view(fight())
    other = deepcopy(d)
    probe = Reuse()
    probe.observe(1, d, Staged(d))
    probe.observe(1, other, Staged(other))
    hand = probe.report()["all"]["board"]["hand"]
    assert hand["rebuilt"] == hand["equal"] == hand["total"]
    staged = Staged(other)
    a, _ = _inputs(other, staged)
    staged.arrays[5][0] += 1.0
    b, _ = _inputs(other, staged)
    assert a["base"] != b["base"]
    assert a["tag"] == b["tag"]
    assert a["board"] == b["board"]
