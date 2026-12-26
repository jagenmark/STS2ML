import json
from contextlib import ExitStack, closing
from types import SimpleNamespace

import numpy as np
import pytest

from pimc_expert import (
    BUDGET, SPLITS, collect, collection_seed, commit_seed, encode_root, open_shard,
    policy_target, root_counts,
)
from pimc_expert_student import paired


def evidence(deltas):
    gain = float(np.mean(deltas))
    return dict(baseline=0, choice=1 if gain >= BUDGET.min_switch_gain else 0,
                rounds=[dict(candidates=[0, 1, 2], extra_turns=0, world_indices=[0, 1],
                             paired_deltas={1: [-2., -2.], 2: [10., 10.]}),
                        dict(candidates=[1, 0], extra_turns=1, world_indices=list(range(2, 2 + len(deltas))),
                             paired_deltas={1: deltas})],
                switch_gate=dict(challenger=1, paired_mean_gain=gain))


@pytest.mark.parametrize("deltas,reason", [
    ([.2] * 4, "supported_switch"), ([-.2] * 4, "supported_baseline"), ([1, -1, 1, -.9], "weak_evidence"),
])
def test_targets_use_common_horizon_preserve_mass_and_anchor(deltas, reason):
    original = np.array([.2, .3, .15, .35, 0.])
    legal = np.array([True, True, True, True, False])
    target, seen, supervised, info = policy_target(original, legal, evidence(deltas))
    np.testing.assert_array_equal(seen, [True, True, True, False, False])
    assert info["reason"] == reason
    np.testing.assert_allclose(target[2:], original[2:])
    np.testing.assert_allclose(target[:2].sum(), .5)
    np.testing.assert_array_equal(supervised, [reason != "weak_evidence"] * 2 + [False] * 3)
    if reason == "weak_evidence":
        np.testing.assert_array_equal(target, original.astype("<f4"))
    else:
        assert (target[1] > original[1]) == (reason == "supported_switch")
        assert np.all(target >= original * .5)
    with pytest.raises(ValueError, match="binding"):
        policy_target(original, ~legal, evidence(deltas))
    bad = evidence(deltas)
    bad["switch_gate"]["paired_mean_gain"] += .2
    with pytest.raises(ValueError, match="gate disagrees"):
        policy_target(original, legal, bad)


def test_durable_seed_transaction_and_distill_wire(tmp_path):
    import sqlite3
    from schema11_distill import batches
    (tmp_path / "manifest.json").write_text("{}")
    board = b"encoded board and history"
    docs = [b"a", b"b\x00c", b"end"]
    prior = np.array([1.5, 0, -.2], np.float32)
    policies = np.array([.25, .6, .15])
    actions = [SimpleNamespace(kind="play_card", args={"card_index": 1}),
               SimpleNamespace(kind="play_card", args={"card_index": 7}),
               SimpleNamespace(kind="end_turn", args={})]
    root = SimpleNamespace(row=(board, docs, prior, None), actions=actions)
    record = dict(**evidence([.2] * 4), digest="hash", step=33, boss_stage="act3_boss1")
    row = encode_root(root, record, policies, 1.7, .2)

    def save(shards, split, idx, rows):
        result = dict(receipt=dict(seed=collection_seed(split, idx)), skipped={}, errors=[], search_ms=[],
                      stages={k: {} for k in ("act3_boss1", "act3_boss2")})
        commit_seed(shards, split, idx, rows, result, 2.)

    with ExitStack() as stack:
        shards = {s: stack.enter_context(closing(open_shard(tmp_path, s, True))) for s in SPLITS}
        save(shards, "train", 0, [row])
        different_digest_same_step = ("different", *row[1:])
        with pytest.raises(sqlite3.IntegrityError):
            save(shards, "train", 1, [different_digest_same_step, ("third", *row[1:])])
        assert shards["train"].execute("SELECT idx FROM seeds").fetchall() == [(0,)]
        save(shards, "validation", 0, [row])
        assert root_counts(shards) == dict(train=1, validation=0)
        batch, target, mask, *_ = next(batches(shards["train"], "train", 1))
        assert batch[0][:2] == (board, docs)
        np.testing.assert_array_equal(batch[0][2], prior)
        np.testing.assert_array_equal(mask[0], prior > -1e6)
        np.testing.assert_array_equal(target[0], policy_target(policies, mask[0], record)[0])
        stored, = shards["train"].execute("SELECT actions FROM decisions").fetchone()
        assert json.loads(stored) == [[a.kind, a.args] for a in actions]
    with closing(open_shard(tmp_path, "train", False)) as db:
        assert db.execute("SELECT count(*) FROM decisions").fetchone() == (1,)
    (tmp_path / "manifest.json").write_text('{"different":true}')
    with pytest.raises(ValueError, match="different pilot"):
        open_shard(tmp_path, "train", False)


def test_all_arms_report_discordant_seeds():
    def arm(wins):
        return [dict(seed=f"TIME1129_EVAL_{i:07d}", win=w, floor=49, act3_boss1_clear=True,
                     a1=True, a2=True, reached_a2_boss=True, reached_a3_boss=True) for i, w in enumerate(wins)]
    stats = paired(arm([True, False, True]), arm([False, True, True]))
    assert stats["outcomes"]["win"] == dict(both=1, left_only=1, right_only=1, neither=0)
    with pytest.raises(ValueError, match="Mismatched paired seed"):
        paired(arm([True, False]), arm([True, False])[::-1])
    seeds = {collection_seed(s, i) for s in SPLITS for i in range(192)}
    assert len(seeds) == 384 and not seeds.intersection(r["seed"] for r in arm([True] * 192))


def test_collection_resumes_and_publishes_first_200_only_once(tmp_path, monkeypatch, capsys):
    from concurrent.futures import Future
    from unittest.mock import Mock
    import pimc_expert as pilot

    recount = Mock(wraps=root_counts)
    monkeypatch.setattr(pilot, "root_counts", recount)
    monkeypatch.setattr(pilot, "collect_seed", object())
    calls = []

    class LocalPool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def submit(self, function, split, idx):
            seed = collection_seed(split, idx)
            calls.append(seed)
            # Exercise the real transaction and reporting paths with eight unique roots per seed.
            rows = [(f"{seed}-{i}", i, "act3_boss1", *([b""] * 7), 0., 1, 0.,
                     b"", b"", b"", "weak_evidence", b"{}") for i in range(8)]
            result = dict(receipt=dict(seed=seed, status="terminal"), skipped={}, errors=[],
                          search_ms=[5.] * 8, stages=dict(act3_boss1=dict(searched=8), act3_boss2={}))
            future = Future()
            future.set_result((rows, result))
            return future

    monkeypatch.setattr(pilot, "ProcessPoolExecutor", LocalPool)
    manifest = dict(goals=dict(train=200, validation=16), original=str(tmp_path / "source.npz"))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    args = SimpleNamespace(run=tmp_path, workers=2, max_waves=1)
    collect(args, manifest)
    assert capsys.readouterr().out.splitlines()[:-1] == [
        "validation seed 0: 8 searched; unique {'train': 0, 'validation': 8}",
        "train seed 0: 8 searched; unique {'train': 8, 'validation': 8}",
    ]
    assert not (tmp_path / "first-200.json").exists()
    assert not pilot.read(tmp_path / "collection.json")["complete"]
    args.max_waves = None
    collect(args, manifest)
    first = pilot.read(tmp_path / "first-200.json")
    assert first["unique_roots"] == first["search_ms"]["count"] == 200
    assert first["roots_per_hour"] > 0
    complete = pilot.read(tmp_path / "collection.json")
    assert complete["complete"] and complete["unique_roots"] == 224
    assert {s: v["unique_roots"] for s, v in complete["splits"].items()} == dict(train=208, validation=16)
    assert len(calls) == len(set(calls))
    assert recount.call_count == len(calls)
    calls.clear()
    recount.reset_mock()
    collect(args, manifest)
    recount.assert_not_called()
    assert pilot.read(tmp_path / "collection.json") == complete
    assert not calls and pilot.read(tmp_path / "first-200.json") == first
