"""Opt-in CPU simulator checks. Run explicitly with S14_HOST_CHECK=1 under the CPU lock."""
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import random
import shutil

import pytest

from schema14_env import Lane, _RUNTIME
from schema14_private import build_private_vocab, from_initial_save
from schema14_public import encode_public
from schema14_actions import encode_actions
from schema14_vocab import build_public_vocab

pytestmark = pytest.mark.skipif(os.getenv("S14_HOST_CHECK") != "1", reason="Private host opt-in")
ROOT = Path(__file__).resolve().parents[3]


def guard():
    main = ROOT / "artifacts/public-ppo-schema13-v114-main"
    if (main / "STOP").exists():
        # Permit only the hash-pinned retirement when the live main journal is stale.
        from schema14_native_build import _guard
        return _guard()
    if (ROOT / "perf04-runs/main01.lock").exists():
        raise RuntimeError("Training pause or startup")
    with (main / "ram.jsonl").open("rb") as stream:
        stream.seek(-min(8192, os.fstat(stream.fileno()).st_size), 2)
        ram = json.loads(stream.read().splitlines()[-1])
    if (shutil.disk_usage(ROOT).free < 15 * 2**30 or ram["available"] < 5 * 2**30
            or ram["commit_free"] < 8 * 2**30):
        raise RuntimeError("Insufficient headroom")


def test_capture_and_restore(tmp_path):
    from schema14_tensor import _terms

    guard()
    names = build_private_vocab(_RUNTIME)
    table = build_public_vocab()
    total = Counter()
    with closing(Lane.fast18b(tmp_path)) as lane:
        for index in range(1, 5):
            seed = f"S14_CHECK_{index:03d}"
            traces = []
            for capture in (False, True):
                guard()
                rng = random.Random(140 + index)
                f = lane.reset(seed)
                if capture:
                    record = from_initial_save(lane.initial_save(), lane=0,
                                               trajectory=index, vocab=names)
                    assert set(record.missing) == {"draw_order", "acts[0].rooms.second_boss_id",
                                                   "acts[1].rooms.second_boss_id"}
                trace = [lane.snapshot()["digest"]]
                while not f.done and f.steps < 160:
                    if f.steps % 32 == 0:
                        guard()
                    if f.steps == 12:
                        checkpoint = lane.snapshot()
                    state = f.state
                    public = encode_public(state)
                    actions = encode_actions(state, f.actions, public)
                    for side in (public, actions):
                        for row in side["records"]:
                            for term, _ in _terms(row):
                                assert term in table, (index, f.steps, state["decision"], term)
                    if not capture:
                        total[state["decision"]] += 1
                    options = [a for a in f.actions if a.kind == "play_card"] or f.actions
                    f = lane.step(rng.choice(options))
                    trace.append(lane.snapshot()["digest"])
                    if capture:
                        assert trace[-1] == traces[0][f.steps], (index, f.steps)
                assert f.steps > 12
                traces.append(trace)
            assert traces[0] == traces[1]
            end = lane.snapshot()
            lane.restore(checkpoint)
            for _, choice in end["choices"][12:]:
                if lane.frame.steps % 32 == 0:
                    guard()
                lane.step(lane.frame.actions[choice])
                assert lane.snapshot()["digest"] == trace[lane.frame.steps]
            assert lane.snapshot() == end
            print(index, f.steps, f.done, len(record.future_ids))
    print(dict(total))


def test_real_native_update_and_disk_resume(tmp_path):
    from schema14_pipeline import Plan, Shape, fast18b_pipeline
    from test_schema14_training import assert_identical

    guard()
    args = dict(folder=tmp_path, lane_count=1, dll=os.environ["S14_TEST_DLL"], seed=141,
                plan=Plan(initial_rows=8, effective_rows=4, micro_rows=2),
                shape=Shape(32, 2, 4, 64), capture_private=True)
    file = tmp_path / "v1.pt"
    with fast18b_pipeline(**args) as run:
        assert run.step()["policy_lag"] == 0
        run.save(file)
        expected = run.step()
        assert expected["policy_lag"] == 1
        state = run.run.checkpoint()
    guard()
    with fast18b_pipeline(**args, resume=file) as resumed:
        assert resumed.step() == expected
        assert_identical(resumed.run.checkpoint(), state)


def test_row_wire_plain_frame_parity_and_restore(tmp_path):
    from schema14_env import _Fast18b
    guard()
    with closing(Lane(_Fast18b(tmp_path, fast=False))) as plain, closing(Lane.fast18b(tmp_path)) as fast:
        assert fast._host._rows is not None
        for seed in ("S14_ROWS_1", "S14_ROWS_2"):
            f = fast.reset(seed)
            assert f == plain.reset(seed)
            # Process wall time is independently stamped by each host.
            saves = [lane.initial_save() for lane in (fast, plain)]
            for save in saves:
                for key in ("run_time", "start_time", "save_time"):
                    save.pop(key, None)
            assert saves[0] == saves[1]
            rng = random.Random(37)
            for i in range(96):
                if f.done:
                    break
                j = rng.randrange(len(f.actions))
                f = fast.step(f.actions[j])
                assert f == plain.step(plain.frame.actions[j])
                assert plain.snapshot() == fast.snapshot()
                if i == 16:
                    f = fast.restore(plain.snapshot())
                    assert f == plain.frame
            assert fast._host._rows.hits > 0
            assert fast.restore(plain.snapshot()) == plain.frame
        print("row references", fast._host._rows.hits, fast._host._rows.serial)


def test_three_interleaved_lanes_match_serial(tmp_path):
    from schema14_collect import FrozenBehavior
    from schema14_packed import Encoder
    from schema14_pipeline import Plan, Shape, fast18b_pipeline
    from schema14_shard import encode
    from schema14_workers import _interleaved

    def trace(interleave):
        guard()
        with fast18b_pipeline(tmp_path, lane_count=3, dll=os.environ["S14_TEST_DLL"],
                              seed=141, plan=Plan(micro_rows=256), shape=Shape(32, 2, 4, 64),
                              capture_private=True) as p:
            behavior = FrozenBehavior.from_training(p.dll, p.run)
            encoder = Encoder(p.run.learner.vocab)
            lanes = dict(enumerate(p.collectors))
            if interleave:
                result = _interleaved(lanes, 64, behavior, encoder, None)
            else:
                result = ((i, lane.collect(64, behavior, encoder=encoder), lane.checkpoint())
                          for i, lane in lanes.items())
            return {i: encode(rows, stream) for i, rows, stream in result}

    assert trace(True) == trace(False)
