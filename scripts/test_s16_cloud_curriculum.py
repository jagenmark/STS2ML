"""CPU unit tests for scripts/s16_cloud_curriculum.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s16_cloud_curriculum as s16c


def test_retry_only_shared_engine_log():
    exc = PermissionError(13, "locked", "engine.log")
    exc.winerror = 32
    assert s16c._retryable_replay_error(exc)
    exc.filename = "checkpoint.pt"
    assert not s16c._retryable_replay_error(exc)
    exc.filename = "engine.log"
    exc.winerror = 5
    assert not s16c._retryable_replay_error(exc)


def _make_opening(index: int, encounter: str, *, alive: bool, end_hp: int | None = None) -> dict:
    start = dict(
        id=f"S15_BLOCK1_{index:07d}",
        raw={"decision": "combat_play", "player": {"hp": 50, "max_hp": 70, "potions": []}},
        history=[],
        commands=[
            {"cmd": "action", "action": "omit_card", "args": {"card_index": 0}},
            {"cmd": "action", "action": "choose_card_reward_alternative", "args": {"option_id": "REROLL"}},
        ],
        opening=f"{index:064x}",
        hp=50,
        maxhp=70,
        potions=0,
        floor=15,
        loc=[3, 15],
        room="Boss",
        enemy=encounter.replace("|", "+"),
    )
    row = dict(index=index, act_floor=15, encounter=encounter, start=start, greedy_alive=alive)
    if alive:
        row["greedy_end_hp"] = end_hp if end_hp is not None else 12
    return row


def test_stage_s16_job_creates_valid_zip_without_ema_and_bridge_pending(tmp_path):
    eval_dir = tmp_path / "STS2Evaluator"
    eval_dir.mkdir()
    deaths = [_make_opening(0, "MONSTER.TEST_SUBJECT", alive=False)]
    bleeds = [_make_opening(1, "MONSTER.AEONGLASS", alive=True, end_hp=10)]

    rec = s16c.stage_s16_job(
        evaluator_dir=eval_dir,
        version=11776,
        run_name="STS2ML-s16-live-main",
        panel_sha256="a" * 64,
        actor_sha256="b" * 64,
        openings_rows=deaths,
        hp_bleed_rows=bleeds,
    )
    jid = rec["job"]["id"]
    zip_path = eval_dir / "jobs" / f"{jid}.zip"
    assert zip_path.is_file()
    assert (eval_dir / "s16-job.json").is_file()

    with zipfile.ZipFile(zip_path) as zf:
        assert set(zf.namelist()) == {"job.json", "openings.json"}
        job = json.loads(zf.read("job.json"))
        assert job["schema"] == 16
        assert job["mode"] == "solver_review"
        assert "ema" not in job
        openings = json.loads(zf.read("openings.json"))
        assert len(openings["openings"]) == 1
        assert len(openings["hp_bleed"]) == 1

    prompt = s16c.build_cloud_prompt(rec)
    assert "patch_cloud_evaluator.py" in prompt
    assert "STS2ML_CLOUD_EVAL_PATCH_V2" in prompt
    assert jid in prompt


def test_join_and_report_computes_valid_schema14_gap_weights(tmp_path):
    o0 = _make_opening(0, "MONSTER.TEST_SUBJECT", alive=False)
    o1 = _make_opening(1, "MONSTER.AEONGLASS", alive=False)
    o2 = _make_opening(2, "INFESTED_PRISM", alive=True, end_hp=10)
    jid = "c" * 64

    local_doc = dict(
        schema=16,
        version=11776,
        arm="ema",
        run="STS2ML-s16-live-main",
        receipt="d" * 64,
        panel_sha256="e" * 64,
        actor_sha256="f" * 64,
        k_draws=5,
        job_id=jid,
        job_bytes=1234,
        deaths=2,
        hp_bleed=1,
        trials=[
            dict(
                row_index=0,
                track="openings",
                index=0,
                seed=o0["start"]["id"],
                ordinal=5,
                encounter="MONSTER.TEST_SUBJECT",
                act_floor=15,
                loc=[3, 15],
                start_hp=50,
                start_potions=0,
                hp_loss=50,
                opening_sha256=s16c.sha256_obj(o0["start"]),
                greedy=dict(alive=False, hp=0, potions=0, steps=20),
                sampled=[dict(draw=k, seed=k, alive=(k == 1), hp=15 if k == 1 else 0, potions=0, steps=20) for k in range(1, 6)],
            ),
            dict(
                row_index=1,
                track="openings",
                index=1,
                seed=o1["start"]["id"],
                ordinal=6,
                encounter="MONSTER.AEONGLASS",
                act_floor=15,
                loc=[3, 15],
                start_hp=50,
                start_potions=0,
                hp_loss=50,
                opening_sha256=s16c.sha256_obj(o1["start"]),
                greedy=dict(alive=False, hp=0, potions=0, steps=22),
                sampled=[dict(draw=k, seed=k, alive=False, hp=0, potions=0, steps=22) for k in range(1, 6)],
            ),
            dict(
                row_index=2,
                track="hp_bleed",
                index=2,
                seed=o2["start"]["id"],
                ordinal=4,
                encounter="INFESTED_PRISM",
                act_floor=15,
                loc=[3, 15],
                start_hp=50,
                start_potions=0,
                hp_loss=40,
                opening_sha256=s16c.sha256_obj(o2["start"]),
                greedy=dict(alive=True, hp=10, potions=0, steps=18),
                sampled=[dict(draw=k, seed=k, alive=True, hp=25, potions=0, steps=18) for k in range(1, 6)],
            ),
        ],
    )

    cloud_env = dict(
        job_id=jid,
        schema=16,
        version=11776,
        status="complete",
        report=dict(
            planned=3,
            results=[
                dict(
                    index=0,
                    track="openings",
                    encounter="MONSTER.TEST_SUBJECT",
                    seed_id=o0["start"]["id"],
                    opening_sha256=s16c.sha256_obj(o0["start"]),
                    solver=dict(verified=True, alive=True, end_hp=20, potions_left=0, steps=15, seconds=1.2),
                ),
                dict(
                    index=1,
                    track="openings",
                    encounter="MONSTER.AEONGLASS",
                    seed_id=o1["start"]["id"],
                    opening_sha256=s16c.sha256_obj(o1["start"]),
                    solver=dict(verified=True, alive=False, end_hp=0, potions_left=0, steps=18, seconds=1.5),
                ),
                dict(
                    index=2,
                    track="hp_bleed",
                    encounter="INFESTED_PRISM",
                    seed_id=o2["start"]["id"],
                    opening_sha256=s16c.sha256_obj(o2["start"]),
                    solver=dict(verified=True, alive=True, end_hp=42, potions_left=0, steps=14, seconds=0.9),
                ),
            ],
            failures=[],
        ),
    )

    out_dir = tmp_path / "report"
    summary = s16c.join_and_report(local_doc=local_doc, cloud_envelope=cloud_env, out_dir=out_dir)
    assert summary["verified"] == 3
    assert summary["failed"] == 0
    assert summary["deaths"]["solver_rescues"] == 1
    assert summary["deaths"]["both_died"] == 1
    assert summary["hp_bleed"]["median_hp_gain"] == pytest.approx(32.0)
    assert (out_dir / "README.md").is_file()
    assert (out_dir / "fights.csv").is_file()
    assert (out_dir / "recommendation.json").is_file()
    assert (out_dir / "summary.json").is_file()

    # Verify schema14_gap.from_recommendation() accepts our recommendation.json
    weights = s16c.gap.from_recommendation(out_dir / "recommendation.json")
    assert weights["MONSTER.AEONGLASS"][1] == pytest.approx(1.0)
    assert weights["MONSTER.TEST_SUBJECT"][0] > weights["INFESTED_PRISM"][0] > 0.0
