import json

import pytest

from schema14_phase3_audit import compare, window


def test_matched_receipts_and_failures():
    a = [dict(seed=f"S14_EVAL_{i:07d}", win=i < 50, status="terminal", a1=True, a2=True,
              reached_a3_boss=True, act3_boss1_clear=True, step_limit=False) for i in range(192)]
    b = [dict(r, win=20 <= i < 80) for i, r in enumerate(a)]
    paired = compare(a, list(reversed(b)))["win"]
    assert paired["gained"] == 30 and paired["lost"] == 20
    assert paired["delta_pp"] == pytest.approx(1000/192)
    with pytest.raises(ValueError, match="Unpaired"):
        compare(a, b[:-1] + [b[0]])
    b[0]["status"] = "host_error"
    with pytest.raises(ValueError, match="Incomplete"):
        compare(a, b)


def test_published_window_reconciles_every_terminal_and_bucket(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    m = dict(version=28832, solver_mix="gap-v4", mode="full", stage=2, native_precision="bf16",
             effective_rows=8192, rows=98304, practice_lanes=6, horizon=4096, terminal=3,
             mode_full_rows=78000, mode_practice_rows=20304, practice_episodes=1, practice_wins=1,
             seed_replay_episodes=1, seed_replay_wins=1, memory_mode="full", clipped_steps=0,
             value_outside_rows=0, continuation_outside_rows=0, combat_start_kl=.01, macro_start_kl=.01,
             combat_behavior_kl=.02, combat_clip=.1, full_combat_start_kl=.01,
             practice_combat_start_kl=.01, ema_decay=.99,
             practice_selection=dict(gap_target_rows=20000, gap_opening_X=20000, gap_seed_rows=4576))
    e = dict(version=28832, win=False, a1=True, a2=True, act3_boss1_clear=False, step_limit=False)

    def check():
        for name, row in (("metrics", m), ("episodes", e)):
            (train / f"{name}-28832-id.jsonl").write_text(
                "".join(json.dumps(dict(row, version=v)) + "\n" for v in range(28832, 28848)))
        return window(tmp_path, dict(generation=28832, segment="id"), 28832, 28848, "gap-v4")

    assert check()["fresh_pct"] == 0
    m["terminal"] += 1
    with pytest.raises(ValueError, match="Terminal"):
        check()
    m["terminal"] -= 1
    m["practice_selection"]["gap_seed_rows"] -= 1
    with pytest.raises(ValueError, match="gap rows"):
        check()
