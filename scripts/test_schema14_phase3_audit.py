import builtins
import json
import sys

import pytest

import schema14_phase3_audit as audit
from schema14_phase3_audit import compare, window


def panels():
    a = [dict(seed=f"S14_EVAL_{i:07d}", win=i < 50, status="terminal", a1=True, a2=True,
              reached_a3_boss=True, act3_boss1_clear=True, step_limit=False) for i in range(192)]
    b = [dict(r, win=20 <= i < 80) for i, r in enumerate(a)]
    return a, b


def test_matched_receipts_and_failures():
    a, b = panels()
    paired = compare(a, list(reversed(b)))["win"]
    assert paired["gained"] == 30 and paired["lost"] == 20
    assert paired["delta_pp"] == pytest.approx(1000/192)
    assert paired["paired_bootstrap_95_pp"] == [-2.083, 12.5]
    with pytest.raises(ValueError, match="Unpaired"):
        compare(a, b[:-1] + [b[0]])
    b[0]["status"] = "host_error"
    with pytest.raises(ValueError, match="Incomplete"):
        compare(a, b)


def test_compare_without_numpy(monkeypatch):
    a, b = panels()
    expected = compare(a, b)
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert compare(a, b[::-1]) == expected


def test_dense_compare_does_not_import_cold_numpy(monkeypatch):
    a, b = panels()
    original_import = builtins.__import__

    def forbid_numpy(name, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            pytest.fail("cold comparison attempted to import NumPy")
        return original_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "numpy", raising=False)
    monkeypatch.setattr(builtins, "__import__", forbid_numpy)
    assert compare(a, b)["win"]["paired_bootstrap_95_pp"] == [-2.083, 12.5]


def test_sparse_and_invalid_panels_skip_bootstrap(monkeypatch):
    a, _ = panels()
    b = [dict(r, win=i < 59) for i, r in enumerate(a)]
    monkeypatch.setattr(audit, "bootstrap_sums", lambda diff: pytest.fail("unexpected bootstrap"))
    assert "paired_bootstrap_95_pp" not in compare(a, b)["win"]
    b[59]["win"] = 1
    with pytest.raises(ValueError, match="Incomplete"):
        compare(a, b)
    b[59].update(win=True, step_limit=True, status="step_limit")
    with pytest.raises(ValueError, match="Incomplete"):
        compare(a, b)
    with pytest.raises(ValueError, match="Unpaired"):
        compare(a, b[:-1])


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
