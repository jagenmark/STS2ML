"""Synthetic receipts only. No engine, CUDA, actor or game files needed."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from pimc_search_yield import paired_effect, report


def fixture(folder, legacy=False):
    (folder / "pairs").mkdir()
    (folder / "unmatched").mkdir()
    (folder / "ema-source.npz").write_bytes(b"frozen")
    digest = sha256(b"frozen").hexdigest()
    target = dict(act=1, room="Elite", stage="other", encounter=None)
    manifest = dict(pairs=3, targets=dict(elite=target), budgets=dict(elite={"max_roots_per_seed": 4}),
                    protocol=dict(seed_start=0, seeds=6, checkpoint_sha256=digest))
    if legacy:
        manifest = dict(pairs=3, sha256=digest)
    (folder / "manifest.json").write_text(json.dumps(manifest))


def pair(index=0):
    probe = dict(floor=6, encounter="MONSTER.ONE", digest="same", hp_in=42, hp_out=20,
                 survived=True, act=1, room="Elite", stage="other")
    baseline = dict(seed=f"TIME1129_EVAL_{index:07d}", win=False, status="terminal", probe=probe)
    alternative = deepcopy(baseline)
    alternative.update(win=True)
    root = dict(choice=1, baseline=0, fight=[1, 6, "Elite"], boss_stage="other")
    return dict(group="elite", index=index, searches=1, switches=1, baseline=baseline, pimc=alternative,
                roots=[root], seconds=90, boss_stages={"other": {"searched": 1}}, retries=1, skipped={},
                profile={"search_ms": {"mean": 500, "count": 1}})


def write(folder, row, category="pairs"):
    (folder / category / f'elite-{row["index"]:04d}.json').write_text(json.dumps(row))


def test_shared_receipts_are_explicit_and_never_hide_a_switch(tmp_path):
    fixture(tmp_path)
    same = pair()
    same["roots"][0]["choice"] = 0
    same.update(shared_episode=True, switches=0, pimc=deepcopy(same["baseline"]))
    write(tmp_path, same)
    with pytest.raises(ValueError, match="Shared receipt"):
        report(tmp_path)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dict(json.loads(path.read_bytes()), share_unchanged=True, lane_processes=4)))
    output = report(tmp_path)
    assert output["share_unchanged"] is True and output["lane_processes"] == 4
    assert output["groups"]["elite"]["shared_episodes"] == 1
    changed = pair()
    changed["shared_episode"] = True
    write(tmp_path, changed)
    with pytest.raises(ValueError, match="Shared receipt"):
        report(tmp_path)
    # A mismatched non-outcome field is invalid too, even when both
    # reported the same fight, status and win.
    same["pimc"]["steps"] = 100
    write(tmp_path, same)
    with pytest.raises(ValueError, match="Shared receipt"):
        report(tmp_path)


def test_keep_zero_search_caps_nonreach_and_failed_seeds(tmp_path):
    fixture(tmp_path)
    write(tmp_path, pair())
    zero = pair(1)
    zero.update(roots=[], searches=0, switches=0, profile={}, boss_stages={"other": {"searched": 0}})
    zero["pimc"] = deepcopy(zero["baseline"])
    write(tmp_path, zero)
    skipped = deepcopy(zero)
    skipped["index"] = 2
    for arm in ("baseline", "pimc"):
        skipped[arm].update(seed="TIME1129_EVAL_0000002", probe=None)
    write(tmp_path, skipped)
    write(tmp_path, dict(group="elite", index=3, error="diverged"), "unmatched")
    capped = pair(4)
    capped["baseline"]["win"] = True
    capped["pimc"].update(win=False, status="step_limit")
    capped["pimc"]["probe"].update(survived=None, hp_out=None)
    write(tmp_path, capped)
    all_seeds = report(tmp_path)["groups"]["elite"]
    assert (all_seeds["matched"], all_seeds["not_reached"], all_seeds["unmatched_indices"]) == (4, 1, [3])
    assert all_seeds["caps"]["pimc"] == 1
    assert all_seeds["attempted_win_delta_pp_range"] == [-20, 20]
    effect = all_seeds["reached_effect"]
    assert effect["reached"] == 3 and effect["searched"] == 2 and effect["completed"] == 2
    assert effect["win_effect"]["net"] == 0
    assert effect["successful_search_seconds"] == 1
    assert all_seeds["matched_pair_seconds"] == 360
    # A withheld receipt is not even parsed in the discovery partition.
    (tmp_path / "pairs" / "elite-0004.json").write_text("deliberately unreadable")
    early = report(tmp_path, before_index=3)["groups"]["elite"]
    assert early["unmatched_indices"] == []
    assert early["reached_effect"]["win_effect"]["delta_pp"] == 50
    assert early["reached_effect"]["extra_wins_per_search_minute"] == 120


def test_legacy_has_no_search_timing(tmp_path):
    fixture(tmp_path, legacy=True)
    r = pair()
    del r["roots"], r["profile"]
    write(tmp_path, r)
    result = report(tmp_path)["groups"]
    assert result["elite"]["reached_effect"]["extra_wins_per_search_minute"] is None
    assert result["elite"]["reached_effect"]["extra_wins_per_100_roots"] == 100
    assert result["boss"]["reached_effect"] is None


@pytest.mark.parametrize("problem", ["seed", "opening", "fight", "failed", "timer", "checkpoint", "noswitch"])
def test_reject_bad_evidence(tmp_path, problem):
    fixture(tmp_path)
    r = pair()
    if problem == "seed":
        r["pimc"]["seed"] = "other"
    if problem == "opening":
        r["pimc"]["probe"]["hp_in"] += 1
    if problem == "fight":
        r["roots"][0]["fight"][1] += 1
    if problem == "failed":
        write(tmp_path, dict(index=0, group="elite"), "unmatched")
    if problem == "timer":
        r["profile"]["search_ms"]["count"] = 2
    if problem == "checkpoint":
        (tmp_path / "ema-source.npz").write_bytes(b"other")
    if problem == "noswitch":
        r["switches"] = r["roots"][0]["choice"] = 0
    write(tmp_path, r)
    with pytest.raises(ValueError):
        report(tmp_path)


def test_exact_bounds_do_not_collapse_on_ties_or_small_samples():
    assert paired_effect([]) is None
    lo, hi = paired_effect([0] * 5)["simultaneous_95_pp"]
    assert lo < 0 < hi
    assert hi == pytest.approx((1 - (.05 / 4) ** (1 / 5)) * 100)
    assert paired_effect([0] * 5, 11)["simultaneous_95_pp"][1] > hi
    assert paired_effect([1] * 50, 11)["simultaneous_95_pp"][0] > 0
    assert paired_effect([-1] * 50, 11)["simultaneous_95_pp"][1] < 0
