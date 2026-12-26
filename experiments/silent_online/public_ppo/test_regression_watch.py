"""RL-04 uses closed summaries only. No fixtures from live training or evaluation."""

import io
import json
from pathlib import Path
from random import Random
import sys

import pytest

import regression_watch as watch
import regression_watch_panels as panels


def sample(wins):
    rows = [[128*i, 5000, 4000, 3000, 2500, 1500, w, 1] for i, w in enumerate(wins)]
    return dict(stages=list(watch.STAGES), history=rows)


def primary(source, cutoff=None):
    rows = watch.history(source, cutoff)
    return watch.monitor(rows, watch.WIN)


def test_persistent_hit_waits_for_disjoint_data_and_recovers():
    source = sample([500]*8 + [300]*6 + [500]*2)
    result = primary(source)
    events = result["trace"]
    assert [r["event"] for r in events] == ["watch", "confirmed", "ongoing", "recovered"]
    assert [r["at"]//128 for r in events] == [10, 12, 14, 16]
    assert {r["reference_start"] for r in events} == {0}
    assert events[0]["at"] == events[1]["test_start"]
    assert primary(source, 12*128-1)["state"] == "watch"
    assert result["state"] == "clear"
    assert watch.confirmations(result) == [12*128]


def test_transient_and_rare_collapse():
    transient = primary(sample([500]*8 + [300]*2 + [500]*2))
    assert [r["event"] for r in transient["trace"]] == ["watch", "unconfirmed"]
    assert primary(sample([0]*12))["state"] == "insufficient"
    assert primary(sample([500]*8 + [0]*4))["state"] == "confirmed"
    assert primary(sample([])) == dict(state="warming_up", next_locked_check=None, trace=[])
    assert primary(sample([500]*9))["trace"] == []


def test_inclusive_loss_threshold_but_strict_recovery_threshold():
    # 0.12 - 0.11 rounds just below 0.01 in binary floating point.
    observations = sample([600]*8 + [550]*4 + [575]*2 + [580]*2)
    assert [r["event"] for r in primary(observations)["trace"]] == [
        "watch", "confirmed", "ongoing", "recovered"]


def test_gaps_and_sparse_rows_break_confirmation_only_when_observable():
    source = sample([500]*8 + [300]*5)
    del source["history"][10]
    result = primary(source)
    assert result["state"] == "warming_up"
    assert result["trace"][-1] == dict(at=12*128, event="gap", state="warming_up")
    assert primary(source, 11*128)["state"] == "watch"
    assert watch.replay(watch.history(source))["last_matched_periods"] is None
    source["history"][-1][1:] = [100, 80, 60, 40, 20, 8, 0]
    assert primary(source)["trace"][-1]["event"] == "sparse"


def test_stage_drift_can_be_hidden_by_wins_and_can_be_unobservable():
    source = sample([500]*12)
    for row in source["history"][8:]:
        row[3] = 2600
    results = watch.replay(watch.history(source))
    assert results["confirmed_at"]["conditional_act2_clear"] == [12*128]
    assert results["confirmed_at"]["fresh_win"] == []
    source["history"][-1][5:7] = [0, 0]
    results = watch.replay(watch.history(source))
    assert results["watches"]["conditional_win"]["trace"][-1]["event"] == "sparse"
    assert watch.summary(watch.history(source)[-1:])["conditional"][-1] is None


def test_rates_pool_exposures_and_cap_losses():
    source = sample([500]*10)
    source["history"][-1][1:] = [2500, 2000, 1500, 1200, 750, 100, 20]
    r = primary(source)["trace"][0]
    assert r["before"] == [4000, 40000]
    assert r["after"] == [600, 7500]
    assert r["delta"] == pytest.approx(-.02)


def test_clustered_noise_and_effect_threshold_block_false_confidence():
    sustained = primary(sample([500]*8 + [400]*4))
    volatile = primary(sample([300, 300, 700, 700]*2 + [400]*4))
    assert sustained["state"] == "confirmed"
    assert volatile["state"] == "clear"
    assert volatile["trace"][0]["se"] > sustained["trace"][0]["se"]
    assert primary(sample([500]*8 + [460]*4))["state"] == "clear"


@pytest.mark.parametrize("index, value", [(0, 0), (0, 130), (1, -1), (2, 5001), (3, 0),
                                         (4, None), (5, True), (6, 1.0), (7, 4501)])
def test_bad_counts_and_order_are_rejected(index, value):
    data = sample([500]*2)
    data["history"][1][index] = value
    with pytest.raises(ValueError):
        watch.history(data)


def test_prefix_is_invariant_to_future_counts_and_suppresses_panels(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Unexpected retrospective read")

    data = sample([500]*8 + [300]*4)
    monkeypatch.setattr(watch, "panels", forbidden)
    monkeypatch.setattr(watch, "audit", forbidden)
    monkeypatch.setattr(watch, "archived", lambda name: data)
    expected = watch.report(as_of=10*128)
    assert "retrospective" not in expected and "diagnostics_only" not in expected
    data["history"][10][6] = -1
    assert watch.report(as_of=11*128-1) == expected
    with pytest.raises(ValueError):
        watch.report(as_of=11*128)


@pytest.fixture(scope="module")
def full():
    return watch.report()


def test_every_historical_prefix_has_the_same_trace(full):
    for row in full["replay"]["history"]:
        cutoff = row[0] + watch.WIDTH
        prefix = watch.report(as_of=cutoff)
        for key, rec in full["replay"]["watches"].items():
            earlier = [r for r in rec["trace"] if r["at"] <= cutoff]
            assert prefix["replay"]["watches"][key]["trace"] == earlier


@pytest.mark.parametrize("version", [20570, 20826, 21082, 21338])
def test_previously_saved_grids_match_without_double_counting(version):
    old = watch.history(panels.archived(f"decision-win-trend-v{version}.json"))
    prefix = watch.report(as_of=version)["replay"]["history"]
    assert prefix[-len(old):] == old
    if version == 20570:
        assert prefix == old


def test_published_results_and_calibration(full):
    assert full["summary"] == json.loads(Path(__file__).with_name(
        "regression_watch_report.json").read_bytes())
    assert full["summary"]["confirmed_at"]["fresh_win"] == [20698]
    assert full["summary"]["confirmed_at"]["conditional_act2_clear"] == [19418]
    assert full["replay"]["last_matched_periods"][1]["counts"] == [
        46642, 34573, 22316, 17363, 10167, 3256]
    assert full["retrospective"]["offline_triage_criterion_met"]
    assert full["retrospective"]["published_follow_up"]["games_outside_grid"] == 134
    assert json.dumps(full, allow_nan=False)


@pytest.mark.parametrize("wins, possible", [
    ([600]*8 + [550]*4, True),  # Inclusive threshold against the locked reference.
    ([600]*8 + [550]*3, False),
    ([600]*8 + [550]*3 + [551], False),
    ([600]*9 + [550]*4, True),  # Last possible start, shifted by one.
    ([600]*8 + [550]*4 + [600]*2, True),
    ([600]*8 + [550]*2 + [600]*2, False),
])
def test_calibration_screen(wins, possible):
    rows = watch.history(sample(wins))
    assert watch._possible_confirmation(rows, watch.WIN) is possible
    assert bool(watch.confirmations(watch.monitor(rows, watch.WIN))) is possible


def test_calibration_matches_unscreened_draws(monkeypatch):
    rng = Random(859)
    controls = list(range(watch.CONTROLS[0], watch.CONTROLS[-1], watch.WIDTH))
    cases = []
    for _ in range(8):
        rows = [(v, *sorted(rng.sample(range(500, 6000), 6), reverse=True), 0)
                for v in controls]
        assert watch._can_screen(rows)
        cases.append(rows)
    for index, value in [(3, 99), (6, 1.0), (7, -1)]:
        rows = [list(r) for r in cases[0]]
        rows[0][index] = value
        assert not watch._can_screen(rows)
        cases.append(rows)
    actual = [watch.calibrate(rows, draws=5) for rows in cases]
    monkeypatch.setattr(watch, "_can_screen", lambda sample: False)
    assert actual == [watch.calibrate(rows, draws=5) for rows in cases]
    for index, value in [(0, 0), (1, 499), (5, 99)]:
        rows = [list(r) for r in cases[0]]
        rows[1][index] = value
        with pytest.raises(ValueError, match="Missing or sparse"):
            watch.calibrate(rows)


def test_panels_keep_clusters_and_denominators_separate(full):
    d = full["diagnostics_only"]
    assert all("unavailable" not in v for v in d.values())
    assert d["fixed_publications"]["data"]["raw"]["combat"]["critic_reversals"] == 63
    assert d["paired_players"]["data"]["win_contrasts"]["ema21618-raw21618"]["delta"] == 3/2048
    band = d["ema_menus"]["data"]["origins"]["AAA"]["rest_by_act_hp"]["act2"]["upper_to_90"]
    cell = band["SMITH"]
    assert cell["delta"] < 0 < band["HEAL"]["delta"]
    assert (cell["menus"], cell["seeds"]) == (1598, 950)
    assert panels.menu(dict(cell, difference=cell["delta"], seeds=29))["cluster95"] is None
    assert panels.menu(None) is None
    assert d["boss_entries"]["data"]["2"]["same_enemy"]["AAA"]["n"] == 201
    assert d["boss_switches"]["data"]["AAA-ABA"]["outcome"] == "reach_last"
    assert d["boss_switches"]["data"]["AAA-AAB"]["outcome"] == "win"
    assert min(c["n"] for r in d["card_offers"]["data"].values() for c in r["cards"].values()) >= 30


def test_missing_diagnostic_cannot_raise_or_erase_a_signal(monkeypatch):
    def missing(name):
        raise FileNotFoundError(name)

    monkeypatch.setattr(panels, "archived", missing)
    assert all("unavailable" in rec for rec in panels.panels().values())
    assert watch.report(data=sample([500]*8+[200]*4))["summary"]["states"]["fresh_win"] == "confirmed"


def test_cli_accepts_small_summaries_only(monkeypatch, capsys):
    def stdin(raw):
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw)))

    stdin(json.dumps(sample([500]*8+[200]*4)).encode())
    watch.main(["--stdin", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["summary"]["confirmed_at"]["fresh_win"] == [12*128]
    assert "retrospective" not in out
    for payload in (b"{}", b"null", b" "*watch.MAX_BYTES+b"{}"):
        stdin(payload)
        with pytest.raises(SystemExit) as exc:
            watch.main(["--stdin"])
        assert exc.value.code == 2
