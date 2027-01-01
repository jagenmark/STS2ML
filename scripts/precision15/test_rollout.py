"""CPU-only checks of PERF-19 timing boundaries and fail-closed gates."""

import json
from pathlib import Path
from types import SimpleNamespace
import pytest

import rollout as pilot
import report_rollout as report


def test_update_clock():
    row = dict(
        version=4101,
        nonfinite=0,
        lag=0,
        loss=0.21,
        lr=0.00015,
        normuon_lr=0.00015,
        steps=48,
        epochs=2,
        rows=98304,
        fresh=73728,
        practice=20000,
        seed_replay=4576,
    )
    pilot.validate(row, 4100, 1)
    pilot.validate(dict(row, version=4102, lag=1), 4100, 2)
    for k, v in (
        ("loss", float("inf")),
        ("lag", 1),
        ("nonfinite", 1),
        ("steps", 47),
        ("fresh", 0),
        ("normuon_lr", 0.0002),
        ("version", 4102),
    ):
        with pytest.raises(RuntimeError):
            pilot.validate({**row, k: v}, 4100, 1)


def test_separate_practice_replay():
    batch = SimpleNamespace(
        lanes={0: dict(practice=19500, replay=5076, episodes=[])},
        counts=[70610, 8333],
        metrics={"gap_seed_rows": 5076},
    )
    assert pilot.collect_stats(batch)["fresh"] == 73728
    batch.metrics["gap_seed_rows"] -= 1
    with pytest.raises(ValueError):
        pilot.collect_stats(batch)


def test_window_identity_and_timeout(tmp_path, monkeypatch):
    for name in ("STOP", "PAUSE"):
        path = tmp_path / name
        monkeypatch.setattr(pilot, name, path)
        path.write_bytes(pilot.TOKEN)
    (tmp_path / "watch.pid").write_text(str(pilot.os.getpid()))
    pilot.check_window(tmp_path)
    pilot.PAUSE.write_bytes(b"other operator")
    with pytest.raises(InterruptedError):
        pilot.check_window(tmp_path)
    pilot.PAUSE.write_bytes(pilot.TOKEN)
    monkeypatch.setattr(pilot.time, "time", lambda: pilot.STOP.stat().st_mtime + pilot.LIMIT)
    with pytest.raises(TimeoutError):
        pilot.check_window(tmp_path)


def test_drift_restores_decision_mix():
    def stratum(changes):
        return dict(
            n=128,
            greedy_changes=changes,
            mean_kl=changes / 1000,
            max_kl=0.02,
            mean_tv=0.01,
            entropy_delta=0.0,
            prob_abs_logp_error_gt_01=0.02,
        )

    sample = dict(counts=[9000, 1000], strata=dict(combat=stratum(2), macro=stratum(0)))
    result = report.drift([dict(sample=sample)])["weighted"]
    assert result["samples"] == 256 and result["top_changes"] == 2
    assert result["estimated_top_change_rate"] == pytest.approx(0.9 * 2 / 128)
    assert result["mean_kl"] == pytest.approx(0.0018)


def test_paired_rate_uses_total_time():
    def interval(name, i, t):
        return dict(
            origin=4100,
            arm=name,
            step=i,
            elapsed=t,
            collect_s=t - 0.1,
            collection=dict(fresh=73728),
            learner_last=False,
            update=dict(
                learner_s=20,
                per_decision=dict(board_tokens=36.0, menu_tokens=5.0),
                panel=[dict(behavior=dict(combined=0.01))],
                importance_weights=dict(all=dict(ess=0.97, outside_20pct=0.11)),
            ),
        )

    rows = [
        interval("bf16", 2, 30),
        interval("bf16", 3, 28),
        interval("ffn", 3, 29),
        interval("ffn", 2, 25),
    ]
    result = report.paired(rows)
    assert result["elapsed"]["speedup"] == pytest.approx(58 / 54)
    assert result["elapsed"]["ffn_faster"] == 1
    for bad in (rows[:-1], rows + [rows[-1]]):
        with pytest.raises(ValueError):
            report.paired(bad)


EVIDENCE = Path(__file__).resolve().parents[2] / "docs/evidence/perf19.json"


def test_full_report():
    result = report.read(EVIDENCE)
    stats = result["summary"]
    assert stats["warm"]["elapsed"]["ffn_faster"] == 9
    assert stats["warm"]["bf16"]["rows"] == stats["warm"]["ffn"]["rows"] == 9 * report.ROWS
    assert stats["including_first"]["ffn"]["intervals"] == 11
    assert stats["first"]["bf16"]["intervals"] == 2
    assert stats["fidelity"]["weighted"]["samples"] == 26 * 256
    assert result["operations"]["seconds_to_first_clean"] < 25 * 60


@pytest.mark.parametrize(
    "fault", ["state", "prior_batch", "restore", "gate", "nonfinite", "elapsed"]
)
def test_reject_invalid_evidence(fault):
    data = json.loads(EVIDENCE.read_bytes())
    events, ops = data["events"], data["operations"]
    if fault == "state":
        events[2]["proof"]["hashes"]["ema5m"] = "changed"
    elif fault == "prior_batch":
        # A valid collection duration from the wrong batch must fail.
        events[4]["update"]["collect_s"] = events[4]["collect_s"]
    elif fault == "restore":
        data["incident"]["restart"][0]["late"]["receipt"] = "changed"
    elif fault == "gate":
        ops["preflight"][3][1] = 25.99
    elif fault == "nonfinite":
        ops["updates"][1]["loss"] = float("nan")
    elif fault == "elapsed":
        ops["seconds_to_first_clean"] -= 1
    with pytest.raises(ValueError):
        report.audit(events, data["early"], data["incident"])
        report.check_restart(ops, events)
