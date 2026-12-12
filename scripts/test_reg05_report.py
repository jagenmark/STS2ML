"""REG-05 controls. Reuse committed seed strings without launching the evaluator."""
from collections import Counter
import copy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reg05_collect as collector
import reg05_report as report


def test_reject_outside_window_and_leave_shutdown_margin():
    assert not collector.window(collector.OPEN-1)
    assert collector.window(collector.OPEN)
    assert collector.window(collector.CLOSE-91)
    assert not collector.window(collector.CLOSE-90)
    assert not collector.window(collector.CLOSE)


def test_partial_or_extra_assignments_never_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    for i in range(31):
        (tmp_path / f"mid-{report.FIRST + i*128}").mkdir()
    with pytest.raises(RuntimeError, match="assignments"):
        report.verify_groups()
    (tmp_path / "mid-extra").mkdir()
    with pytest.raises(RuntimeError, match="assignments"):
        report.verify_groups()


def example():
    # An artificial identity control with the same game outcomes for middle and start.
    base = report.read(report.ORIGINAL)
    start, end = [base["panels"][key] for key in ("start", "A")]
    panel = dict(start, endpoint=report.PIN)
    pin = report.tracked_sha(report.HERE, crlf=False)
    cfg = dict(base["design"], endpoints={"mid": report.PIN}, order=["mid"]*4, runner=pin, wrapper=pin)
    equal = dict(first=report.FIRST, seeds=report.N, both=250, neither=3846, wins=[250, 250],
                 gained=0, lost=0, exact_two_sided_p=1., floor_delta=0., win_delta=0., bootstrap95=[0., 0.])
    joint = Counter(("11" if a == "5" else "00") + ("1" if b == "5" else "0")
                    for a, b in zip(start["stages"], end["stages"], strict=True))
    final = base["pairs"]["A_minus_start"]
    return dict(reference_sha256=report.tracked_sha(report.ORIGINAL, crlf=True), design=cfg, mid=panel,
                draws=20000, seed=17664, pairs=dict(mid_minus_start=equal, A_minus_start=final,
                                                    A_minus_mid=copy.deepcopy(final)),
                prioritize_independent_replication=False, wins_start_mid_A=dict(joint))


def test_identity_does_not_authorize_replication():
    assert not report.verify(example())["prioritize_independent_replication"]


def test_complete_published_panel():
    data = report.verify(report.read(report.EVIDENCE / "ppo-ema-v22016.json"))
    assert data["prioritize_independent_replication"]
    assert data["pairs"]["mid_minus_start"]["wins"] == [250, 472]
    assert data["pairs"]["A_minus_mid"]["wins"] == [472, 446]


def test_fresh_checkout_line_endings(tmp_path, monkeypatch):
    for key, newline in [("ORIGINAL", "\n"), ("HERE", "\r\n")]:
        source = getattr(report, key)
        path = tmp_path / source.name
        path.write_text(source.read_text(encoding="utf-8"), encoding="utf-8", newline=newline)
        monkeypatch.setattr(report, key, path)
    test_complete_published_panel()
    with report.HERE.open("ab") as stream:
        stream.write(b"# edited")
    with pytest.raises(RuntimeError, match="collector"):
        test_complete_published_panel()


@pytest.mark.parametrize("name", ["actor", "sampling", "short", "wrong_seed", "unknown", "cap",
                                  "count", "interval", "decision", "joint"])
def test_changed_evidence_rejected(name):
    data = example()
    if name == "actor":
        data["design"]["dll"] = "other"
    elif name == "sampling":
        data["design"]["weights"] = "raw"
    elif name == "short":
        data["mid"]["stages"] = data["mid"]["stages"][:-1]
    elif name == "wrong_seed":
        data["seed"] += 1
    elif name == "unknown":
        data["mid"]["stages"] = "6"+data["mid"]["stages"][1:]
    elif name == "cap":
        data["mid"]["caps"] = 1
    elif name == "count":
        data["mid"]["counts"][-1] += 1
    elif name == "interval":
        data["pairs"]["A_minus_mid"]["bootstrap95"][0] += .01
    elif name == "decision":
        data["prioritize_independent_replication"] = True
    else:
        data["wins_start_mid_A"]["111"] += 1
    with pytest.raises(RuntimeError):
        report.verify(data)
