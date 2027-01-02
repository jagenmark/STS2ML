"""Exercise the sibling dashboard with a temporary journal and real reader."""

import json
from pathlib import Path
from time import perf_counter

import pytest

from ..live import Segment
from ..overlap_runner import digest, write_json


def test_dashboard(tmp_path, monkeypatch):
    notes = Path(__file__).resolve().parents[6] / "sts2notes"
    if not (notes / "live_training.py").exists():
        pytest.skip("Sibling sts2notes checkout unavailable")
    monkeypatch.syspath_prepend(str(notes))
    import live_training as lt

    root = tmp_path / "public-ppo-schema15-v114-main"
    root.mkdir()
    reader = lt.LiveTraining(tmp_path)
    journal = Segment(root, 0, "normuon", 5e-4)
    assert not reader.ready_spans(15)
    for version in (1, 2):
        end = perf_counter()
        score = dict(combat=0.001, macro=0.002)
        row = dict(
            version=version,
            terminal=3,
            lag=0,
            rows=98304,
            steps=24,
            optimizer="normuon",
            lr=1e-5,
            micro=512,
            practice=20000,
            seed_replay=4576,
            fresh=73728,
            private=12345678,
            learner_start=end - 10,
            learner_end=end,
            learner_s=10,
            panel_choice_counts=[50000, 5000],
            panel=[dict(start=score, behavior=score)],
            combat_entropy=1.0,
            macro_entropy=0.5,
            approximate_kl=0.001,
            combat_approximate_kl=0.001,
            macro_approximate_kl=0.002,
            combat_clip_fraction=0.01,
            macro_clip_fraction=0.02,
        )
        episodes = [
            dict(
                offset=3,
                lane=7,
                status="terminal",
                floor=52,
                act=3,
                act_floor=16,
                win=True,
                act1_name="Overgrowth",
            ),
            dict(offset=1, lane=0, practice=True, win=True),
            dict(offset=2, lane=1, seed_replay=True, win=True),
        ]
        journal.record(row, episodes, [12, 20, 30])
        # Without a running trainer the dashboard clips history to the last publication.
        ckpt = journal.train / f"v{version}.pt"
        ckpt.write_bytes(b"dashboard fixture")
        receipt = ckpt.with_suffix(".json")
        write_json(
            receipt,
            dict(
                contract=dict(schema=15, clock=dict(version=version)),
                sha256=digest(ckpt),
                bytes=ckpt.stat().st_size,
            ),
        )
        write_json(journal.train / "latest.json", dict(version=version, receipt=digest(receipt)))
        reader.refresh()
        assert reader._data["schema"] == 15
        assert reader._data["generation"] == version
        assert reader._data["phase4_decisions"] == 98304 * version
        assert reader._data["phase4_totals"]["win"] == version
        assert len(reader._data["episodes"]) == version
        latest = reader.dashboard.slim["latest"]
        assert latest["unique"] == 98304
        assert latest["fresh_decision_fraction"] == 0.75
        assert latest["encounter_decision_fraction"] == 20000 / 98304
        assert latest["seed_decision_fraction"] == 4576 / 98304
        assert reader.dashboard.slim["memory"]["available"] == 12
    journal.close("stop")
    reader.refresh()
    assert reader._data["phase4_totals"]["win"] == 2
    assert reader._data["replayed_episodes"] == 4
    assert reader.runs[15].summary.receipts == 2
    assert not (root / "supervisor.pid").exists()
    assert json.loads((root / "segments.jsonl").read_text().splitlines()[-1])["end_generation"] == 2


def test_live_cli_and_stop(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import sys
    from .. import kickstart, overlap_runner, s15_main

    live = tmp_path / "public-ppo-schema15-v114-main"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kickstart, "LIVE", live)
    monkeypatch.setattr(s15_main, "exclusive", nullcontext)
    monkeypatch.setattr(overlap_runner, "restart_gate", lambda: [])
    calls = []
    monkeypatch.setattr(overlap_runner, "run", lambda *a, **kw: calls.append((a, kw)))
    args = [
        "schema15.s15_main",
        "--live",
        live.name,
        "--optimizer",
        "normuon",
        "--normuon-lr",
        "5e-4",
        "--updates",
        "51",
    ]
    monkeypatch.setattr(sys, "argv", args + ["--init-from-student", str(kickstart.STUDENT)])
    s15_main.main()
    assert calls[0][0] == (live, (4, 256, 768), 512, 51, False)
    assert calls[0][1]["init_from_student"] == kickstart.STUDENT
    assert calls[0][1]["optimizer"] == "normuon"
    live.mkdir()
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    s15_main.main()
    assert calls[-1][0][-1] and calls[-1][1]["init_from_student"] is None
    (live / "STOP").touch()
    with pytest.raises(SystemExit):
        s15_main.main()
    assert len(calls) == 2 and (live / "STOP").is_file()
