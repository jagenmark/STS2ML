import json

import pytest

import schema15_compute_audit as audit


def journal(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_count_only_superseded_error_tail(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    metrics = train / "metrics-10-a.jsonl"
    rows = [dict(version=v, budget_update=v+1, unique=10, fresh=7, practice=2,
                 seed_replay=1, learner_s=0.5) for v in range(10, 14)]
    journal(metrics, rows)
    end = dict(event="end", segment="a", reason="error", start_generation=10,
               end_generation=14, metrics=metrics.name)
    start = dict(event="start", start_generation=12)
    path = tmp_path / "segments.jsonl"
    journal(path, [end, start, dict(end, segment="b")])
    assert list(audit.discarded(tmp_path)) == [
        dict(segment="a", end=14, resume=12, updates=2,
             fresh=14, practice=4, seed_replay=2, learner_s=1.0)
    ]
    journal(path, [dict(end, reason="recycle"), start, end, dict(start, start_generation=14)])
    assert not list(audit.discarded(tmp_path))
    journal(path, [end, start])
    for broken in (rows[:-1], rows + rows[:1], rows[::-1], rows[:-1] + [dict(rows[-1], fresh=6)]):
        journal(metrics, broken)
        with pytest.raises(ValueError):
            list(audit.discarded(tmp_path))


def test_partial_line_is_not_a_complete_handoff(tmp_path):
    (tmp_path / "segments.jsonl").write_bytes(b'{"event":"start"}')
    with pytest.raises(ValueError, match="retry"):
        list(audit.discarded(tmp_path))


def test_pid_reuse_is_not_cpu_work(monkeypatch):
    snapshots = iter([{(1, 1): ("python", 0, 10)}, {(1, 2): ("python", 0, 1)}])
    monkeypatch.setattr(audit, "sample", lambda: next(snapshots))
    monkeypatch.setattr(audit.time, "sleep", lambda _: None)
    assert list(audit.activity())[0]["cpu_cores"] is None
