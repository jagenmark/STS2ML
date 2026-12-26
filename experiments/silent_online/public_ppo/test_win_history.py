"""History uses ordered receipts from logs, while standalone reports accept any order."""

import pytest

import win_trend as trend


def metrics(start, stop):
    return [dict(version=v, unique=98304, reward=.12, gradient_norm_max=1.5,
                 learning_rate=.001, gamma=1., optimizer_steps=4) for v in range(start, stop)]


def game(v, win=False, capped=False):
    return dict(version=v, win=win, act=3, a1=True, a2=True, act_floor=16, floors=[0, 0, 16],
                floor=49, steps=3000 if capped else 900, act1_name="Docks", seed=f"game_{v}",
                status="step_limit" if capped else "terminal")


def history(monkeypatch, start, stop, episodes):
    rows = metrics(start, stop)
    monkeypatch.setattr(trend, "logs", lambda *_: (rows, episodes, {}))
    return trend.audit(None, start, stop, widths=())["history"]


@pytest.mark.parametrize("length", [127, 128, 255, 256, 257, 21504 + 37])
def test_complete_windows_anchored_at_exclusive_stop(monkeypatch, length):
    start = 17111
    stop = start + length
    first = start + length % 128
    episodes = [game(start)] if first > start else []
    expected = []
    for i, v in enumerate(range(first, stop, 128)):
        episodes.extend([game(v, win=True), game(v, capped=True), game(v + 127, win=bool(i % 2))])
        expected.append([v, 3, 3, 3, 3, 3, 1 + i % 2, 1])
    episodes.extend([game(stop), game(stop, win=True)])
    assert history(monkeypatch, start, stop, episodes) == expected


@pytest.mark.parametrize("versions", [[], [128, 256], [0, 256], [0, 128]])
def test_missing_window_still_fails(monkeypatch, versions):
    with pytest.raises(ValueError, match="Empty stage denominator or no terminals"):
        history(monkeypatch, 0, 384, [game(v) for v in versions])


def test_segment_rejects_unsorted_receipts(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_bytes(b'{"version":128}\n{"version":127}\n')
    with pytest.raises(ValueError, match="Unordered receipts"):
        trend.segment(path, 0, 256)


def test_milestone_validation_at_boundary(monkeypatch):
    bad = dict(game(128), a1=False)
    with pytest.raises(ValueError, match="Unordered milestones for game_128"):
        history(monkeypatch, 0, 256, [game(127), game(128), bad])


def test_standalone_reports_accept_unsorted_episodes():
    rows = metrics(10, 14)
    games = [game(13), game(10, win=True), game(14), game(12), game(11)]
    cells, report = trend.window(rows[:2], games)
    assert cells[:, -1].tolist() == [1, 0]
    comparison = trend.compare(rows, games, 2, (1,), 10, 123)
    assert comparison["previous"] == report
    assert comparison["recent"]["counts"] == [2, 2, 2, 2, 2, 0]
    assert comparison["delta"] == -.5
