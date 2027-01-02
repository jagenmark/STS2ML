"""Exercise the independent monitor without sending real alerts."""

import json
from unittest.mock import Mock

import pytest

from scripts import s16_watchdog as watchdog


@pytest.mark.parametrize("phase,limit", [("update", 240), ("evaluation", 600)])
def test_fresh_heartbeat_without_progress_retries_delivery(tmp_path, monkeypatch, phase, limit):
    clock = Mock()
    clock.time.return_value = 0
    clock.sleep.side_effect = lambda seconds: setattr(clock.time, "return_value", clock.time() + seconds)
    monkeypatch.setattr(watchdog, "time", clock)
    monkeypatch.setattr(watchdog, "diagnose", lambda *a, **kw: ("ok", "fresh"))
    monkeypatch.setattr(watchdog, "read_json", lambda path: {
        "at": clock.time(), "phase": phase, "progress": {"version": 42}, "evaluation": {"panel": 1}
    })
    wake = Mock(side_effect=[OSError("offline"), (False, "busy"), (True, "Queued.")])
    monkeypatch.setattr(watchdog, "send_wake", wake)
    assert watchdog.watch(tmp_path, wake_thread="test") == 1
    assert clock.time() == limit + 120
    assert wake.call_count == 3
    assert json.loads((tmp_path / "watchdog_health.json").read_text())["wake_ok"]


def test_stop_exits_silently(tmp_path, monkeypatch):
    (tmp_path / "STOP").touch()
    wake = Mock()
    monkeypatch.setattr(watchdog, "send_wake", wake)
    assert watchdog.watch(tmp_path, wake_thread="test") == 0
    wake.assert_not_called()
