"""No live trainer, simulator or GPU."""
from types import SimpleNamespace
from unittest.mock import Mock

from schema14_residency import GIB, LearnerMaintenance, ResidentMemory, reclaim, should_trim


def test_full_idle_cadence():
    def full(age, reduced=False, ws=2 * GIB):
        return should_trim(ws, desktop=False, age=age, reduced=reduced)

    assert full(0, ws=GIB // 2) and not full(0, ws=GIB // 2 - 1)
    assert full(1) and not full(2)
    assert not full(4) and full(4, reduced=True)
    assert not full(15) and full(16)
    assert not full(16, ws=3 * GIB // 2 - 1)


def test_desktop_only_at_large_serial_handoffs():
    def desktop(age, ws):
        return should_trim(ws, desktop=True, age=age, reduced=True)

    assert desktop(0, GIB // 2) and not desktop(0, GIB // 2 - 1)
    assert not desktop(3, GIB - 1) and desktop(3, GIB)


def _memory(resident, *, success=True):
    return SimpleNamespace(usage=lambda: (resident, 4 * GIB),
                           decommit=lambda: True, trim=lambda: success)


def test_full_checks_again_without_waiting_for_a_second_grid():
    cadence = LearnerMaintenance(desktop=False)
    large = _memory(3 * GIB // 2)
    assert cadence.after_restore(0, memory=_memory(GIB // 2))["trimmed"]
    assert cadence.after_update(1, reduced=False, memory=large)["trimmed"]
    got = []
    for age in range(2, 33):
        stats = cadence.after_update(age, reduced=False, memory=large)
        if stats.get("trimmed"):
            got.append((age, stats["previous_trim_age"]))
    assert got == [(20, 1)]
    # Both v12672 and v12800 missed age 96 with 1.40–1.43 GiB.
    cadence.last_trim_age = 80
    for age in range(81, 100):
        mem = _memory(3 * GIB // 2 - 1) if age == 96 else large
        assert "trimmed" not in cadence.after_update(age, reduced=False, memory=mem)
    assert cadence.after_update(100, reduced=False, memory=large)["trimmed"]
    assert cadence.last_trim_age == 100
    assert "trimmed" not in cadence.after_update(112, reduced=False, memory=large)
    assert cadence.after_update(116, reduced=False, memory=large)["trimmed"]


def test_reduced_windows_keep_their_grid_and_reset_full_spacing():
    cadence = LearnerMaintenance(desktop=False)
    large = _memory(2 * GIB)
    ages = []
    for age in range(1, 45):
        reduced = 2 <= age <= 12 or 29 <= age <= 32
        info = cadence.after_update(age, reduced=reduced, memory=large)
        assert ("previous_trim_age" in info) == (not reduced)
        if info.get("trimmed"):
            ages.append(age)
    assert ages == [1, 4, 8, 12, 28, 32]
    assert cadence.after_update(48, reduced=False, memory=large)["previous_trim_age"] == 32
    # A serial desktop handoff still has no minimum spacing.
    desk = LearnerMaintenance(desktop=True)
    for age in range(1, 9):
        info = desk.after_update(age, reduced=bool(age % 2), memory=_memory(GIB))
        assert info["trimmed"] and "previous_trim_age" not in info


def test_failed_skip_and_segment_reload_use_actual_trim_age():
    cadence = LearnerMaintenance(desktop=False)
    assert not cadence.after_update(16, reduced=False, memory=_memory(2 * GIB, success=False))["trimmed"]
    assert cadence.last_trim_age == 0
    assert cadence.after_update(20, reduced=False, memory=_memory(2 * GIB))["trimmed"]
    unavailable = SimpleNamespace(usage=Mock(side_effect=OSError("unavailable")))
    assert "error" in cadence.after_update(36, reduced=False, memory=unavailable)
    assert "trimmed" not in cadence.after_restore(64, memory=_memory(GIB // 2 - 1))
    assert cadence.last_trim_age == 20
    info = cadence.after_restore(128, memory=_memory(GIB // 2))
    assert info["age"] == 0 and info["trimmed"]
    assert cadence.last_trim_age == 128
    assert "trimmed" not in cadence.after_update(132, reduced=False, memory=_memory(2 * GIB))
    assert cadence.after_update(144, reduced=False, memory=_memory(2 * GIB))["trimmed"]
    assert LearnerMaintenance(desktop=False).last_trim_age == 0


def test_report_separates_residency_and_commit():
    mem = SimpleNamespace(usage=Mock(side_effect=[(2 * GIB, 3 * GIB), (2 * GIB, 3 * GIB - 4096),
                                                (GIB, 3 * GIB - 4096)]),
                          decommit=Mock(return_value=True), trim=Mock(return_value=True))
    stats = reclaim(desktop=False, age=16, memory=mem)
    mem.decommit.assert_called_once_with()
    mem.trim.assert_called_once_with()
    assert stats["resident_before"] - stats["resident_after"] == GIB
    assert stats["private_before"] - stats["private_after"] == 4096
    assert stats["private_after_heap"] == stats["private_after"]
    assert stats["seconds"] >= 0


def test_unavailable_or_small_working_set_skips_maintenance():
    mem = SimpleNamespace(usage=Mock(side_effect=[(100, 150), OSError("unavailable")]),
                          trim=Mock(), decommit=Mock())
    stats = reclaim(desktop=True, age=10, memory=mem)
    assert stats["resident_before"] == 100 and "trimmed" not in stats
    assert reclaim(desktop=True, age=11, memory=mem)["error"] == "OSError"
    mem.decommit.assert_not_called()
    mem.trim.assert_not_called()


def test_unsuccessful_trim_cannot_report_reclaimed_bytes():
    mem = SimpleNamespace(usage=Mock(return_value=(2 * GIB, 3 * GIB)),
                          diagnostics=lambda: {"page_faults": 910},
                          decommit=Mock(return_value=False), trim=Mock(return_value=False))
    stats = reclaim(desktop=True, age=0, memory=mem)
    assert stats["age"] == 0 and stats["page_faults"] == 910
    assert not stats["heap_optimized"] and not stats["trimmed"]
    assert stats["resident_after"] == stats["resident_before"] == 2 * GIB
    assert stats["private_after"] == stats["private_before"] == 3 * GIB


def test_diagnostics_never_walk_the_heap_or_refresh_the_sample():
    import struct
    memory = ResidentMemory.__new__(ResidentMemory)
    memory.counters = struct.pack("<II", 96, 12345) + bytes(88)
    # No Windows API handle is available here, even on a Windows test host.
    assert memory.diagnostics() == dict(page_faults=12345)


def test_windows_self_counters_without_trimming():
    import os
    import ctypes
    import pytest
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        pytest.skip("Windows x64 only")
    memory = ResidentMemory()
    resident, private = memory.usage()
    assert min(resident, private) > 0
    assert memory.diagnostics()["page_faults"] > 0
