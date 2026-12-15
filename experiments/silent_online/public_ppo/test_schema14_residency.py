"""No live trainer, simulator or GPU."""
from types import SimpleNamespace
from unittest.mock import Mock

from schema14_residency import GIB, ResidentMemory, reclaim, should_trim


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
