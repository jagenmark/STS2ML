import ctypes
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.schema14_memory import GpuMemory, Windows, _control_bytes, _owner, _processes, totals


class TestMemory(unittest.TestCase):
    def test_replaceable_controls_are_not_reopened_while_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "watch-state.json"
            replacement = path.with_suffix(".tmp")
            published = {}
            with self.assertRaises(FileNotFoundError):
                _control_bytes(path, published)
            path.write_bytes(b"old")
            self.assertEqual(_control_bytes(path, published), b"old")
            with patch.object(Path, "read_bytes", side_effect=AssertionError):
                self.assertEqual(_control_bytes(path, published), b"old")
            replacement.write_bytes(b"new")
            os.utime(replacement, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))
            replacement.replace(path)
            self.assertEqual(_control_bytes(path, published), b"new")
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                _control_bytes(path, published)

    @patch("scripts.schema14_memory.time.sleep")
    def test_control_retry_only_for_transient_permission_errors(self, delay):
        path = Mock()
        read = path.read_bytes
        published = {}
        read.side_effect = [PermissionError(), b"current"]
        self.assertEqual(_control_bytes(path, published), b"current")
        delay.assert_called_once_with(.01)
        path.stat.return_value.st_ino = 57
        read.reset_mock()
        read.side_effect = PermissionError()
        with self.assertRaises(PermissionError):
            _control_bytes(path, published)
        self.assertEqual(read.call_count, 4)
        read.reset_mock()
        read.side_effect = OSError("read failure")
        with self.assertRaisesRegex(OSError, "read failure"):
            _control_bytes(path)
        self.assertEqual(read.call_count, 1)

    def test_unidentified_file_and_pid_use_fresh_reads(self):
        path = Mock()
        path.stat.return_value.st_ino = 0
        path.read_bytes.side_effect = [b"a", b"b", b"41", b"42"]
        published = {}
        self.assertEqual(_control_bytes(path, published), b"a")
        self.assertEqual(_control_bytes(path, published), b"b")
        self.assertEqual(_control_bytes(path), b"41")
        self.assertEqual(_control_bytes(path), b"42")
        self.assertEqual(path.stat.call_count, 2)

    def test_device_samples_filter_pid_prefix_and_status_before_persistence(self):
        memory = GpuMemory.__new__(GpuMemory)
        memory.buffer = ctypes.create_string_buffer(1024)
        rows = (GpuMemory.Item * 5)(
            ("pid_23_luid_d", 0, 100), ("pid_23_luid_i", 1, 200),
            ("pid_234_luid_d", 0, 900), ("pid_23_luid_x", 2, 300),
            ("pid_23_luid_z", 0, -5))

        class FakePdh:
            @staticmethod
            def PdhGetFormattedCounterArrayW(handle, fmt, length, count, buffer):
                ctypes.memmove(buffer, rows, ctypes.sizeof(rows))
                ctypes.cast(count, ctypes.POINTER(ctypes.c_uint32))[0] = len(rows)
                return 0

        memory.api = FakePdh()
        self.assertEqual(memory._values(None, "pid_23_"), {"luid_d": 100, "luid_i": 200})
        self.assertEqual(memory.sample(0), {})

    def test_device_counters_match_all_three_columns_on_the_same_adapter(self):
        adapter = [{"a": 90, "b": 70, "c": 2}, {"b": 9, "a": 8, "c": 3},
                   {"c": 5, "a": 101, "b": 81}]
        process = [{"b": 40, "a": 55}, {"a": 2, "b": 6}, {"b": 47, "a": 58}]
        pair = GpuMemory.pair(adapter, process)
        self.assertEqual(pair["a"], {"adapter": [90, 8, 101], "learner": [55, 2, 58]})
        self.assertEqual(pair["b"], {"adapter": [70, 9, 81], "learner": [40, 6, 47]})
        self.assertNotIn("c", pair)
        del process[1]["a"]
        self.assertEqual(GpuMemory.pair(adapter, process), {"b": pair["b"]})
        self.assertEqual(GpuMemory.pair(adapter, [{}, {}, {}]), {})

    def test_retiring_owner_requires_matching_creation_time_and_prior_lock(self):
        table = {12208: ("python.exe", 1, 200, 300)}
        times = {12208: 42}
        prior = _owner("old", 12208, True, table, times, None)
        self.assertEqual(prior, ("old", 12208, 42))
        self.assertEqual(_owner("old", 12208, False, table, times, prior), prior)
        self.assertIsNone(_owner("old", 12208, False, table, times, None))
        self.assertIsNone(_owner("new", 12208, False, table, times, prior))
        self.assertIsNone(_owner("old", 12208, False, table, {12208: 43}, prior))
        self.assertIsNone(_owner("old", 12208, False, {}, {}, prior))
        self.assertIsNone(_owner("old", 12208, True, {}, {}, prior))
        self.assertIsNone(_owner("old", 12208, True, table, {}, prior))
        self.assertIsNone(_owner("old", 12208, False, {12208: ("other.exe",)}, times, prior))

    def test_only_owned_processes_count(self):
        table = {
            1: ("python.exe", 0, 100, 120), 2: ("python.exe", 1, 200, 300),
            3: ("dotnet.exe", 2, 300, 410), 4: ("dotnet.exe", 9, 500, 700),
            5: ("firefox.exe", 7, 80, 90), 6: ("league of legends.exe", 7, 300, 400),
        }
        row = totals(table, 1)
        self.assertEqual(row["train"], [3, 600, 830])
        self.assertEqual(row["apps"], [2, 380, 490])
        self.assertTrue(row["game"])
        self.assertEqual(row["apps_present"], ["firefox", "game"])
        self.assertEqual(row["all_private"], [6, 1480, 2020])
        for stale in (0, 4, 17):
            self.assertEqual(totals(table, stale)["train"], [0, 0, 0])

    def test_game_presence_needs_an_actual_game_process(self):
        names = ["firefox", "firefox", "discord", "spotify", "leagueclient", "leagueclientux"]
        table = {i: (name + ".exe", 0, 5, 6) for i, name in enumerate(names, 1)}
        row = totals(table, 0)
        self.assertFalse(row["game"])
        self.assertEqual(row["apps_present"], ["client", "discord", "firefox", "spotify"])
        self.assertEqual(row["apps"], [6, 30, 36])

    def test_bounded_snapshot(self):
        buf = ctypes.create_string_buffer(512)
        name = "Python.exe".encode("utf-16-le")
        buf[472:472+len(name)] = name
        struct.pack_into("<I", buf, 0, 224)
        struct.pack_into("<Q", buf, 224 + 8, 503)
        struct.pack_into("<Q", buf, 224 + 32, 132456789000000000)
        struct.pack_into("<HH4xQ", buf, 224 + 56, len(name), len(name), ctypes.addressof(buf) + 472)
        struct.pack_into("<QQ", buf, 224 + 80, 121, 51)
        struct.pack_into("<Q", buf, 224 + 200, 1111)
        starts = {}
        self.assertEqual(_processes(buf, 512, created=starts)[121], ("python.exe", 51, 503, 1111))
        self.assertEqual(starts[121], 132456789000000000)
        for short in (200, 420, 491):
            with self.assertRaises(ValueError):
                _processes(buf, short)

    @unittest.skipUnless(os.name == "nt" and ctypes.sizeof(ctypes.c_void_p) == 8, "x64 Windows")
    def test_live_counter_cross_check(self):
        row = Windows().processes()[os.getpid()]
        self.assertTrue(row[2] > 0 and row[3] > 0)
