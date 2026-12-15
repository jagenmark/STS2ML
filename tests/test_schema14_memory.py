import ctypes
import os
import struct
import unittest

from scripts.schema14_memory import Windows, _processes, totals


class TestMemory(unittest.TestCase):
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
        struct.pack_into("<HH4xQ", buf, 224 + 56, len(name), len(name), ctypes.addressof(buf) + 472)
        struct.pack_into("<QQ", buf, 224 + 80, 121, 51)
        struct.pack_into("<Q", buf, 224 + 200, 1111)
        self.assertEqual(_processes(buf, 512)[121], ("python.exe", 51, 503, 1111))
        for short in (200, 420, 491):
            with self.assertRaises(ValueError):
                _processes(buf, short)

    @unittest.skipUnless(os.name == "nt" and ctypes.sizeof(ctypes.c_void_p) == 8, "x64 Windows")
    def test_live_counter_cross_check(self):
        row = Windows().processes()[os.getpid()]
        self.assertTrue(row[2] > 0 and row[3] > 0)
