"""Standalone CPU fixture checks. No simulator, GPU or training artifacts."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts import perf08_packer as packer


class TestPacker(unittest.TestCase):
    def test_only_healthy_full_without_a_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            main = Path(tmp)/"run"
            paired = main/"paired-evals"
            paired.mkdir(parents=True)
            lock = main.parent/"s14-cpu.lock"
            lock.touch()
            healthy = dict(mode="full", actor_backend="native", tag="launch", status="healthy")
            state = main/"watch-state.json"
            for change in (dict(mode="desktop"), dict(actor_backend="gpu"), dict(tag="different"),
                           dict(status="starting"), dict(status="memory-wait")):
                state.write_text(json.dumps(dict(healthy, **change)))
                with self.assertRaises(RuntimeError):
                    packer.check_window(main, "launch")
            state.write_text(json.dumps(healthy))
            packer.check_window(main, "launch")
            for conflict in (main/"STOP", paired/"cpu.lock", paired/"eval-00.request"):
                conflict.touch()
                with self.assertRaises(RuntimeError):
                    packer.check_window(main, "launch")
                conflict.unlink()
            lock.unlink()
            with self.assertRaises(RuntimeError):
                packer.check_window(main, "launch")

    def test_wire_and_all_2048_public_modes_per_lane_are_required(self):
        stream = dict(lane=2, last_version=7, manifest="frozen")

        class Lane:
            mode = [1] * 2048

            def __len__(self):
                return len(self.mode)

        lane = Lane()

        def decode(data, index, version, manifest):
            self.assertEqual((index, version, manifest), (2, 7, "frozen"))
            return lane, dict(stream)

        frame = b"S14Dpayload"
        packer.verify_frame(frame, stream, decode)
        with self.assertRaisesRegex(ValueError, "wire"):
            packer.verify_frame(b"S14Cpayload", stream, decode)
        for modes in ([1] * 2047, [1] * 2047 + [0], [1] * 2047 + [2]):
            lane.mode = modes
            with self.assertRaisesRegex(ValueError, "mode"):
                packer.verify_frame(frame, stream, decode)
        lane.mode = [1] * 2048
        with self.assertRaisesRegex(ValueError, "lane"):
            packer.verify_frame(frame, stream, lambda *args: (lane, dict(stream, lane=0)))


if __name__ == "__main__":
    unittest.main()
