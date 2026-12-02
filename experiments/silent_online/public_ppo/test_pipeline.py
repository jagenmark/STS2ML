"""Regression tests for training bookkeeping and supervised checkpoint boundaries."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pipeline_state import EpisodeSteps, GenerationFaults, LANES
from ppo_long import boundary_files, copy_boundary, latest_boundary, process_job, stop_reason


class BookkeepingTests(unittest.TestCase):
    def test_fault_limit_is_shared_by_lanes_and_starts_fresh_each_generation(self):
        with ThreadPoolExecutor(2) as pool:
            for _ in range(3):
                generation = GenerationFaults()
                exceeded = list(pool.map(lambda _: generation.exceeded(), range(16)))
                self.assertEqual(exceeded.count(False), 12)
                self.assertEqual(exceeded.count(True), 4)

    def test_old_actor_checkpoint_does_not_restore_lifetime_faults(self):
        from ppo_timed import TimedActor

        actor = TimedActor.__new__(TimedActor)
        actor.episodes = [None, None]
        actor.recover({"ordinal": [11, 12], "lanes": [None, None], "faults": 46})
        self.assertEqual(actor.snapshot(), {"ordinal": [11, 12], "lanes": [None, None]})
        self.assertFalse(GenerationFaults().exceeded())

    def test_legacy_and_current_learner_checkpoints_reject_stale_decisions(self):
        old_history = {f"PPO10_31129_TRAIN_{i:07d}": 18 for i in range(2400)}
        steps = EpisodeSteps.restore({"seen": old_history})
        self.assertEqual(len(steps.last), LANES)
        steps.record(7, "PPO10_31129_TRAIN_0002383", 19)
        with self.assertRaisesRegex(ValueError, "Replayed"):
            steps.record(7, "PPO10_31129_TRAIN_0002359", 20)
        saved = json.loads(json.dumps({"episode_steps": steps.last}))
        resumed = EpisodeSteps.restore(saved)
        with self.assertRaisesRegex(ValueError, "Replayed"):
            resumed.record(7, "PPO10_31129_TRAIN_0002383", 19)
        resumed.record(7, "PPO10_31129_TRAIN_0002407", 1)
        with self.assertRaisesRegex(ValueError, "Invalid training decision"):
            resumed.record(6, "PPO10_31129_TRAIN_0002407", 2)


class SupervisorTests(unittest.TestCase):
    def test_control_priority(self):
        self.assertEqual(stop_reason(True, 12, 12, 8, 8, True), "user")
        self.assertEqual(stop_reason(False, 12, 12, 8, 8, True), "duration")
        self.assertEqual(stop_reason(False, 7, 12, 8, 8, True), "memory")
        self.assertEqual(stop_reason(False, 7, 12, 8, 8, False), "scheduled")
        self.assertIsNone(stop_reason(False, 7, 12, 8, 0, False))

    def test_copy_and_resume_from_published_boundary(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "archive"
            source.mkdir()
            marker, weights, optimizer = boundary_files(source, 1755)
            marker.write_text(json.dumps(dict(version=1755, marks=[1755], actors=[None] * 12)))
            weights.write_bytes(b"weights")
            optimizer.write_bytes(b"optimizer")
            (source / "protocol.json").write_text("{}")
            boundary_files(source, 1756)[1].write_bytes(b"unpublished weights")
            destination = Path(work) / "train"
            copy_boundary(source, destination, 1755)
            self.assertEqual(latest_boundary(source), 1755)
            self.assertEqual(latest_boundary(destination), 1755)
            boundary_files(destination, 1755)[2].unlink()
            with self.assertRaisesRegex(ValueError, "Incomplete checkpoint"):
                latest_boundary(destination)
            self.assertEqual(optimizer.read_bytes(), b"optimizer")

    @unittest.skipUnless(sys.platform == "win32", "Windows Job Objects")
    def test_job_cleanup_terminates_descendants(self):
        import psutil

        child_code = (
            "import subprocess, sys; sys.stdin.readline(); "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)']); "
            "print(p.pid, flush=True); sys.stdin.readline()"
        )
        with subprocess.Popen([sys.executable, "-c", child_code], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as child:
            with process_job(child.pid):
                child.stdin.write("start\n")
                child.stdin.flush()
                descendant = psutil.Process(int(child.stdout.readline()))
            child.wait(timeout=10)
            descendant.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
