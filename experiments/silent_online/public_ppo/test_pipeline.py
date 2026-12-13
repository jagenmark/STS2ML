"""Regression tests for training bookkeeping and supervised checkpoint boundaries."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from pipeline_state import EpisodeSteps, GenerationFaults, LANES
from ppo_long import boundary_files, copy_boundary, latest_boundary, process_job, stop_reason


class RestartTests(unittest.TestCase):
    def test_paced_target_is_opt_in_and_bounded(self):
        from pipeline_state import paced_target, pacing_delay

        with patch.dict(os.environ):
            os.environ.pop("PUBLIC_PACED_DPS", None)
            self.assertEqual(paced_target(True), 675)
            for value in (675, 1800, 2500):
                os.environ["PUBLIC_PACED_DPS"] = str(value)
                self.assertEqual(paced_target(True), value)
                self.assertIsNone(paced_target(False))
            for value in ("", "0", "674", "2501", "nan", "1.5", "-1"):
                os.environ["PUBLIC_PACED_DPS"] = value
                with self.assertRaisesRegex(ValueError, "PUBLIC_PACED_DPS"):
                    paced_target(True)
                self.assertIsNone(paced_target(False))
        self.assertAlmostEqual(pacing_delay(10, 17, 24576, 2500), 2.8304)
        self.assertEqual(pacing_delay(10, 21, 24576, 2500), 0)
        self.assertAlmostEqual(pacing_delay(21, 22, 24576, 2500), 8.8304)

    def test_device_cache_release_is_paced_or_pressure_only(self):
        from ppo_timed import release_training_cache

        free = dict(available=8 * 2**30, commit_free=9 * 2**30)
        self.assertFalse(release_training_cache(False, free))
        self.assertTrue(release_training_cache(True, free))
        self.assertTrue(release_training_cache(False, dict(free, available=4 * 2**30)))
        self.assertTrue(release_training_cache(False, dict(free, commit_free=7 * 2**30)))

    def test_cache_release_counts_only_returned_storage(self):
        from unittest.mock import Mock
        from ppo_timed import release_idle_cache

        device = SimpleNamespace(memory_reserved=Mock(side_effect=[50, 20]), empty_cache=Mock())
        host = SimpleNamespace(empty_host_cache=Mock())
        device.memory = SimpleNamespace(host_memory_stats=Mock(side_effect=[
            {"allocated_bytes.current": 30}, {"allocated_bytes.current": 5}]))
        metrics = release_idle_cache(SimpleNamespace(cuda=device, accelerator=host))
        self.assertEqual(metrics["released_device_cache_bytes"], 30)
        self.assertEqual(metrics["released_host_cache_bytes"], 25)
        device.empty_cache.assert_called_once()
        host.empty_host_cache.assert_called_once()

    def test_pacing_considers_both_commit_and_physical_limits(self):
        from ppo_timed import defer_rollout

        gib = 2**30
        for available, commit, delay in ((8, 8, False), (6, 8, True), (8, 6, True)):
            self.assertEqual(defer_rollout(available * gib, 2 * gib, commit_free=commit * gib), delay)

    def test_trim_requires_an_explicit_host_acknowledgement(self):
        from unittest.mock import Mock
        from ppo_timed import TimedActor

        games = [Mock() for _ in range(3)]
        actor = SimpleNamespace(games=games, save_replay_host=None)
        self.assertEqual(TimedActor.trim_idle_hosts(actor), 0)
        actor.save_replay_host = "clone"
        for game in games:
            game._game._request.return_value = {"type": "trim_result", "success": True}
        self.assertEqual(TimedActor.trim_idle_hosts(actor), 3)
        for game in games:
            game._game._request.assert_called_once_with({"cmd": "training_trim"})
        games[1]._game._request.return_value = {"type": "decision"}
        with self.assertRaisesRegex(RuntimeError, "memory trim"):
            TimedActor.trim_idle_hosts(actor)

    def test_wait_for_stable_headroom_and_back_off_when_stalled(self):
        import io
        import ppo_long as supervisor

        free = dict(available=5 * supervisor.GIB, commit_free=7 * supervisor.GIB)
        low = dict(free, available=3 * supervisor.GIB)
        for stalls, elapsed in ((0, 8), (1, 30), (2, 60)):
            clock = [0]
            with patch.object(supervisor, "system_memory", side_effect=[free, low] + [free] * 40), \
                    patch.object(supervisor.time, "monotonic", lambda: clock[0]), \
                    patch.object(supervisor.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt)):
                self.assertTrue(supervisor.wait_for_restart(3, stalls, 70, lambda: False, io.StringIO()))
                self.assertEqual(clock[0], elapsed)
                self.assertFalse(supervisor.wait_for_restart(3, stalls, 70, lambda: True, io.StringIO()))
                self.assertFalse(supervisor.wait_for_restart(3, stalls, elapsed, lambda: False, io.StringIO()))


class BehaviorViewTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows volume serial formats")
    def test_windows_learner_and_actor_compare_the_same_volume_serial(self):
        from behavior_weights import file_identity

        common = dict(st_ino=343, st_size=128, st_mtime_ns=100)
        learner = SimpleNamespace(st_dev=123, **common)
        actor = SimpleNamespace(st_dev=(54 << 32) + 123, **common)
        self.assertEqual(file_identity(learner), file_identity(actor))

    def test_published_archive_and_read_only_view(self):
        import numpy as np
        from behavior_weights import publish, read_view
        from pipeline_state import sha

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "v007.npz"
            raw = dict(schema=np.array(11), fields=np.arange(12, dtype=np.float32).reshape(4, 3))
            ema = dict(ema__fields=-raw["fields"], ema_steps=np.array(168))
            view = publish(path, raw, ema)
            self.assertEqual(view["sha"], sha(path))
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(set(archive.files), set(raw) | set(ema))
                for name, value in (raw | ema).items():
                    np.testing.assert_array_equal(archive[name], value)

            mapped = read_view(path, view["sha"], view)
            self.assertEqual(set(mapped), set(raw))
            for name, value in raw.items():
                np.testing.assert_array_equal(mapped[name], value)
                self.assertTrue(mapped[name].flags.aligned)
                self.assertFalse(mapped[name].flags.writeable)
            with self.assertRaisesRegex(ValueError, "view SHA"):
                read_view(path, "wrong", view)
            path.unlink()
            publish(path, dict(raw, fields=raw["fields"] + 2), ema)
            with self.assertRaisesRegex(ValueError, "changed after publication"):
                read_view(path, view["sha"], view)
            np.testing.assert_array_equal(mapped["fields"], raw["fields"])


class BookkeepingTests(unittest.TestCase):
    def test_fault_limit_is_shared_by_lanes_and_starts_fresh_each_generation(self):
        with ThreadPoolExecutor(2) as pool:
            for _ in range(3):
                generation = GenerationFaults()
                exceeded = list(pool.map(lambda _: generation.exceeded(), range(16)))
                self.assertEqual(exceeded.count(False), 12)
                self.assertEqual(exceeded.count(True), 4)

    def test_collection_recovers_from_one_reset_timeout(self):
        self.check_reset_faults(reset_failures=1, step_failures=0)

    def test_collection_stops_on_thirteenth_fault_across_reset_and_step(self):
        self.check_reset_faults(reset_failures=7, step_failures=6)

    def check_reset_faults(self, *, reset_failures, step_failures):
        import ppo_actor
        import numpy as np
        from ppo_timed import TimedActor

        class FakeRollout:
            phase = "event_choice"

            def __init__(self, path):
                self._game = self
                self._state = {}
                self.faulty_lane = path.name.startswith("game-0-")

            def reset(self, seed):
                nonlocal reset_failures
                if self.faulty_lane and reset_failures:
                    reset_failures -= 1
                    raise TimeoutError("reset timed out")

            def _observation_digest(self):
                return "reset digest"

            def progress(self):
                return 1, 1, "Event", False, False

            def features(self, **kwargs):
                doc = np.zeros(1, dtype=np.int16)
                return None, (doc, [doc], np.zeros(1))

            def step(self, ticket, action):
                nonlocal step_failures
                if self.faulty_lane and step_failures:
                    step_failures -= 1
                    raise ppo_actor.native.NativeError("step RPC failed")
                self.phase = "game_over"
                return b"action", "digest"

            def close(self):
                pass

        with (
            tempfile.TemporaryDirectory() as work,
            # This fake is a two-lane Schema 10 actor. Keep the fixture independent
            # of the active Schema 13 lane count and save-backed pre-fight labels.
            patch.object(TimedActor, "lanes", 2),
            patch("online_prefight.ENABLED", False),
            patch.multiple(ppo_actor, Rollout=FakeRollout, SCHEMA=10, HORIZON=1,
                           infer_np=lambda w, rows, **kw: (np.zeros((len(rows), 1)),
                                                           np.zeros(len(rows)), np.zeros(len(rows)))),
        ):
            actor = TimedActor(0, work, Path(work))
            self.addCleanup(actor.close)
            actor.panel = []
            if step_failures:
                with self.assertRaisesRegex(ppo_actor.native.NativeError, "step RPC failed"):
                    actor.collect(1, {})
                errors = [r for r in actor.receipts if r["status"] == "host_error"]
                self.assertEqual(len(errors), 13)
                self.assertEqual(sum(r.get("phase") == "reset" for r in errors), 7)
                self.assertEqual(actor.generations, [13, 1])
                self.assertFalse((Path(work) / "g001-actor00.npz").exists())
            else:
                receipts = actor.collect(1, {})
                errors = [r for r in receipts if r["status"] == "host_error"]
                self.assertEqual([(r["phase"], r["seed_index"]) for r in errors], [("reset", 0)])
                self.assertEqual(sum(r["status"] == "terminal" for r in receipts), 2)
                self.assertEqual(actor.generations, [2, 1])
                with np.load(Path(work) / "g001-actor00.npz") as shard:
                    self.assertEqual(shard["lane"].tolist(), [0, 1])

    def test_old_actor_checkpoint_does_not_restore_lifetime_faults(self):
        from ppo_timed import TimedActor

        actor = TimedActor.__new__(TimedActor)
        actor.episodes = [None, None]
        actor.recover({"ordinal": [11, 12], "lanes": [None, None], "faults": 46})
        self.assertEqual(actor.snapshot(), {"ordinal": [11, 12], "lanes": [None, None]})
        self.assertFalse(GenerationFaults().exceeded())

    def test_actor_layout_changes_keep_saved_games_and_ordinals(self):
        from ppo_timed import regroup_actors

        saved = [
            {"lanes": [lane, lane + 1], "ordinal": [lane + 7, lane + 8]}
            for lane in range(0, LANES, 2)
        ]
        for lanes in (3, 4):
            wider = regroup_actors(saved, lanes)
            self.assertEqual(len(wider), LANES // lanes)
            self.assertEqual(wider[0], {"lanes": list(range(lanes)), "ordinal": list(range(7, 7 + lanes))})
            self.assertEqual(regroup_actors(wider, 2), saved)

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
        for half_speed in (False, True):
            with self.subTest(half_speed=half_speed), subprocess.Popen(
                [sys.executable, "-c", child_code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, creationflags=subprocess.NORMAL_PRIORITY_CLASS,
            ) as child:
                with process_job(child.pid, half_speed=half_speed):
                    child.stdin.write("start\n")
                    child.stdin.flush()
                    descendant = psutil.Process(int(child.stdout.readline()))
                    expected = psutil.BELOW_NORMAL_PRIORITY_CLASS if half_speed else psutil.NORMAL_PRIORITY_CLASS
                    self.assertEqual(psutil.Process(child.pid).nice(), expected)
                    self.assertEqual(descendant.nice(), expected)
                child.wait(timeout=10)
                descendant.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
