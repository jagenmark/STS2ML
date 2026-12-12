"""Receipt integrity when loading the next batch before publication."""

from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pipeline_state import Rollout
from ppo_overlap import Incoming, headroom


class IncomingTests(unittest.TestCase):
    def setUp(self):
        self.target = Rollout(6, 5, "previous")
        self.pool = self.enterContext(ThreadPoolExecutor(4))

    def message(self, actor, **fields):
        header = dict(mode="overlap_prefetch", shared=f"data{actor}", **self.target.header(actor))
        header.update(fields)
        return json.dumps(header) + "\n"

    def incoming(self, memory=(True, True)):
        def load(path, compact, shared):
            return path.name, compact, shared

        return Incoming(self.target, 2, Path("rollouts"), load, self.pool, iter(memory).__next__)

    def test_require_physical_and_commit_headroom_for_every_read(self):
        memory = dict(available=5 << 30, commit_free=25 << 28)
        supervisor = SimpleNamespace(system_memory=lambda: memory)
        with patch("ppo_overlap.os", SimpleNamespace(name="nt")), patch.dict("sys.modules", ppo_long=supervisor):
            self.assertTrue(headroom())
            for key in ("available", "commit_free"):
                memory[key] -= 1
                self.assertFalse(headroom())
                memory[key] += 1
        with patch("ppo_overlap.os", SimpleNamespace(name="posix")):
            self.assertFalse(headroom())

    def test_loader_error_remains_visible_after_publication(self):
        def broken(path, compact, shared):
            raise ValueError("CRC mismatch")

        incoming = Incoming(self.target, 2, Path("rollouts"), broken, self.pool, iter([True, False]).__next__)
        incoming.receive(StringIO(self.message(0) + self.message(1)))
        for future in incoming.finish(self.target).values():
            with self.assertRaisesRegex(ValueError, "CRC mismatch"):
                future.result(timeout=5)

    def test_bad_receipts_cannot_prime_the_next_update(self):
        for fields in (
            dict(actor_id=-1), dict(actor_id=2), dict(actor_id=True), dict(mode="save"),
            dict(mode="overlap_failure"), dict(compact=True), dict(rollout_id=8), dict(rollout_id=6.0),
            dict(behavior_version=5.0), dict(behavior_version=6), dict(behavior_sha="other"),
        ):
            with self.subTest(fields=fields):
                incoming = self.incoming()
                with self.assertRaises(ValueError):
                    incoming.receive(StringIO(self.message(0, **fields)))
                self.assertEqual(incoming.submitted, {})
        with self.assertRaises(ValueError):
            self.incoming().receive(StringIO("null\n"))
        for room in (True, False):
            with self.assertRaises(ValueError):
                self.incoming((room, room)).receive(StringIO(self.message(0) * 2))
        with self.assertRaises(EOFError):
            self.incoming().receive(StringIO(self.message(0)))
        with self.assertRaises(ValueError):
            self.incoming().finish(self.target)

    def test_deferred_reads_preserve_actor_order_and_next_command(self):
        for room in ((True, True), (True, False), (False, False)):
            with self.subTest(room=room):
                incoming = self.incoming(room)
                stream = StringIO(self.message(1) + self.message(0) + '{"mode":"save"}\n')
                self.pool.submit(incoming.receive, stream).result(timeout=5)
                progress = incoming.progress()
                self.assertEqual(progress["next_prefetch_submitted"], sum(room))
                self.assertEqual(progress["next_prefetch_deferred"], 2 - sum(room))
                self.assertLessEqual(progress["next_prefetch_ready"], sum(room))
                self.assertEqual(json.loads(stream.readline()), {"mode": "save"})
                with self.assertRaises(ValueError):
                    incoming.finish(Rollout(6, 5, "other"))
                futures = incoming.finish(self.target)
                self.assertEqual(set(futures), {0, 1})
                for actor, future in futures.items():
                    self.assertEqual(future.result(timeout=5), (f"g006-actor{actor:02d}.npz", False, f"data{actor}"))
