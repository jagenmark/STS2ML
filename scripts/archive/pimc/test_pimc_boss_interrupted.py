"""Receipt integrity checks that use no games or model files."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_boss_interrupted as audit
import pimc_boss_repro as repro


class InterruptedTests(unittest.TestCase):
    def test_usage_counts_only_this_worker_and_its_two_hosts(self):
        import psutil

        guard = repro.shared
        live = guard.Live(91, 9876, (79, 86))

        def fake(pid, mib):
            return SimpleNamespace(
                pid=pid,
                info={"name": "dotnet.exe"},
                name=lambda: "dotnet.exe",
                memory_info=lambda: SimpleNamespace(private=mib * 2**20, rss=(mib + 10) * 2**20),
            )

        worker = fake(1, 80)
        hosts = [fake(2, 150), fake(3, 180)]
        worker.children = lambda: hosts
        foreign = [fake(79, 1800), fake(86, 1900)]
        with (
            patch.object(psutil, "Process", return_value=worker),
            patch.object(psutil, "process_iter", return_value=hosts + foreign) as scan,
        ):
            live.usage.observe(live, [18.1, 5.6, 10], 4096, force=True)
            live.usage.observe(live, [18.2, 5.1, 9], 8192, force=True)
            self.assertEqual(live.usage.samples, 2)
            self.assertEqual(live.usage.summary()["peak_private_mib"], 410)
            self.assertEqual(live.usage.summary()["peak_working_set_sum_mib"], 440)
            self.assertEqual(live.usage.min_free, [18.1, 5.1, 9])
            scan.return_value = hosts + foreign + [fake(55, 20)]
            with self.assertRaises(guard.q.Paused):
                live.usage.observe(live, [18.2, 5.1, 9], 8192, force=True)

    def test_denial_is_once_before_any_player_or_host_setup(self):
        argv = ["repro", "--live-pid", "99", "--until", "2026-12-13T02:10:00+01:00", "--warm"]
        when = repro.datetime.fromisoformat("2026-12-13T02:00:02+01:00").timestamp()
        with (
            patch.object(sys, "meta_path", sys.meta_path.copy()),
            patch.object(sys, "argv", argv),
            patch.object(repro.time, "time", return_value=when),
            patch.object(repro.shared, "enough_history", return_value=False) as read,
            patch.object(repro.panel, "plan") as plan,
            patch.object(repro.shared, "acquire") as acquire,
        ):
            repro.main()
            for args in (argv + ["--cap"], [*argv[:4], "2026-12-13T03:00:00+01:00"]):
                with (
                    patch.object(sys, "argv", args),
                    self.assertRaisesRegex(ValueError, "short prefix"),
                ):
                    repro.main()
            read.assert_called_once()
            acquire.assert_not_called()
            plan.assert_not_called()

    def test_live_check_stops_on_resource_loss_or_a_new_supervisor(self):
        import psutil

        guard = repro.shared
        owner = guard.Live(91, 9876, (79, 86))
        with (
            TemporaryDirectory() as name,
            patch.object(guard.base, "PAUSE", Path(name) / "stop"),
            patch.object(guard, "HANDOFF", Path(name) / "lock"),
            patch.object(psutil, "pid_exists", return_value=True),
            patch.object(psutil, "pids", return_value=[79, 86]),
            patch.object(psutil, "Process") as process,
            patch.object(guard.Usage, "observe"),
            patch.object(guard.base, "resources") as free,
        ):
            process.return_value.create_time.return_value = owner.created
            free.return_value = [18, 9, 10]
            guard.check(owner, Path(name))
            free.return_value = [17.8, 5.5, 8.25]
            guard.check(owner, Path(name), starting=True)
            for low in ([18, 5.49, 10], [18, 6, 8.24]):
                free.return_value = low
                with self.assertRaises(guard.q.Paused):
                    guard.check(owner, Path(name), starting=True)
            free.return_value = [17.8, 4.5, 7.45]
            guard.check(owner, Path(name))
            for low in ([17.79, 10, 10], [20, 4.49, 12], [20, 12, 7.44]):
                free.return_value = low
                with self.assertRaises(guard.q.Paused):
                    guard.check(owner, Path(name))
            free.return_value = [18, 10, 12]
            process.return_value.create_time.return_value = 456
            with self.assertRaises(guard.q.Paused):
                guard.check(owner, Path(name))
            process.return_value.create_time.return_value = owner.created
            guard.base.PAUSE.touch()
            with self.assertRaises(guard.q.Paused):
                guard.check(owner, Path(name))

    def test_live_gate_checks_six_current_unbroken_samples_and_both_limits(self):
        guard = repro.shared
        limit = int(8.25 * repro.base.GIB)
        rows = [
            dict(
                segment="x",
                seconds=2 * i,
                groups={"dotnet": {"count": 24}},
                available=int(5.5 * repro.base.GIB),
                commit_free=limit,
            )
            for i in range(6)
        ]
        self.assertTrue(guard.admit(rows, 1))
        for key in ("available", "commit_free"):
            for i in range(6):
                rows[i][key] -= 1
                self.assertFalse(guard.admit(rows, 2))
                rows[i][key] += 1
        for bad, age in (
            (rows[:-1], 1),
            (rows, 6),
            (rows, -1),
            ([*rows[:-1], dict(rows[-1], segment="y")], 1),
            ([*rows[:-1], dict(rows[-1], seconds=19)], 1),
            ([*rows[:-1], dict(rows[-1], groups={"dotnet": {"count": 23}})], 1),
        ):
            with self.assertRaises(ValueError):
                guard.admit(bad, age)

    def test_prefix_stops_before_first_gap_and_balances_arm_order(self):
        plan = list(range(20))
        self.assertEqual(audit.prefix([*range(11), 12, 16, 19], plan), list(range(8)))
        self.assertEqual(audit.prefix([4, 5, 6], plan), [])
        for bad in ([1, 1, 2], plan, [0, 1, 25]):
            with self.assertRaises(ValueError):
                audit.prefix(bad, plan)

    def test_missing_pairs_have_both_extremes(self):
        self.assertEqual(audit.bounds(80, 100, 6, 2), [-16.0, 24.0])
        self.assertEqual(audit.bounds(100, 100, 6, 2), [4.0, 4.0])
        with self.assertRaises(ValueError):
            audit.bounds(80, 100, 60, 30)

    def test_interrupted_seed_is_tenth_in_recycled_host(self):
        plan = audit.panel.indices()
        position = plan.index(audit.FAILED)
        self.assertEqual(position, 1329)
        self.assertEqual(audit.FAILED, repro.TARGET)
        self.assertEqual(repro.preceding(), plan[position - position % 12 : position])
        self.assertEqual(
            plan[position - position % 12 : position],
            [6740660, 6750660, 6740661, 6750661, 6740662, 6750662, 6740663, 6750663, 6740664],
        )

    def test_trace_distinguishes_wire_and_sample_and_restores_hooks(self):
        class Diverged(Exception):
            pass

        def verify(seed, step, entry, match):
            if entry != match[step]:
                raise Diverged("premature difference")

        v = SimpleNamespace(PairedPrefix=list, PairDiverged=Diverged, check_pair_prefix=verify)
        for observed in (("hash2", 3), ("hash", 4)):

            def episode(i, record=None, match=None):
                if record is not None:
                    record.extend([("hash", 3)] * 483)
                    return {"status": "terminal", "steps": 500}, [], {}, {}
                v.check_pair_prefix(i, 482, observed, match)
                self.fail("Original check should have rejected the pair")

            marker = object()
            worker = SimpleNamespace(
                profile=SimpleNamespace(samples={}), policy_step=marker, episode=episode
            )
            with patch.dict(sys.modules, {"pimc_v2": v}):
                result = repro.replay(
                    worker, {"standard": None, "boss": None}, repro.TARGET, lambda: None, trace=True
                )
            self.assertEqual(result["arm"], "standard")
            self.assertEqual(
                result["signature"]["reason"], "observation" if observed[0] == "hash2" else "sample"
            )
            self.assertEqual(result["signature"]["expected"], ["hash", "3"])
            self.assertEqual(result["signature"]["observed"], list(map(str, observed)))
            self.assertIs(v.check_pair_prefix, verify)
            self.assertIs(worker.policy_step, marker)

    def test_terminal_and_exhausted_prefix_are_not_sample_changes(self):
        self.assertEqual(repro.reason(("hash", 3), ("hash", None)), "terminal")
        self.assertEqual(repro.reason(("hash", None), ("hash", 3)), "terminal")
        self.assertEqual(repro.reason(("hash", None), None), "exhausted")
        self.assertEqual(repro.reason(("other", None), ("hash", None)), "observation")

    def test_cycle_requires_repeated_suffix_and_keeps_distinct_arguments(self):
        a = dict(action="play_card", index=2)
        b = dict(action="play_card", index=3)
        self.assertIsNone(repro.action_cycle([]))
        self.assertIsNone(repro.action_cycle([a, a, b]))
        self.assertEqual(
            repro.action_cycle([b] + [a, b] * 7),
            dict(width=2, repetitions=7, covered=14, commands=[a, b]),
        )

    def test_only_blocked_modules_may_change_outside_the_pinned_player(self):
        private = repro.inputs
        old = dict(source={"perf04_probe.py": "a", "ppo_actor.py": "b"}, model="before")
        pin = repro.base.checksum(old)
        current = dict(
            old, source={**old["source"], "perf04_probe.py": "c", "critic_local.py": "d"}
        )
        self.assertEqual(
            private.compare(old, pin, current)["blocked_changes"],
            {"perf04_probe.py": ["a", "c"], "critic_local.py": [None, "d"]},
        )
        for doc in (
            dict(current, model="other"),
            dict(old, source={"ppo_actor.py": "b"}),
            dict(current, source={**current["source"], "ppo_actor.py": "new"}),
            dict(current, source={**current["source"], "unknown.py": "extra"}),
        ):
            with self.assertRaises(ValueError):
                private.compare(old, pin, doc)
        with self.assertRaises(ValueError):
            private.compare(old, "bad", old)
        for name in private.TRAINING_ONLY:
            with self.assertRaises(ImportError):
                private._PrivateImports.find_spec("package." + name)
        self.assertIsNone(private._PrivateImports.find_spec("ppo_actor"))
        with (
            patch.dict(sys.modules, {"package.ppo_learner": object()}),
            self.assertRaises(ValueError),
        ):
            private.isolate()

    def test_absence_is_distinct_from_false_in_public_diff(self):
        before = {"potions": [{"can_discard": False}]}
        after = {"potions": [{}]}
        self.assertEqual(
            list(repro.differences(before, after)), [(".potions[0].can_discard", True, False)]
        )


if __name__ == "__main__":
    unittest.main()
