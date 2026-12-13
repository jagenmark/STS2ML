"""Receipt integrity checks that use no games or model files."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_boss_interrupted as audit
import pimc_boss_repro as repro


class InterruptedTests(unittest.TestCase):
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
                    return {}, [], {}, {}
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
            self.assertEqual(result["signature"]["expected"], ["hash", "3"])
            self.assertEqual(result["signature"]["observed"], list(map(str, observed)))
            self.assertIs(v.check_pair_prefix, verify)
            self.assertIs(worker.policy_step, marker)

    def test_absence_is_distinct_from_false_in_public_diff(self):
        before = {"potions": [{"can_discard": False}]}
        after = {"potions": [{}]}
        self.assertEqual(
            list(repro.differences(before, after)), [(".potions[0].can_discard", True, False)]
        )


if __name__ == "__main__":
    unittest.main()
