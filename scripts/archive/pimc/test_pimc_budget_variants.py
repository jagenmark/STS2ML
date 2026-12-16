"""Engine-free checks of the isolated budget wrapper and real halving logic."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent / "experiments/silent_online/public_ppo"))

import pimc_v2 as v
from pimc_budget_variants import routing, variants


def root(act, room, cleared=False):
    observation = dict(context=dict(act=act, room_type=room), player=dict(hp=42, potions=[{}, {}]))
    return v.Root(observation, {}, [], (), {}, SimpleNamespace(act3_boss1_paid=cleared), None, [], "abc")


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.control = v.Budget(lanes=1, batch_size=1)
        self.arms = variants(self.control)

    def test_only_act2_eligible_rooms_change(self):
        self.assertEqual(list(self.arms), ["default", "early", "act2"])
        self.assertIs(self.arms["default"], self.control)
        self.assertEqual(self.arms["early"].at_stage("act3_boss2"), self.control)
        for act in (1, 2, 3):
            for room in ("Elite", "Boss", "Monster"):
                expected = self.control
                if act == 2 and room in ("Boss", "Elite"):
                    expected = replace(expected, halving_schedule=((8, 1), (4, 1), (2, 2)), close_gap=0.)
                self.assertEqual(self.arms["act2"].at_room(act, room), expected)
        json.dumps({name: asdict(value) for name, value in self.arms.items()})

    def test_reject_mixed_protocols(self):
        for wrong in (self.arms["early"], self.arms["act2"], replace(self.control, greedy=True),
                      replace(self.control, beam_depth=1), replace(self.control, close_gap=0.)):
            with self.assertRaises(ValueError):
                variants(wrong)

    def search(self, profile, arm, where, *, positive=False):
        # Leave search, at_stage, world generation, and sequential_halving intact.
        def drive(lanes, jobs, *args, **kwargs):
            profile.samples["engine_ms"].extend([1.0] * (2 * len(jobs)))
            return [float(positive and action == 0) for action, seed in jobs]

        with patch.object(v, "beam_search", return_value=list(range(8))), patch.object(v, "drive", drive):
            return v.search(where, [.3, .2, .2, .1, .05, .05, .05, .05], 0., self.arms[arm],
                            [], None, None, profile, baseline=2)

    def test_actual_search_counts_and_protected_bosses(self):
        profile = v.Profile()
        profile.samples["engine_ms"].append(5.)
        clock = iter(range(0, 28, 2))
        original = v.search
        with routing(clock=clock.__next__) as audit:
            for arm, where in [("default", root(2, "Elite")), ("act2", root(2, "Boss")),
                               ("early", root(2, "Boss")), ("early", root(3, "Boss")),
                               ("early", root(3, "Boss", True)), ("act2", root(3, "Boss")),
                               ("act2", root(3, "Boss", True))]:
                result = self.search(profile, arm, where)
                self.assertEqual(result[0], 2)
                record = audit[-1]
                self.assertEqual((record["variant"], record["stage"]), (arm, where.stage))
                self.assertEqual((record["baseline_probability"], record["top_probability"]), (.2, .3))
                self.assertEqual((record["hp"], record["potions"], record["baseline_rank"]), (42, 2, 3))
                self.assertEqual(record["cpu_seconds"], 2.)
                self.assertEqual(record["steps"], record["trees"] * 2)
                self.assertEqual(record["trees"], sum(len(r["candidates"]) * len(r["world_indices"])
                                                      for r in result[2]))
        self.assertIs(v.search, original)
        self.assertEqual([r["worlds"] for r in audit], [10, 4, 2, 2, 10, 10, 10])
        self.assertEqual([r["stopped"] for r in audit], [False, False, True, True, False, False, False])
        self.assertEqual([r["stop_gain"] for r in audit], [None, None, .001, .001, None, None, None])
        self.assertEqual([r["close_gap"] for r in audit], [.02, 0., .02, .02, .02, .02, .02])
        self.assertEqual(audit[1]["schedule"], [[8, 1], [4, 1], [2, 2]])
        json.dumps(audit, allow_nan=False)

    def test_promising_challenger_survives(self):
        with routing() as audit:
            result = self.search(v.Profile(), "early", root(2, "Elite"), positive=True)
        self.assertEqual(result[0], 0)
        self.assertEqual(audit[0]["worlds"], 6)
        self.assertFalse(audit[0]["stopped"])
        self.assertIsNone(audit[0]["cpu_seconds"])

    def test_restore_original_function_on_error(self):
        original = v.search
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with routing() as audit, patch.object(v, "beam_search", side_effect=RuntimeError("fixture")):
                v.search(root(2, "Elite"), [.5, .5], 0., self.control, [], None, None, v.Profile(), baseline=0)
        self.assertEqual(audit, [])
        self.assertIs(v.search, original)


if __name__ == "__main__":
    unittest.main()
