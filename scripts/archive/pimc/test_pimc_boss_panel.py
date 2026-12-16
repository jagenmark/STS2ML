"""No engine or GPU. Validate the paired PIMC-03 screen on synthetic games."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_boss_report as report

panel = report.panel


def fixed_game(i):
    rec = dict(
        seed=f"TIME1129_EVAL_{i:07d}",
        status="terminal",
        a2=True,
        act=3,
        act1_name="Overgrowth",
        steps=780,
        reached_a2_boss=True,
        reached_a3_boss=True,
        act3_boss1_clear=True,
        win=True,
    )
    return dict(
        index=i,
        order=list(panel.order(i)),
        arms={k: dict(receipt=rec.copy(), roots=[], skipped={}) for k in panel.ARMS},
    )


def decision(room="Elite", switched=True, t=301):
    return dict(
        digest="a" * 64,
        baseline=1,
        choice=2 if switched else 1,
        step=t,
        trees=16,
        fight=[2, 10, room],
        reason="switch" if switched else "baseline_best",
        stage="other",
    )


class BossTests(unittest.TestCase):
    def test_schedule(self):
        games = panel.indices()
        self.assertEqual(len(set(games)), 1792)
        for start in panel.STARTS:
            a = [i for i in games if start <= i < start + panel.N]
            self.assertEqual(a, list(range(start, start + 896)))
            self.assertEqual(sum(panel.order(i)[1] == "standard" for i in a), 448)

    def test_remembered_elite_draws_do_not_change_boss_search(self):
        # Real seed 6750016 recorded two more skipped opportunities in standard.
        row = fixed_game(6750016)
        row["arms"]["standard"]["skipped"] = {"remembered_draw_order": 2}
        report.validate(row)
        row["arms"]["boss"]["skipped"] = {"remembered_draw_order": 3}
        with self.assertRaises(ValueError):
            report.validate(row)
        row["arms"]["boss"]["skipped"] = {"clone:timeout": 1}
        with self.assertRaises(ValueError):
            report.validate(row)

    def test_same_prefix_different_action(self):
        row = fixed_game(6740000)
        row["arms"]["standard"]["roots"] = [decision()]
        row["arms"]["boss"]["roots"] = [decision("Boss", True, 399)]
        report.validate(row)
        self.assertEqual(report.first_change(row), "standard_act2_elite")
        row["arms"]["standard"]["roots"] = [decision(switched=False)]
        report.validate(row)
        self.assertEqual(report.first_change(row), "boss_act2_boss")
        row["arms"]["boss"]["roots"] = [decision()]
        with self.assertRaises(ValueError):
            report.validate(row)

    def test_equal_arms_must_have_equal_receipts(self):
        row = fixed_game(6740001)
        for k in ("standard", "boss"):
            row["arms"][k]["roots"] = [decision("Boss")]
        report.validate(row)
        self.assertEqual(report.first_change(row), "same")
        row["arms"]["standard"]["receipt"]["steps"] -= 1
        with self.assertRaises(ValueError):
            report.validate(row)

    def test_paired_statistics_and_sparse_pairs(self):
        self.assertEqual(report.exact_p(5, 0), 0.0625)
        self.assertEqual(report.exact_p(0, 5), 0.0625)
        self.assertEqual(report.exact_p(4, 4), 1.0)
        self.assertEqual(report.exact_p(0, 0), 1.0)
        p = report.paired([(40, 0, 0)])
        self.assertEqual(p["pp"], [0.0, 0.0, 0.0])
        self.assertLess(p["conservative_pp"][0], 0.0)
        self.assertGreater(p["conservative_pp"][1], 0.0)
        # Opposite constant panels may not be mixed into one bootstrap stratum.
        self.assertEqual(report.paired([(10, 10, 0), (10, 0, 10)])["pp"], [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            report.paired([(10, 10, 1)])

    def test_conditional_and_pooled_decisions(self):
        games = [fixed_game(i) for i in range(24)]
        for row in games:
            row["arms"]["standard"]["roots"] = [decision()]
            row["arms"]["standard"]["receipt"]["win"] = False
            report.validate(row)
        sample = report.describe([games[:12], games[12:]])
        self.assertEqual(sample["contrasts"]["boss_vs_standard"]["win"]["gained"], 24)
        self.assertEqual(report.decision(sample, [sample]), "consider_independent_replication")
        other = deepcopy(sample)
        other["contrasts"]["boss_vs_standard"]["win"]["pp"][0] = -0.1
        self.assertEqual(report.decision(sample, [sample, other]), "retain_standard")
        sample["contrasts"]["boss_vs_standard"]["a2"]["pp"][2] = -0.1
        self.assertEqual(report.decision(sample, [sample]), "retain_standard")
        sample["arms"]["policy"]["caps"] = 1
        self.assertEqual(report.decision(sample, [sample]), "hold_caps")


if __name__ == "__main__":
    unittest.main()
