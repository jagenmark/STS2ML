"""Small synthetic paired games for the offline PIMC budget report."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_budget_report as report


FIRST = 6_710_000


def root(name, act=2, room="Elite", stage="other", *, step=21):
    cheap = name == "act2" and act == 2
    early = name == "early" and stage != "act3_boss2"
    worlds = 2 if early else 4 if cheap else 6
    ms = 80 if early else 90 if cheap else 100
    fields = dict(digest=f"{step:064x}", baseline=3, choice=1 if cheap else 3,
                  reason="switch" if cheap else "early_baseline" if early else "baseline_best")
    audit = dict(**fields, act=act, room=room, stage=stage, variant=name,
                 schedule=deepcopy(report.ACT2 if cheap else report.DEFAULT),
                 close_gap=0. if cheap else .02, stop_gain=.001 if early else None, stopped=early,
                 worlds=worlds, trees=2 * worlds, steps=7 * worlds, cpu_seconds=ms / 500)
    return dict(**fields, stage=stage, fight=[act, 8, room], step=step, switch=cheap, ms=ms, audit=audit)


def row(i=0, *, first=FIRST, empty=False):
    index = first + i
    arms = {}
    for name in report.ARMS:
        roots = [] if empty or name == "policy" else [root(name)]
        receipt = dict(seed=f"TIME1129_EVAL_{index:07d}", status="terminal", a2=True, steps=500,
                       win=False, floor=46, reached_a3_boss=True, act3_boss1_clear=True)
        arms[name] = dict(receipt=receipt, seconds=2., cpu_seconds=1.5, skipped={}, roots=roots,
                          search_ms=sum(x["ms"] for x in roots),
                          search_cpu_seconds=sum(x["audit"]["cpu_seconds"] for x in roots))
    return dict(index=index, arms=arms, retries=[], order=list(report.choose_order(report.VARIANTS, i)))


class BudgetReportTests(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.folder = Path(private.name)
        self.protocol = dict(first=FIRST, seeds=6, policy_options={"commit_smith": True})
        self.save("protocol.json", self.protocol)

    def save(self, name, data):
        (self.folder / name).write_text(json.dumps(data), encoding="utf-8")

    def panel(self, n=6):
        for i in range(n):
            self.save(f"game-{FIRST+i}.json", row(i))

    def test_refuse_partial_extra_duplicate_wrong_order_or_menu(self):
        self.panel(5)
        with patch.object(sys, "argv", ["report", str(self.folder)]), self.assertRaises(ValueError):
            report.main()
        self.assertFalse((self.folder / "report.json").exists())
        self.panel()
        with self.assertRaisesRegex(ValueError, "Repeated seed"):
            report.summarize([row(), row()], draws=16)
        for broken in (row(0), dict(row(5), order=["default", "early", "act2"])):
            self.save(f"game-{FIRST+5}.json", broken)
            with self.assertRaises(ValueError):
                report.load_panel(self.folder)
        self.panel()
        self.save("protocol.json", dict(self.protocol, policy_options={}))
        with self.assertRaises(ValueError):
            report.load_panel(self.folder)
        self.save("protocol.json", self.protocol)
        self.save(f"game-{FIRST+6}.json", row(6))
        with self.assertRaises(ValueError):
            report.load_panel(self.folder)

    def test_cli_writes_only_aggregate_results_and_distinct_screens(self):
        self.panel()
        buf = StringIO()
        with patch.object(sys, "argv", ["report", str(self.folder)]), redirect_stdout(buf):
            report.main()
        text = (self.folder / "report.json").read_text(encoding="utf-8")
        for raw in ("TIME1129", str(FIRST), root("default")["digest"]):
            self.assertNotIn(raw, text + buf.getvalue())
        data = json.loads(text)
        self.assertEqual(json.loads(buf.getvalue())["vs_default"], data["vs_default"])
        self.assertEqual(data["slot_counts"], dict.fromkeys(report.VARIANTS, [2, 2, 2]))
        early = data["vs_default"]["early"]
        self.assertAlmostEqual(early["search_saving_pct"][0], 20.)
        self.assertAlmostEqual(early["search_cpu_saving_pct"][0], 20.)
        self.assertEqual(early["win_pp"], [0.] * 3)
        self.assertFalse(early["conservative_support"])
        self.assertEqual(early["screen"]["verdict"], "passes_screen")
        act2 = data["vs_default"]["act2"]
        self.assertEqual(act2["screen"]["verdict"], "passes_screen")
        self.assertEqual(act2["screen_15"]["verdict"], "reject")
        self.assertEqual(act2["act2_first_changes"], 6)
        self.assertEqual(data["arms"]["early"]["stops"], 6)
        self.assertEqual(data["arms"]["act2"]["act2"]["switches"], 6)
        self.assertEqual(data["arms"]["act2"]["stages"]["act2_elite"]["searches"], 6)

    def test_first_root_must_be_shared_and_timers_must_add_up(self):
        for key, wrong in (("digest", "a" * 64), ("baseline", 0), ("step", 16)):
            test = row()
            first = test["arms"]["act2"]["roots"][0]
            first[key] = wrong
            if key != "step":
                first["audit"][key] = wrong
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                report.check_row(test)
        for key, bad in (("seconds", .01), ("cpu_seconds", .01), ("search_ms", 0.),
                         ("search_cpu_seconds", 1.), ("seconds", float("nan"))):
            test = row()
            test["arms"]["early"][key] = bad
            with self.assertRaises(ValueError):
                report.check_row(test)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            test = row()
            test["arms"]["act2"] = row(empty=True)["arms"]["act2"]
            report.check_row(test)

    def test_route_each_room_and_protect_final_boss(self):
        for name in report.VARIANTS:
            for args in ((2, "Elite", "other"), (2, "Boss", "other"), (3, "Elite", "other"),
                         (3, "Boss", "act3_boss1"), (3, "Boss", "act3_boss2")):
                report.check_root(root(name, *args), name)
        for field, wrong in (("variant", "default"), ("stopped", True), ("stop_gain", .001),
                             ("close_gap", 0.), ("worlds", 2), ("steps", 0), ("schedule", report.ACT2)):
            sample = root("early", 3, "Boss", "act3_boss2")
            sample["audit"][field] = wrong
            with self.assertRaises(ValueError):
                report.check_root(sample, "early")
        sample = root("act2")
        sample["audit"]["schedule"] = report.DEFAULT
        with self.assertRaises(ValueError):
            report.check_root(sample, "act2")

    def test_pooled_seed_deltas_and_actual_search_denominator(self):
        rows = [row(i, first=offset) for offset in (FIRST, FIRST+10000) for i in range(6)]
        for sample in rows:
            arm = sample["arms"]["act2"]
            arm["roots"].append(root("act2", 3, "Boss", "act3_boss2", step=118))
            arm["search_ms"] += 100
            arm["search_cpu_seconds"] += .2
        rows[0]["arms"]["default"]["receipt"]["win"] = True
        rows[1]["arms"]["act2"]["receipt"]["win"] = True
        data = report.summarize(rows, draws=128)
        act2 = data["vs_default"]["act2"]
        self.assertEqual((act2["won_instead"], act2["lost_instead"]), (1, 1))
        self.assertEqual(data["arms"]["act2"]["searches"], 24)
        self.assertAlmostEqual(act2["search_saving_pct"][0], 5.)
        self.assertAlmostEqual(act2["search_cpu_saving_pct"][0], 5.)
        self.assertEqual(data["arms"]["act2"]["steps_per_search"], 35.)
        expected = report.compare(rows, "default", "act2", draws=128)
        self.assertEqual(act2["win_pp"], [100 * x for x in expected["win"]])
        self.assertEqual(act2["conservative_win_pp"], [100 * x for x in expected["conservative_win_95"]])

    def test_no_search_is_inconclusive_and_retries_are_redacted(self):
        empty = row(empty=True)
        empty["retries"] = ["private details"]
        empty["arms"]["default"]["skipped"] = {"clone:private details": 1}
        data = report.summarize([empty], draws=64)
        self.assertNotIn("private details", json.dumps(data))
        self.assertIsNone(data["arms"]["act2"]["ms_per_search"])
        self.assertIsNone(data["vs_default"]["early"]["search_saving_pct"])
        self.assertEqual(data["vs_default"]["early"]["screen"]["verdict"], "inconclusive")
        self.assertIn("retried_games", data["vs_default"]["early"]["review"])

    def test_caps_progress_regression_and_significant_slowdown(self):
        samples = [row(i) for i in range(6)]
        for sample in samples:
            arm = sample["arms"]["early"]
            arm["receipt"].update(status="step_limit", a2=False, reached_a3_boss=False, act3_boss1_clear=False)
            arm["seconds"] = 2.4
        early = report.summarize(samples, draws=128)["vs_default"]["early"]
        self.assertIn("excess_step_limits", early["review"])
        self.assertIn("clear_act2_pp", early["review"])
        self.assertFalse(early["screen"]["checks"]["episode"])
        self.assertEqual(early["screen"]["verdict"], "reject")

    def test_strict_win_and_interval_conditions_with_inclusive_cost_screen(self):
        saving = 100 * (1 - 92 / 100)
        candidate = dict(search_saving_pct=[saving] * 3, win_pp=[0., -.49, .49],
                         episode_change_pct=[0., 0., 0.], review=[])
        self.assertEqual(report.screen(candidate, 8)["verdict"], "passes_screen")
        for change in (dict(win_pp=[0., -.5, .5]), dict(search_saving_pct=[9., 0., 20.]),
                       dict(review=["retried_games"])):
            self.assertEqual(report.screen({**candidate, **change}, 8)["verdict"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
