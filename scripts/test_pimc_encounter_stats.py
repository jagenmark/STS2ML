"""Synthetic, CPU-only checks of PIMC-05 sampling and denominators."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_encounter_stats as stats


def fight(**changes):
    return dict(dict(id="A+B", act=1, floor=2, room_type="Monster", state="x",
                     died=False, start_hp=40, hp_loss=5, potions=0), **changes)


def panel(label, a, b, source="natural"):
    return dict(label=label, source=source, design="matched", seeds={"a": a, "b": b})


class EncounterTests(unittest.TestCase):
    def test_potions(self):
        action = dict(kind="used", combat=True, act=1, floor=2, room_type="Monster")
        trace = dict(encounters=[fight(), fight(floor=3)])
        self.assertEqual([x["potions"] for x in stats.natural(trace)], [None, None])
        trace["potions"] = [action, action, dict(action, combat=False), dict(action, kind="discarded")]
        self.assertEqual([x["potions"] for x in stats.natural(trace)], [2, 0])
        trace["encounters"].append(fight())
        self.assertEqual([x["potions"] for x in stats.natural(trace)], [None, 0, None])
        trace["potions"].append(dict(action, floor=4))
        self.assertTrue(all(x["potions"] is None for x in stats.natural(trace)))

    def test_sources_repeats_and_missing(self):
        rows = list(stats.report([panel("v1", [fight(), fight(hp_loss=1)],
                                        [fight(hp_loss=9, died=True, potions=None)], source)
                                  for source in ("frozen", "practice")]))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual((row["states"], row["trials"], row["exposed"]), (2, 3, 2))
            self.assertEqual((row["hp_loss"], row["died"]), (6, .5))
            self.assertEqual((row["potions_missing"], row["potions_states"]), (1, 1))
            self.assertIsNone(row["potions_se"])
            self.assertIsNone(row["death_hi"])
            self.assertIsNone(row["died_delta"])

    def test_paired_and_absent(self):
        first, second, absent = stats.report([
            panel("v1", [fight()], [fight(hp_loss=7)]),
            panel("v2", [fight(hp_loss=7)], [fight(hp_loss=9)]),
            panel("v3", [], [])])
        self.assertAlmostEqual(first["death_hi"], .65762, places=5)
        self.assertEqual((second["hp_loss_delta"], second["hp_loss_delta_se"]), (2, 0))
        self.assertEqual(absent["seen_delta"], -1)
        self.assertIsNone(absent["died"])

    def test_cluster_and_design(self):
        p = panel("v1", [fight(), fight(state="y")], [])
        row, = stats.report([p])
        self.assertEqual((row["states"], row["exposed"], row["seen"]), (2, 1, .5))
        self.assertIsNone(row["hp_loss_se"])
        for override in (dict(design="different"), dict(seeds={"a": []})):
            with self.assertRaises(ValueError):
                list(stats.report([p, dict(p, label="v2", **override)]))

    def test_ema_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {f"P_{i:07d}": dict(encounters=[fight()], potions=[]) for i in range(3)}
            (root / "choices.json").write_text(json.dumps(data, indent=2))
            (root / "eval-protocol.json").write_text(json.dumps(dict(
                seeds=3, seed_start=0, panel="P", checkpoint="x", checkpoint_sha256="y")))
            receipts = [dict(seed=s, status="terminal") for s in list(data)[:2]]
            (root / "receipts.json").write_text(json.dumps(receipts))
            self.assertEqual(len(stats.ema(root, 2)["seeds"]), 2)
            with self.assertRaises(ValueError):
                stats.ema(root, None)


if __name__ == "__main__":
    unittest.main()
