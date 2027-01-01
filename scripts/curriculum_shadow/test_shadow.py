import copy
import unittest
from types import SimpleNamespace

import numpy as np

from .fresh_transfer import measure
from .report import audit


class ProbeTest(unittest.TestCase):
    def setUp(self):
        lanes = {
            i: dict(
                episodes=[],
                macro=np.zeros(4096, bool),
                terminal=np.zeros(4096, bool),
                logp=np.full(4096, -2.0),
            )
            for i in range(6, 24)
        }
        self.batch = SimpleNamespace(version=9, count=4096, lanes=lanes)
        self.logp = np.full(24 * 4096, -2.0)
        self.lane = lanes[6]
        for end, length, win in [
            (10, 15, False),
            (20, 10, True),
            (1096, 1076, False),
            (4096, 3000, False),
        ]:
            self.lane["episodes"].append(dict(offset=end - 1, steps=length, lane=6, win=win))
            self.lane["terminal"][end - 1] = True

    def test_no_change_and_split(self):
        r = measure(self.batch, 10, self.logp)
        self.assertEqual(r["mean"], 0.0)
        self.assertEqual(r["split_means"], [0.0, None])
        self.lane["macro"][10] = True
        self.logp[6 * 4096 + 10] += np.log(3)
        r = measure(self.batch, 10, self.logp)
        self.assertEqual(r["ratio_outside_half_to_two"], 1)
        self.assertAlmostEqual(r["macro_mean"], r["mean"])
        self.assertEqual(r["combat_mean"], 0.0)

    def test_fault_and_bad_ratio(self):
        self.lane["episodes"].append({"status": "host_error"})
        self.assertEqual(measure(self.batch, 10, self.logp)["status"], "incomplete")
        self.logp[6 * 4096 + 10] = np.nan
        self.assertEqual(measure(self.batch, 10, self.logp)["status"], "invalid_ratio")

    def test_alignment(self):
        self.logp[6 * 4096 + 10] += np.log(1.5)
        self.logp[6 * 4096 + 20] += np.log(0.5)
        result = measure(self.batch, 10, self.logp)
        self.assertEqual(result["games"], 3)
        self.assertAlmostEqual(result["mean"], 0.5 / 3)
        self.assertEqual(result["rows"], 4086)
        self.assertEqual(measure(self.batch, 9, self.logp)["status"], "ineligible")

    def test_malformed(self):
        self.lane["episodes"][1]["seed_replay"] = True
        self.assertEqual(measure(self.batch, 10, self.logp)["status"], "invalid_trajectory")

    def test_late_start(self):
        self.lane["episodes"][-1]["steps"] = 2999
        self.assertEqual(measure(self.batch, 10, self.logp)["games"], 2)


class ReceiptTest(unittest.TestCase):
    def setUp(self):
        dead = dict(alive=False, verified=True)
        row = dict(
            index=0,
            track="openings",
            encounter="A",
            greedy=dead,
            solver=dead,
            seed_id="first",
            samples=[dict(draw=i, alive=i == 5) for i in range(1, 6)],
        )
        self.data = dict(
            version=9999,
            status="blocked",
            report=dict(
                k=5,
                planned=4,
                failures=[dict(index=3)],
                results=[
                    row,
                    dict(index=1, track="anchor"),
                    dict(
                        row,
                        index=2,
                        seed_id="second",
                        samples=[dict(dead, draw=i) for i in range(1, 6)],
                    ),
                ],
                per_encounter_recommendations=[dict(fresh_losses=3)],
            ),
        )

    def test_anchor_and_rescue(self):
        before = copy.deepcopy(self.data)
        r = audit(self.data)
        self.assertEqual(before, self.data)
        self.assertEqual(r["excess_losses"], 1)
        self.assertEqual(r["unknown"], 1)
        self.assertEqual(r["encounters"]["A"]["joint_unsolved"], 1)
        self.assertEqual(r["encounters"]["A"]["solver_deaths"], 2)

    def test_duplicate(self):
        self.data["report"]["failures"][0]["index"] = 0
        with self.assertRaises(ValueError):
            audit(self.data)

    def test_repeated_loss(self):
        self.data["report"]["results"][2]["seed_id"] = "first"
        with self.assertRaises(ValueError):
            audit(self.data)

    def test_unverified(self):
        self.data["report"]["results"][0]["solver"]["verified"] = False
        with self.assertRaises(ValueError):
            audit(self.data)


class ForecastTest(unittest.TestCase):
    def test_no_same_seed_leakage(self):
        from .historical_validation import forecasts

        previous = {"a": ("X", 1), "b": ("X", 0), "c": ("Y", 1)}
        first = forecasts(previous, {"a": "X"})
        previous["a"] = ("Y", 0)
        self.assertEqual(first, forecasts(previous, {"a": "X"}))

    def test_insufficient(self):
        from .historical_validation import compare

        self.assertEqual(
            compare({"a": ("X", 1), "b": ("X", 0)}, {"c": ("X", 0)})["status"],
            "insufficient_support",
        )


class RefreshTest(unittest.TestCase):
    def test_unchanged_and_race(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from . import report as c

        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(c, "inputs") as inputs,
            patch.object(c, "build", return_value={"sample": True}) as build,
        ):
            directory = Path(name)
            inputs.return_value = (64,)
            prev, out = c.refresh(None, None, directory, None)
            self.assertTrue(out.exists())
            self.assertEqual(c.refresh(None, None, directory, prev), (prev, None))
            self.assertEqual(build.call_count, 1)
            inputs.side_effect = [(128,), (192,)]
            with self.assertRaises(ValueError):
                c.refresh(None, None, directory, prev)
            self.assertEqual(list(directory.iterdir()), [out])


class InteractionTest(unittest.TestCase):
    def test_interaction(self):
        from .validate_probe import exact

        result = exact(0.60, 0.41)
        self.assertGreater(result["local_estimate"], 0)
        self.assertAlmostEqual(result["whole_game"], -0.004)

    def test_concentration(self):
        from .validate_probe import rollout

        batch, logp = rollout(
            [([0.5] * 30, [0.99] * 30, True)] + [([0.5] * 30, [0.5] * 30, False)] * 17
        )
        check = measure(batch, 10, logp)["path_check"]
        self.assertLess(check["effective_games"], 1.01)
        self.assertGreater(check["largest_share"], 0.99)

    def test_path_overflow(self):
        from .validate_probe import rollout

        batch, logp = rollout([([0.25] * 900, [0.95] * 900, True)])
        check = measure(batch, 10, logp)["path_check"]
        self.assertIsNone(check["mean"])
        self.assertEqual(check["largest_share"], 1)


class OfflineEndToEnd(unittest.TestCase):
    def test_synthetic_checkpoint_and_panel(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path

        import torch

        from . import report as c

        with tempfile.TemporaryDirectory() as name:
            base = Path(name)
            run = base / "synthetic"
            train = run / "train"
            panel = run / "paired-v64"
            inbox = base / "evaluator" / "inbox"
            for d in (train, panel, inbox):
                d.mkdir(parents=True)
            contract = dict(schema=15, clock=dict(version=64), scratch=dict(practice_lanes=6))
            group = [3, "Boss", 1, "TEST", 2]
            history = [
                ["S14_TRAIN_100_6_1", group, False, 0],
                ["S14_TRAIN_100_0_2", group, True, 100],
            ]
            bank = dict(generation=64, history=history)
            pt = train / "v64.pt"
            torch.save(dict(contract=contract, bank=json.dumps(bank)), pt)
            receipt = dict(contract=contract, sha256=hashlib.sha256(pt.read_bytes()).hexdigest())
            raw = json.dumps(receipt).encode()
            (train / "v64.json").write_bytes(raw)
            (train / "latest.json").write_text(
                json.dumps(dict(version=64, receipt=hashlib.sha256(raw).hexdigest()))
            )
            for i in range(192):
                game = dict(
                    seed=f"S15_BLOCK1_{i:07d}",
                    checkpoint=receipt["sha256"],
                    steps=1,
                    routed={"macro": 1},
                    index=i,
                    actor="ema",
                    won=i != 0,
                    capped=False,
                    fights=[[3, 15, "Boss", "TEST", {}]],
                    last=[3, 15, "Boss", "TEST", "combat_play"],
                    end=dict(hp=0 if i == 0 else 20),
                )
                (panel / f"block1-ema-{i:03}.json").write_text(json.dumps(game))
            (inbox / "broken.json").write_text("{")
            prev, out = c.refresh(run, base / "evaluator", base, None)
            report = json.loads(out.read_bytes())
            self.assertIn("broken.json", report["rejected"])
            self.assertEqual(report["training"]["excluded"], 1)
            self.assertEqual(
                report["greedy_40m"]["encounters"]["TEST"], dict(arrivals=192, deaths=1)
            )
            self.assertEqual(c.refresh(run, base / "evaluator", base, prev), (prev, None))
            (train / "v64.json").write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                c.snapshot(train, 64)
            (train / "v64.json").write_bytes(raw)
            pt.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                c.snapshot(train, 64)


class ArrivalTest(unittest.TestCase):
    def test_aliases_and_duplicates(self):
        from .arrivals import canonical

        self.assertEqual(canonical("B+A+A"), "A|A|B")
        self.assertNotEqual(canonical("A+A+B"), canonical("B+A"))
        self.assertEqual(
            canonical(
                "MONSTER.DECIMILLIPEDE_SEGMENT_BACK+MONSTER.DECIMILLIPEDE_SEGMENT_FRONT+MONSTER.DECIMILLIPEDE_SEGMENT_MIDDLE"
            ),
            "DECIMILLIPEDE",
        )


class BudgetTest(unittest.TestCase):
    def test_exact_census_and_reproducibility(self):
        from .solver_budget import simulate

        old = {i: (str(i % 4), int(i % 3 == 0)) for i in range(50)}
        now = {i: (str(i % 7), int(i % 4 == 0)) for i in range(50)}
        r = simulate(old, now, repeats=10)
        self.assertEqual(r, simulate(old, now, repeats=10))
        for field in ("spread_pooled_mean", "uniform_mean", "spread_mean"):
            self.assertAlmostEqual(r["budgets"][-1][field], 0.0)

    def test_zero_joint_support(self):
        from .solver_budget import simulate

        with self.assertRaises(ValueError):
            simulate({1: ("A", 1), 2: ("B", 1)}, {3: ("A", 0)})


class CostTest(unittest.TestCase):
    def test_last_draw_matters(self):
        from .solver_cost import prefix

        row = dict(
            samples=[dict(draw=i, alive=i == 5, seconds=2) for i in range(1, 6)],
            greedy=dict(alive=False),
            solver=dict(alive=False),
        )
        self.assertEqual(prefix(row, 3)["false_joint_failure"], 1)
        self.assertEqual(prefix(row, stop=True)["seconds"], 0)
        row["samples"][1]["alive"] = True
        self.assertEqual(prefix(row, stop=True)["seconds"], 6)
        self.assertEqual(prefix(row, stop=True)["false_joint_failure"], 0)

    def test_fixed_forecast(self):
        from .historical_validation import compare

        outcomes = {"a": ("A", 1), "b": ("B", 0)}
        r = compare({}, outcomes, draws=100, fixed={"a": (0.5, 0.8), "b": (0.5, 0.2)})
        self.assertAlmostEqual(r["gain"], 0.3)
        self.assertIsNone(r["frozen_tv"])
