"""REG-08 offline decision checks, no engines or model imports."""
import unittest
from reg08_report import screen


def arm(mode, speed, change, value):
    movement = {}
    for i in range(2, 8):
        row = dict(value_return_rms=value*(-1)**i, value_gap_rms=1, value_remaining_rms=.1,
                   change=change, start_gap=.1, remaining=.03, retraced=.7, learner_kl=.02)
        movement[str(i)] = dict(combat=row, macro=row.copy())
    return dict(mode=mode, decisions=6*24576, decisions_per_second=speed,
                refresh=[dict(mode=mode, anchors=1024, seconds=.1) for _ in range(8)],
                metrics_sha256="fixture", gradient_norm_max=1., movement=movement)


class Screen(unittest.TestCase):
    def setUp(self):
        self.report = dict(phase="local", plan_sha256="fixture", control=arm("behavior", 100, .1, 1),
                           candidate=arm("local", 90, .05, .75))

    def test_exact_limits_and_parity(self):
        result = screen(self.report, 0)
        self.assertEqual(result["decision"], "further_study")
        self.assertEqual(result["ratios"]["reversal"], .75)
        self.assertEqual(result["candidate"]["combat"]["odd"]["value_return"], -.75)

    def test_each_gate_required(self):
        for params in [(89, .05, .75), (90, .049, .75), (90, .05, .751)]:
            self.report["candidate"] = arm("local", *params)
            self.assertEqual(screen(self.report, 0)["decision"], "hold")

    def test_reject_undefined_direction(self):
        self.report["candidate"]["movement"]["5"]["combat"]["value_return_rms"] = None
        with self.assertRaises(ValueError):
            screen(self.report, 0)
