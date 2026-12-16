"""Protocol, retry and attribution checks on small synthetic rows."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pimc_budget_panel as panel
import pimc_budget_evidence as evidence
import pimc_budget_report as report
from test_pimc_budget_report import FIRST, row


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        ticket = panel.pimc_ticket_host
        self.design = dict(first=FIRST, seeds=1536, policy_options=report.OPTIONS, workers=8,
                           row_references=False, model=panel.MODEL_SHA, source={"core": "unchanged"},
                           runtime=dict(manifest=ticket.MANIFEST_SHA, host=ticket.HOST_SHA,
                                        actor=ticket.t.ACTOR_SHA))

    def test_require_exact_cohorts_and_shared_protocol(self):
        second = dict(self.design, first=6720000)
        evidence.same_design([self.design])
        evidence.same_design([self.design, second])
        for bad in (self.design, dict(second, source={}), dict(second, model="wrong"), dict(second, workers=7)):
            with self.assertRaises(ValueError):
                evidence.same_design([self.design, bad])
        for bad in (dict(self.design, row_references=True), dict(self.design, runtime={}), second):
            with self.assertRaises(ValueError):
                evidence.same_design([bad])

    def test_refuse_changed_results_and_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            p = dict(self.design, seeds=1)
            panel.publish(path/"protocol.json", p)
            r = dict(row(), protocol_sha=panel.checksum(p))
            r["checksum"] = panel.checksum(r)
            dest = path/f"game-{FIRST}.json"
            panel.publish(dest, r)
            self.assertEqual(report.load_panel(path)[1], [r])
            with self.assertRaises(ValueError):
                panel.publish(dest, r)
            r["arms"]["policy"]["receipt"]["win"] = True
            dest.write_text(json.dumps(r), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Changed protocol"):
                report.load_panel(path)

    def test_join_by_first_changed_action_and_audit_unexplained_outcome(self):
        rows = [row(i) for i in range(6)]
        rows[0]["arms"]["act2"]["receipt"]["win"] = True
        rows[1]["arms"]["default"]["receipt"]["win"] = True
        rows[1]["arms"]["default"]["roots"][0].update(choice=2, switch=True, reason="switch")
        rows[1]["arms"]["default"]["roots"][0]["audit"].update(choice=2, reason="switch")
        result = evidence.describe(rows, 64)
        self.assertEqual(result["vs_policy"]["act2"]["gained"], 1)
        self.assertEqual(result["vs_policy"]["act2"]["first_switch"]["act2_elite"]["gained"], 1)
        self.assertEqual(result["vs_default"]["act2"]["first_different_action"],
                         {"act2_elite": dict(games=6, gained=1, lost=1)})
        bad = deepcopy(rows)
        bad[3]["arms"]["early"]["receipt"]["win"] = True
        with self.assertRaisesRegex(ValueError, "without a switch"):
            evidence.interventions(bad, "early")
        self.assertEqual(evidence.audit(bad, "early")["unmatched_receipt"]["gained"], 1)
        a = rows[0]["arms"]["default"]
        b = deepcopy(a)
        b["roots"][0]["digest"] = "0"*64
        self.assertEqual(evidence.split_point(a, b, "act2"), "unmatched_root")
        b = deepcopy(a)
        b["roots"][0]["choice"] += 1
        self.assertEqual(evidence.split_point(a, b, "early"), "unexpected_choice")

    def test_resource_and_stop_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            folder = out/"jobs"
            folder.mkdir()
            expected = b"paused"
            pause = out/"training_pause"
            pause.write_bytes(expected)
            future = time.time() + 60
            with patch.multiple(panel, OUT=out, PAUSE=pause, RELEASE=out/"released"), patch.object(
                    panel, "resources", return_value=[24., 7., 7.]) as headroom:
                self.assertTrue(panel.allowed(folder, future, expected))
                self.assertFalse(panel.allowed(folder, 0, expected))
                for limits in ([23.4, 8., 8.], [24., 6., 8.], [24., 7., 6.]):
                    headroom.return_value = limits
                    self.assertFalse(panel.allowed(folder, future, expected))
                headroom.return_value = [24., 7., 7.]
                with self.assertRaises(ValueError):
                    panel.allowed(folder, future, b"different")
                (folder/"STOP").touch()
                self.assertFalse(panel.allowed(folder, future, expected))
                self.assertEqual(pause.read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
