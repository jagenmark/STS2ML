"""Offline screening and timing guards. No engine or tensor dependencies."""
from datetime import datetime
import unittest
from unittest.mock import patch

import reg07_lr_screen as s


class Gate(unittest.TestCase):
    def test_denies_early_or_expired(self):
        for now in (datetime(2026, 12, 12, 23, 45), s.END):
            with patch.object(s, "datetime") as clock:
                clock.now.return_value = now
                with self.assertRaisesRegex(RuntimeError, "Outside CPU"):
                    s.guard()

    def test_missing_release(self):
        with patch.object(s, "datetime") as clock, patch.object(s, "RELEASE") as release:
            clock.now.return_value = s.START
            release.is_file.return_value = False
            with self.assertRaisesRegex(RuntimeError, "PIMC"):
                s.guard()

    def test_both_panels_required(self):
        def row(tv, kl, retraced, value):
            return dict(vs_start=dict(tv=tv, kl=kl), retraced=retraced, return_value=value)
        def panel():
            return dict(measures=dict(combat={"control":row(.1,.05,.8,-.4),
                                             "ga4-2x":row(.06,.03,.6,.35),
                                             "ga4-4x":row(.1,.09,.6,.2)}))
        results = {v:panel() for v in s.SEEDS}
        self.assertEqual(s.screen(results), ["ga4-2x"])
        results[21503]["measures"]["combat"]["ga4-2x"]["return_value"] = -.41
        self.assertEqual(s.screen(results), [])
        with self.assertRaises(ValueError):
            s.screen({21292:panel()})
