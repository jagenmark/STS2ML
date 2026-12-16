"""Fast checks without a compiler, engine, accelerator, checkpoint or live journal."""

import unittest

import arch11_cost as cost
import arch11_deck as deck
import arch11_ffn as ffn
import arch11_ffn_report as ffn_report
import arch11_native as native
import arch11_policy as policy
import arch11_report as report


class ProtocolTest(unittest.TestCase):
    def test_orders_and_batch_mix(self):
        rows = list(range(512))
        batches = cost.batches(rows, True)
        self.assertEqual([x for b in batches for x in b], rows)
        self.assertEqual([sum(len(b) == n for b in batches) for n in (1, 2, 3)], [346, 68, 10])
        for i in range(22):
            a = cost.rotation(i, "a", cost.SHAPES)
            self.assertEqual(cost.rotation(i, "b", cost.SHAPES), list(reversed(a)))
            self.assertEqual(set(a), set(cost.SHAPES))

    def test_experimental_abi_is_distinct(self):
        self.assertEqual(3 + len(policy.ABI), len({native.ABI, 0x000D0001, 0x0A110300, *policy.ABI.values()}))
        self.assertRaises(ValueError, native.Shape, 4, 3, 512)
        with self.assertRaisesRegex(ValueError, "layout"):
            class Fake:
                @staticmethod
                def schema13_abi_version():
                    return 0x000D0001
            cost.SHAPES["silent"].actor(Fake(), cost.SEED)
        with self.assertRaisesRegex(ValueError, "layout"):
            native.Shape(4, 4, 768).actor(None, cost.SEED)

    def test_ffn_policy_only_export_and_dimensions(self):
        for key in ("ffn512", "ffn768"):
            common = policy.policy_source("schema10_actor.c", key)
            self.assertIn("policy = 2 * width;", common)
            self.assertIn("erff(x", common)
            self.assertNotIn("public_context", common)
            self.assertNotIn("weights[VALUE]", common)
            self.assertNotIn("expected_value(", policy.policy_source("schema12_actor.c", key))
            entry = policy.policy_source("schema13_actor.c", key)
            self.assertNotIn("arch11_bind", entry)
            self.assertIn(f"0x{policy.ABI[key]:08X}", entry)
            self.assertIn(f"STS2ML-arch11-p-{key}-", policy.policy_source("schema13_shared_panels.h", key))
        def source(name):
            return policy.policy_source(name, "ffn768")

        self.assertIn("hidden + 3 * token_floats", source("schema10_actor.c"))
        self.assertIn("needed = 8 * token_floats", source("schema10_actor.c"))
        self.assertIn("10 * layer + offsets", source("schema11_actor.c"))
        self.assertIn("{0, 3, 4, 7}", source("schema11_actor.c"))
        # The 8D value decoder offset belongs only to the precursor source.
        self.assertIn("(size_t)8 * total_tokens", native.private_source("schema12_actor.c", ffn=768))
        self.assertNotIn("total_tokens", source("schema12_actor.c"))
        self.assertIn("channels[768]", source("schema13_token_panels.h"))
        self.assertIn("a += n * 768", source("schema13_token_panels.h"))

    def test_ffn_orders_and_capacity(self):
        for a, b in (("a", "b"), ("c", "d")):
            keys, direction = ffn.order(a)
            reverse_keys, reverse = ffn.order(b)
            self.assertEqual(set(keys), {"s13", *ffn.MODELS})
            for i in range(22):
                self.assertEqual(cost.rotation(i, direction, keys)[::-1], cost.rotation(i, reverse, reverse_keys))
        layout = {"tokens": {"mean": 20}, "tokens_squared": 418, "choices": {"mean": 5}}
        parts = {k: ffn_report.budget(v, layout, 21, 32) for k, v in ffn.MODELS.items()}
        self.assertEqual(parts["L5F512"]["trunk"] - parts["L4F768"]["trunk"], 512 * 418)
        self.assertEqual(sorted(parts, key=lambda x: parts[x]["trunk"]),
                         ["L4F512", "L4F768", "L5F512", "L5F768"])
        extra = ffn_report.budget(ffn.MODELS["L5F512"], layout, 21, 128)
        self.assertEqual(extra["value"] - parts["L5F512"]["value"], 96 * 96 * 256)
        for k in ("policy", "trunk"):
            self.assertEqual(extra[k], parts["L5F512"][k])

    def test_learner_t_targets_count_trunk_and_cuts_once(self):
        parts = dict(trunk=600, value=60, policy=40)
        for cuts in (0, 2, 10):
            ratio = ffn_report.work_ratio(parts, 100, dict(unique=10, nonterminal_cuts=cuts))
            self.assertAlmostEqual(ratio, (6*700*10 + 660*(10+cuts))/(6*10*100))
        with self.assertRaises(ValueError):
            ffn_report.work_ratio(parts, 100, dict(unique=10, nonterminal_cuts=11))

    def test_ffn_receipts_fail_closed(self):
        spec = ffn.MODELS["L4F768"]
        row = dict(shape=spec.key, rebind=True, rows=512, choices=2642, max_context=None,
                   abi=policy.ABI["ffn768"], panel_bytes=10*2**20, max_prob=1e-6, max_logit=1e-6)
        ffn.validate_check(row, spec)
        for changed in (dict(max_context=0.), dict(max_logit=float("nan")), dict(max_prob=3e-5),
                        dict(panel_bytes=8*2**20), dict(rebind=False), dict(abi=policy.ABI["ffn512"])):
            self.assertRaises(ValueError, ffn.validate_check, row | changed, spec)

    def test_ffn_replay_normalizes_by_decisions(self):
        run = dict(rows=512, calls=424, status="publisher", samples=[[1., 1000]] * 424,
                   sum_us=424., sum_cycles=424000, checksum=2.)
        passes = [{"results": {"a": run.copy()}} for _ in range(4)]
        actual = ffn_report.summarize(passes, "a", 424)
        self.assertAlmostEqual(actual["per_decision_mcycles"], 424000/512e6)
        self.assertEqual(actual["p95_call_us"], 1.)
        for bad in (dict(sum_cycles=0), dict(checksum=3), dict(samples=run["samples"][:-1])):
            passes[-1]["results"]["a"] = run | bad
            self.assertRaises(ValueError, ffn_report.summarize, passes, "a", 424)

    def test_private_actor_drops_both_decoders(self):
        for key in ("small", "silent"):
            common = policy.policy_source("schema10_actor.c", key)
            self.assertIn("policy = 2 * width;", common)
            self.assertIn("erff(x", common)
            self.assertIn("memcpy(actor->public_context", common)
            self.assertNotIn("weights[VALUE]", common)
            self.assertNotIn("expected_value(", policy.policy_source("schema12_actor.c", key))
        self.assertIn("hidden + 4 * token_floats", native.private_source("schema10_actor.c"))
        self.assertIn("a += n * 1024", native.private_source("schema13_token_panels.h"))
        self.assertIn("(size_t)9 * total_tokens", native.private_source("schema12_actor.c"))

    def test_overlap_uses_next_collection_and_preserves_residual(self):
        a = dict(learner_start=10, learner_end=15, gpu_update_seconds=4)
        b = dict(learner_start=15.25, dispatch=10, barrier=14, actor_seconds=[4],
                 actor_timing_seconds=[dict(forward=2, idle=1)])
        self.assertAlmostEqual(report.overlap([a, b]), 24576 / 5.25)
        self.assertAlmostEqual(report.overlap([a, b], 2, 1, 0, False), 24576 / 6.25)
        self.assertAlmostEqual(report.overlap([a, b], 2, 1, 0, True), 24576 / 5.25)
        self.assertAlmostEqual(report.overlap([a, b], 2, 2, .75, True), 24576 / 8.25)
        self.assertAlmostEqual(report.overlap([a, b], 2, lambda r: r["learner_end"]-13, .75, True), 24576 / 8.25)
        self.assertAlmostEqual(ffn_report.learner_margin([a, b], 1, 24576/6.25), 1., places=4)
        self.assertIsNone(ffn_report.learner_margin([a, b], 2, 24576/6))

    def test_corrupted_repeat_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unmatched replay"):
            report.summarize([dict(results={"k": dict(checksum=k)}) for k in (0, 1)], "k", False)


@unittest.skipUnless(__name__ == "__main__" and cost.FIXTURE.is_file(),
                     "run the standalone Windows script on the migration archive")
class FixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = cost.frozen_rows()

    def test_layout_preserves_choices_and_public_history(self):
        variants, cards, _ = deck.layouts(self.rows)
        self.assertEqual((len(cards), sum(map(len, cards))), (512, 10736))
        self.assertEqual((min(map(len, cards)), max(map(len, cards))), (13, 31))
        self.assertEqual(sum(r is a for a, r in zip(self.rows, variants["deck_macro"], strict=True)), 426)
        self.assertEqual(sum(len(r[1]) for r in self.rows), 2642)
        for key in cost.LAYOUTS:
            cost.validate_layout(self.rows, [cost.reframe(r, key) for r in self.rows])

    def test_unsafe_reindex_is_rejected(self):
        from schema10_features import ADDRESS
        from schema13_features import decode
        row = self.rows[0]
        address = len(decode(row[0])[1]) - 1
        with self.assertRaisesRegex(ValueError, "address"):
            deck.replace_deck((row[0], [ADDRESS.pack(address, -1) + row[1][0][4:]], *row[2:]))


if __name__ == "__main__":
    native.setup()
    unittest.main()
