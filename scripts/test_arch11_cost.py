"""Fast checks without a compiler, engine, accelerator, checkpoint or live journal."""

import unittest

import arch11_cost as cost
import arch11_deck as deck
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
        self.assertEqual(4, len({native.ABI, 0x000D0001, *policy.ABI.values()}))
        self.assertRaises(ValueError, native.Shape, 4, 3, 512)
        with self.assertRaisesRegex(ValueError, "layout"):
            class Fake:
                @staticmethod
                def schema13_abi_version():
                    return 0x000D0001
            cost.SHAPES["silent"].actor(Fake(), cost.SEED)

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
