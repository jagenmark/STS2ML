"""Byte parity with the original encoder and bit parity across diagnostic modes."""

import base64
from concurrent.futures import Future
import gzip
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from settings import REPO


class ObservationTests(unittest.TestCase):
    def test_deck_cache_reuses_bytes_for_unchanged_features(self):
        from rollout import native  # noqa: F401 - load the pinned feature kernels.
        from schema10_features import card_group_key, deck_group

        one = dict(id="CARD.STRIKE_SILENT", type="Attack", cost=1, description="First")
        two = dict(id="CARD.DEFEND_SILENT", type="Skill", cost=1)
        original = deck_group(card_group_key([one, two]))
        self.assertIs(original, deck_group(card_group_key([dict(one, description="Changed"), two])))
        self.assertNotEqual(original, deck_group(card_group_key([two, one])))
        self.assertNotEqual(original, deck_group(card_group_key([dict(one, cost=2), two])))

    def test_saved_host_observations_match_original_encoder(self):
        import numeric
        from rollout import Rollout, native
        from history import PublicHistory
        from macro import MacroMemory
        from schema10_features import ADDRESS

        with gzip.open(Path(__file__).with_name("test_speed_step1_observations.json.gz")) as archive:
            samples = json.load(archive)
        self.assertIn("combat", {sample["label"] for sample in samples})
        self.assertTrue(any(sample["label"].startswith("macro_") for sample in samples))
        self.assertGreater(sum(sample["label"].startswith("sequential_") for sample in samples), 1)

        def replay(sample):
            board = sample["state"]
            game = Rollout.__new__(Rollout)
            game._game = SimpleNamespace(closed=False, _observation_digest=lambda: native.digest(board))
            game._state = board
            game._pending = None
            game._encode = numeric.encode
            game.selected, game.cursor = sample["selected"], sample["cursor"]
            game.previous_choice = sample["previous"]
            game.observed_history = PublicHistory(sample["history"])
            game.macro = MacroMemory(board)
            game.macro.restore(sample["macro"])
            game.public_map_layout = lambda: sample["map_layout"]
            return game

        for sample in samples:
            with self.subTest(sample=sample["label"]):
                game = replay(sample)
                with patch("rollout.numeric.public_board", wraps=numeric.public_board) as canonicalize:
                    _, (board, docs, prior, _) = game.features(include_teacher=False)
                    nested_combat = bool(sample["state"].get("combat_state"))
                    self.assertEqual(canonicalize.call_count, 1 + nested_combat)
                self.assertEqual(board, base64.b64decode(sample["board"]))
                self.assertEqual(docs, [base64.b64decode(doc) for doc in sample["candidates"]])
                self.assertEqual(prior.tobytes(), base64.b64decode(sample["prior"]))
                self.assertEqual([list(ADDRESS.unpack_from(doc)) for doc in docs], sample["refs"])
                self.assertEqual([[a.kind, a.args] for a in game._pending[1]], sample["order"])


def bits(value):
    if isinstance(value, dict):
        return {key: bits(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [bits(child) for child in value]
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    return value


class LearnerTests(unittest.TestCase):
    def test_same_v1755_checkpoint_and_rollout_produce_identical_update(self):
        import torch
        from ppo_learner import update
        from pipeline_state import EpisodeSteps
        from schema10_torch import EMA
        from schema10_credit import split_advantages
        from service import Net, load, weights

        fixture = Path(os.getenv("PUBLIC_STEP1_FIXTURE", str(
            REPO / "artifacts/public-ppo-schema10-speed-step1/profile"
        )))
        checkpoint = fixture / "train"
        if not (fixture / "shards/g1755-actor11.npz").is_file():
            self.skipTest("Run the Helmer actor profile to capture v1755 learner inputs")
        with np.load(checkpoint / "v1755.npz") as archive:
            saved = dict(archive)
        state = torch.load(checkpoint / "opt-1755.pt", map_location="cpu", weights_only=False)
        shards = []
        for actor in range(12):
            with np.load(fixture / f"shards/g1755-actor{actor:02}.npz") as archive:
                shards.append(dict(archive))

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)

        def train(diagnostics):
            net = Net(int(saved["width"]), int(saved["heads"]))
            load(net, saved)
            adam = torch.optim.Adam(net.parameters(), lr=1e-4, eps=1e-5)
            # Adam mutates the tensors it loads, so each pass gets fresh storage.
            adam.load_state_dict(torch.load(
                checkpoint / "opt-1755.pt", map_location="cpu", weights_only=False,
            )["adam"])
            self.assertTrue(adam.state)
            ema = EMA(net, saved)
            self.assertEqual(ema.steps, 1755 * 24)
            rng = np.random.default_rng()
            rng.bit_generator.state = state["numpy"]
            torch.set_rng_state(state["cpu"])
            seen = EpisodeSteps.restore(state)
            prefetched = {actor: Future() for actor in range(12)}
            for actor, future in prefetched.items():
                future.set_result(shards[actor])
            with (
                # The archived v1755 shards encode the original reward schedule.
                patch("ppo_learner.REWARD_WEIGHTS", (0.1, 1.0, 5.0, -1.0)),
                patch("schema10_credit.split_advantages", wraps=split_advantages) as gae,
                patch.object(net, "forward", wraps=net.forward) as forward,
            ):
                metrics = update(prefetched, 1755, net, adam, seen, rng, ema=ema, diagnostics=diagnostics)
                self.assertEqual(gae.call_count, 48 if diagnostics else 24)
                self.assertEqual(forward.call_count, 73 if diagnostics else 48)
            self.assertEqual(metrics["optimizer_steps"], 24)
            return metrics, weights(net), adam.state_dict(), ema.export(), rng.permutation(3072)

        full, *expected = train(True)
        sparse, *actual = train(False)
        self.assertEqual(set(full) - set(sparse), {
            "value_mse_after", "reward_ablation_gradient_l2", "reward_ablation_policy_grad_norm",
            "advantage_return_rms_difference", "clip_fraction", "approximate_kl",
            "policy_logp_change_rms", "advantage_logp_covariance",
        })
        self.assertEqual(sparse, {key: full[key] for key in sparse})
        for label, left, right in zip(("weights", "Adam", "EMA", "permutation"), expected, actual, strict=True):
            with self.subTest(component=label):
                self.assertTrue(bits(left) == bits(right), f"{label} changed")

    def test_diagnostics_cadence_uses_the_completed_boundary(self):
        from ppo_timed import full_diagnostics

        full = [v + 1 for v in range(1755, 1774) if full_diagnostics(v, 1755, 1774, 10, False)]
        self.assertEqual(full, [1756, 1760, 1770, 1774])
        self.assertFalse(full_diagnostics(1756, 1755, 1774, 10, False))
        self.assertTrue(full_diagnostics(1756, 1755, 1774, 10, True))
        self.assertTrue(full_diagnostics(1760, 1760, 1774, 10, False))
        self.assertTrue(full_diagnostics(1775, 1755, 1780, 10, False))


if __name__ == "__main__":
    unittest.main()
