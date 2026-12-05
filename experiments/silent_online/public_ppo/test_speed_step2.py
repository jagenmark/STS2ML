"""Rejection, checkpoint and credit regression cases for the lagged PPO pipeline."""

from concurrent.futures import Future
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from pipeline_state import ACTORS, HORIZON, EpisodeSteps, Rollout, sha


class ShardTests(unittest.TestCase):
    def reject(self, case, message):
        from numeric import SCHEMA
        from ppo_learner import update

        rollout = Rollout(1, 0, "a" * 64)
        seen = EpisodeSteps()
        seen.record(0, "train_0", 1)
        seen.last[0] = (0, HORIZON)
        count = 2 * HORIZON
        zeros = np.zeros(count)
        parts = np.zeros((count, 4), dtype=int)
        parts[:4] = [(1, 0, 0, 0), (0, 2, 0, 0), (0, 5, 0, 0), (1, 8, 0, 0)]
        rewards = zeros.copy()
        rewards[:4] = [0.05, 0.50, 1.25, 2.05]
        cuts = np.zeros(count, dtype=bool)
        cuts[HORIZON - 1::HORIZON] = True
        payload = dict(
            **rollout.header(0), version=1, schema=SCHEMA,
            action=zeros.astype(int), cut=cuts, reward=rewards, done=cuts,
            value=zeros, logp=zeros, next_v=zeros, macro_v=zeros, next_macro_v=zeros,
            combat=cuts, next_combat=cuts, parts=parts,
            lane=np.repeat([0, 1], HORIZON), seed=np.repeat(["train_0", "train_1"], HORIZON),
            episode_step=np.r_[np.arange(HORIZON + 1, count + 1), np.arange(1, HORIZON + 1)],
            x=np.zeros(count, dtype=np.int16), a=np.zeros(count, dtype=np.int16),
            p=zeros, xo=np.arange(count + 1), ao=np.arange(count + 1), offsets=np.arange(count + 1),
        )
        if case == "sha":
            payload["behavior_sha"] = "b" * 64
        elif case == "duplicate":
            payload["actor_id"] = 1
        elif case == "short":
            payload["episode_step"] = payload["episode_step"][:-1]
        else:
            payload["episode_step"][:HORIZON] += 1
        shards = {actor: Future() for actor in range(ACTORS)}
        shards[0].set_result(payload)
        net, optimizer, rng = Mock(), Mock(), Mock()
        previous = seen.last.copy()
        with self.assertRaisesRegex(ValueError, message):
            update(shards, 1, net, optimizer, seen, rng, rollout=rollout)
        self.assertFalse(optimizer.mock_calls)
        self.assertFalse(rng.mock_calls)
        self.assertEqual(seen.last, previous)

    def test_incorrect_behavior_sha(self):
        self.reject("sha", "invalid behavior_sha")

    def test_duplicate_actor_shard(self):
        self.reject("duplicate", "invalid actor_id")

    def test_short_horizon(self):
        self.reject("short", "lane or horizon")

    def test_missing_step_across_horizon(self):
        self.reject("gap", "Missing training decision")


class BoundaryTests(unittest.TestCase):
    def test_copy_and_verify_both_weight_versions(self):
        from ppo_long import boundary_files, copy_boundary, latest_boundary

        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "train"
            source.mkdir()
            marker, current, optimizer = boundary_files(source, 2)
            previous = source / "v001.npz"
            for file in (current, previous, optimizer):
                file.write_bytes(file.name.encode())
            marker.write_text(json.dumps(dict(
                version=2, marks=[0, 2], actors=[None] * ACTORS,
                weights=dict(current=dict(version=2, sha256=sha(current)),
                             previous=dict(version=1, sha256=sha(previous))),
            )))
            (source / "protocol.json").write_text("{}")
            copy = Path(work) / "copy"
            copy_boundary(source, copy, 2)
            self.assertEqual(latest_boundary(copy), 2)
            (copy / previous.name).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "previous weight SHA"):
                latest_boundary(copy)

    def test_mid_combat_cut_bootstraps_each_head(self):
        from schema10_credit import split_advantages

        advantage, auxiliary = split_advantages(
            [2], [3], [7], [False], [True], [True], [True], [4], [5], gamma=0.995, lam=0.95,
        )
        self.assertEqual(auxiliary.item(), 7)
        self.assertAlmostEqual(advantage.item() + 3, 2 + 0.995 * 7, places=6)
        self.assertEqual(advantage.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
