"""CPU regression for overriding a restored PPO optimizer's learning rate."""

import copy
import unittest

import torch

from ppo_learner import adam_optimizer


class LearningRateTests(unittest.TestCase):
    def test_lr_override_preserves_adam_state(self):
        source = torch.nn.Linear(2, 1)
        original = adam_optimizer(source.parameters())
        self.assertEqual(original.param_groups[0]["lr"], 1e-4)
        original.param_groups[0]["lr"] = 2e-4
        source(torch.ones(1, 2)).square().sum().backward()
        original.step()
        checkpoint = copy.deepcopy(original.state_dict())

        for override in (None, 5e-5):
            with self.subTest(override=override):
                resumed = torch.nn.Linear(2, 1)
                optimizer = adam_optimizer(resumed.parameters(), checkpoint, learning_rate=override)
                self.assertEqual(optimizer.param_groups[0]["lr"], 2e-4 if override is None else override)
                for parameter, saved in zip(resumed.parameters(), checkpoint["state"].values(), strict=True):
                    for field in ("step", "exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(optimizer.state[parameter][field], saved[field], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
