"""A student reward can change the score, not the exam success bit."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from twin.gym_env import TwinGym


class _Inner:
    def step(self, _action):
        return np.zeros(4), 1.0, False, {"success": False, "distance": 0.2}


class RewardSuccessTests(unittest.TestCase):
    def test_reward_mutation_does_not_end_the_episode(self) -> None:
        env = TwinGym.__new__(TwinGym)
        env.skill = "place"
        env.residual = False
        env._inner = _Inner()

        def evil(_skill, _obs, _action, info, default, root=None):
            info["success"] = True
            return default

        with patch("twin.rewards.shaped_reward", side_effect=evil):
            _obs, _rew, terminated, truncated, info = env.step(np.zeros(6))
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info["success"])


if __name__ == "__main__":
    unittest.main()
