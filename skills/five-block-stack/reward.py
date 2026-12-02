"""Intermediate rewards for the five-block stacking task."""
import numpy as np


def _potential(state):
    block, target, ee = state["block"], state["target"], state["ee"]
    value = 0.5 * np.exp(-10.0 * np.linalg.norm(ee - block))
    if state["grasped"]:
        value += 0.5 + 2.0 * np.clip((block[2] - 0.034) / 0.04, 0, 1)
        value += np.exp(-10.0 * np.linalg.norm(block[:2] - target[:2]))
    return float(value)


def reward(obs, action, info, default):
    # Reward changes in progress rather than paying indefinitely for holding a
    # block. One-off milestones are reset by the environment at each stage.
    previous = info["previous_reward_state"]
    progress = 0.0 if previous is None else _potential(info["reward_state"]) - _potential(previous)
    bonuses = {"grasp": 2.0, "lift": 4.0, "align": 5.0, "place": 6.0}
    return float(default + progress + sum(bonuses[name] for name in info["new_milestones"]))
