"""Stage-progress reward for shuttle (same potential as stack)."""
import numpy as np


def _potential(state):
    block, target, ee = state["block"], state["target"], state["ee"]
    value = 0.5 * np.exp(-10.0 * np.linalg.norm(ee - block))
    if state["grasped"]:
        value += 0.5 + 2.0 * np.clip((block[2] - 0.034) / 0.04, 0, 1)
        value += np.exp(-10.0 * np.linalg.norm(block[:2] - target[:2]))
    return float(value)


def reward(obs, action=None, info=None, default=0.0):
    info = info or {}
    previous = info.get("previous_reward_state")
    current = info.get("reward_state")
    progress = 0.0
    if previous is not None and current is not None:
        progress = _potential(current) - _potential(previous)
    bonuses = {"grasp": 2.0, "lift": 4.0, "align": 5.0, "place": 6.0}
    extra = sum(bonuses[name] for name in info.get("new_milestones") or [] if name in bonuses)
    return float(default + progress + extra)
