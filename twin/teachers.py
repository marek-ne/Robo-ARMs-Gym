"""Scripted teachers used for eval, BC, and optional residual wrapping."""

from __future__ import annotations

import numpy as np

from twin.gym_env import gym_name_of


def scripted_action(skill: str, gym_env) -> np.ndarray | None:
    """Action on the inner twin, or None when this gym has no teacher."""
    inner = getattr(gym_env, "_inner", gym_env)
    name = gym_name_of(skill)
    if name == "barrier":
        from twin.barrier_control import scripted_barrier_action

        return np.asarray(scripted_barrier_action(inner), dtype=np.float32)
    if name == "place":
        from twin.place_control import scripted_place_action

        return np.asarray(scripted_place_action(inner), dtype=np.float32)
    if name == "aloha-reach":
        from twin.aloha_mini2 import scripted_aloha_action

        return np.asarray(scripted_aloha_action(inner), dtype=np.float32)
    if name == "reach":
        from twin.control import jacobian_p_action

        return np.asarray(jacobian_p_action(inner), dtype=np.float32)
    if name == "five-blocks":
        from twin.five_blocks_control import scripted_five_blocks_action

        return np.asarray(scripted_five_blocks_action(inner), dtype=np.float32)
    return None
