"""Closed-jaw carry, open on the pad, small cost for extra motion."""
from __future__ import annotations

import numpy as np


def reward(obs, action=None, info=None, default=0.0) -> float:
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    cube_x = float(obs[15])
    cube_z = float(obs[17])
    jaw = float(obs[21])
    wall_x = float(obs[23])
    extra = 0.0
    carrying = cube_x <= wall_x and cube_z > 0.05
    if carrying and jaw >= 0.1:
        extra -= 5.0 * jaw
    past = cube_x > wall_x
    dist_xy = float(np.linalg.norm(obs[15:17] - obs[18:20]))
    if past and dist_xy < 0.03 and cube_z < 0.06:
        extra += 2.0 * min(max(jaw, 0.0) / 1.2, 1.0)
    extra -= 0.01
    if action is not None:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        extra -= 0.02 * float(np.linalg.norm(a[:5]))
    return float(default) + extra
