"""Waypoint teacher for FiveBlocksTwin.

Hover, sink, shut, lift, detour out of the cube row, carry, set down, open.
Rebuilds the plan when the stage changes or the previous plan ran out.
"""

from __future__ import annotations

import numpy as np

from twin import ik

HOVER_H = 0.075
CARRY_H = 0.080
RELEASE_H = 0.003
VIA_X = 0.22
JAW_APPROACH = 0.45
STRADDLE = np.array([0.0, 1.0, 0.0])


def _stage_plan(pick: np.ndarray, goal: np.ndarray) -> list[tuple[np.ndarray, float, int]]:
    pick = np.asarray(pick, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    carry_pick = np.array([pick[0], pick[1], pick[2] + CARRY_H])
    carry_goal = np.array([goal[0], goal[1], max(goal[2], pick[2]) + CARRY_H])
    via_pick = np.array([VIA_X, pick[1], carry_pick[2]])
    via_goal = np.array([VIA_X, goal[1], carry_goal[2]])
    plan: list[tuple[np.ndarray, float, int]] = [
        (pick + np.array([0.0, 0.0, HOVER_H]), JAW_APPROACH, 55),
    ]
    for z in (0.05, 0.036, 0.025, 0.016, 0.008, 0.0):
        plan.append((pick + np.array([0.0, 0.0, z]), JAW_APPROACH, 16))
    plan.append((pick.copy(), ik.JAW_SHUT, 45))
    plan.append((carry_pick, ik.JAW_SHUT, 50))
    plan.append((via_pick, ik.JAW_SHUT, 40))
    plan.append((via_goal, ik.JAW_SHUT, 70))
    plan.append((carry_goal, ik.JAW_SHUT, 50))
    plan.append((goal + np.array([0.0, 0.0, 0.018]), ik.JAW_SHUT, 30))
    plan.append((goal + np.array([0.0, 0.0, 0.008]), ik.JAW_SHUT, 30))
    plan.append((goal + np.array([0.0, 0.0, RELEASE_H]), ik.JAW_SHUT, 40))
    plan.append((goal + np.array([0.0, 0.0, RELEASE_H]), ik.JAW_OPEN, 40))
    plan.append((goal + np.array([0.0, 0.0, HOVER_H]), ik.JAW_OPEN, 40))
    return plan


def _plan_len(plan) -> int:
    return sum(hold for _, _, hold in plan)


def _sync(env) -> tuple[np.ndarray, float]:
    if env.steps == 0:
        env._fb_stage = None
        env._fb_t0 = 0
    stage_i = min(int(env.stage), len(env.stages) - 1)
    stage = env.stages[stage_i]
    pick = getattr(env, "_fb_pick", None)
    goal = getattr(env, "_fb_goal", None)
    rebuild = getattr(env, "_fb_stage", None) != stage_i
    if not rebuild and pick is not None and goal is not None:
        t = env.steps - int(env._fb_t0)
        if t >= _plan_len(_stage_plan(pick, goal)):
            rebuild = True
    if rebuild:
        env._fb_stage = stage_i
        env._fb_t0 = env.steps
        env._fb_pick = env.block_positions()[stage["block"]].copy()
        env._fb_goal = env._target(stage).copy()
        pick = env._fb_pick
        goal = env._fb_goal
    if "on_block" in stage:
        goal = env._target(stage).copy()
    plan = _stage_plan(pick, goal)
    t = env.steps - int(env._fb_t0)
    for target, jaw, hold in plan:
        if t < hold:
            return target, jaw
        t -= hold
    return plan[-1][0], plan[-1][1]


def scripted_five_blocks_action(env) -> np.ndarray:
    """Open -> hover block -> sink -> close -> detour -> set down -> release."""
    stage = env.stages[min(int(env.stage), len(env.stages) - 1)]
    block = env.block_positions()[stage["block"]]
    goal = env._target(stage)
    holding = env.gripper_opening() < 0.30 and float(block[2]) > 0.044
    xy = float(np.linalg.norm(block[:2] - goal[:2]))
    pos_gain = ik.POS_GAIN
    if holding and xy < 0.035 and float(block[2]) < float(goal[2]) + 0.035:
        # Only after the cube is already over the target. Overshoot leftover xy.
        dest = np.array([
            goal[0] + (goal[0] - block[0]),
            goal[1] + (goal[1] - block[1]),
            float(goal[2]) + 0.002,
        ])
        jaw = ik.JAW_SHUT if xy > 0.007 or float(block[2]) > float(goal[2]) + 0.008 else ik.JAW_OPEN
        pos_gain = 2.4
    else:
        dest, jaw = _sync(env)
    arm = ik.ik_delta(
        env,
        np.asarray(dest, dtype=np.float64),
        approach=ik.DOWN,
        opening=STRADDLE,
        pos_gain=pos_gain,
    )
    return np.concatenate([arm, [ik.jaw_delta(env, jaw)]])


def plan_length(env) -> int:
    n = 0
    for stage in env.stages:
        pick = env.block_positions()[stage["block"]]
        n += _plan_len(_stage_plan(pick, env._target(stage)))
    return n
