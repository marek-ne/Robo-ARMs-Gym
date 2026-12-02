"""Five-block SO-101 twin with sequential, manifest-defined goals."""
from __future__ import annotations

import numpy as np
import mujoco

from skills.registry import load
from twin.paths import repo_root
from twin.place_env import (ACTION_SCALE, CONTROL_HZ, GRIPPER_OPEN, GRIPPER_SCALE,
                            JOINT_NAMES, OPEN_THRESH, _jid)

SCENE = repo_root() / "urdf" / "so101" / "five_blocks.xml"
BLOCK_SIZE = 0.024


class FiveBlocksTwin:
    """Move five physical blocks through an ordered list of task stages."""

    def __init__(self, *, skill: str = "five-block-shuttle", seed: int = 0):
        manifest = load(skill)
        if manifest.get("gym") != "five-blocks":
            raise ValueError(f"{skill!r} is not a five-blocks skill")
        self.stage_specs = manifest.get("success", {}).get("stages")
        self.stages = self.stage_specs
        if not isinstance(self.stages, list) or not self.stages:
            raise ValueError("five-blocks skills need a nonempty success.stages list")
        for stage in self.stages:
            if not isinstance(stage, dict) or set(stage) not in ({"block", "pad"}, {"block", "on_block"}):
                raise ValueError("each stage must have block and exactly one of pad or on_block")
            if stage == {"block": "any", "on_block": "any"}:
                continue
            if any(type(value) is not int or not 0 <= value < 5 for value in stage.values()):
                raise ValueError("block and pad indices must be integers from 0 to 4")
            if stage.get("on_block") == stage["block"]:
                raise ValueError("a block cannot be stacked on itself")
        self._horizon = manifest["task_spec"]["horizon_steps"]
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.joint_ids = [_jid(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
        self.act_ids = [_jid(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINT_NAMES]
        self.ee_site = _jid(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.block_ids = [_jid(self.model, mujoco.mjtObj.mjOBJ_BODY, f"block_{i}") for i in range(5)]
        self.pad_ids = [_jid(self.model, mujoco.mjtObj.mjOBJ_BODY, f"pad_{i}") for i in range(5)]
        self.block_joints = [_jid(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"block_{i}_free") for i in range(5)]
        self.gripper_bodies = {_jid(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                               for name in ("gripper", "moving_jaw_so101_v1")}
        self.nsub = max(1, round((1 / CONTROL_HZ) / self.model.opt.timestep))
        self.rng = np.random.default_rng(seed)
        self.reset()

    @property
    def horizon(self):
        return self._horizon

    def ee_pos(self):
        return self.data.site_xpos[self.ee_site].copy()

    def block_positions(self):
        return self.data.xpos[self.block_ids].copy()

    def pad_positions(self):
        # The pad bodies sit at the table surface; targets are block centres.
        positions = self.data.xpos[self.pad_ids].copy()
        positions[:, 2] = 0.034
        return positions

    def gripper_opening(self):
        return float(self.data.qpos[self.model.jnt_qposadr[self.joint_ids[5]]])

    def _target(self, stage):
        if "pad" in stage:
            return self.pad_positions()[stage["pad"]]
        target = self.block_positions()[stage["on_block"]].copy()
        target[2] += BLOCK_SIZE
        return target

    def _resolve_stages(self):
        stages = []
        for spec in self.stage_specs:
            if spec == {"block": "any", "on_block": "any"}:
                block, base = self.rng.choice(5, size=2, replace=False)
                stages.append({"block": int(block), "on_block": int(base)})
            else:
                stages.append(spec.copy())
        return stages

    def obs(self):
        qpos = [self.data.qpos[self.model.jnt_qposadr[j]] for j in self.joint_ids]
        qvel = [self.data.qvel[self.model.jnt_dofadr[j]] for j in self.joint_ids]
        # Include the current target and progress so the policy can distinguish stages.
        stage = self.stages[min(self.stage, len(self.stages) - 1)]
        block = np.eye(5)[stage["block"]]
        return np.concatenate([qpos, qvel, self.ee_pos(), self.block_positions().ravel(),
                               self.pad_positions().ravel(), [self.gripper_opening()],
                               self._target(stage), block, [self.stage / len(self.stages)]])

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.steps = 0
        self.stage = 0
        self.stages = self._resolve_stages()
        self.milestones = set()
        self.previous_reward_state = None
        for jid, aid in zip(self.joint_ids[:5], self.act_ids[:5]):
            lo, hi = self.model.jnt_range[jid]
            value = float(np.clip(self.rng.uniform(-0.03, 0.03), lo, hi))
            self.data.qpos[self.model.jnt_qposadr[jid]] = value
            self.data.ctrl[aid] = value
        self.data.qpos[self.model.jnt_qposadr[self.joint_ids[5]]] = GRIPPER_OPEN
        self.data.ctrl[self.act_ids[5]] = GRIPPER_OPEN
        mujoco.mj_forward(self.model, self.data)
        return self.obs()

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError("action must be six finite values")
        action = np.clip(action, -1, 1)
        for i, aid in enumerate(self.act_ids[:5]):
            lo, hi = self.model.actuator_ctrlrange[aid]
            base = self.data.qpos[self.model.jnt_qposadr[self.joint_ids[i]]]
            self.data.ctrl[aid] = np.clip(base + ACTION_SCALE * action[i], lo, hi)
        aid = self.act_ids[5]
        lo, hi = self.model.actuator_ctrlrange[aid]
        self.data.ctrl[aid] = np.clip(self.data.ctrl[aid] + GRIPPER_SCALE * action[5], lo, hi)
        for _ in range(self.nsub):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        stage = self.stages[min(self.stage, len(self.stages) - 1)]
        positions = self.block_positions()
        block = positions[stage["block"]]
        target = self._target(stage)
        distance = float(np.linalg.norm(block - target))
        contacts = set()
        for contact in self.data.contact[:self.data.ncon]:
            bodies = {int(self.model.geom_bodyid[contact.geom1]),
                      int(self.model.geom_bodyid[contact.geom2])}
            if self.block_ids[stage["block"]] in bodies:
                contacts.update(bodies & self.gripper_bodies)
        grasped = contacts == self.gripper_bodies
        lifted = grasped and block[2] > 0.044
        aligned = lifted and np.linalg.norm(block[:2] - target[:2]) < 0.012 and block[2] >= target[2]
        placed = distance < 0.012
        achieved = {name for name, condition in (("grasp", grasped), ("lift", lifted),
                    ("align", aligned), ("place", placed)) if condition}
        new_milestones = achieved - self.milestones
        self.milestones.update(achieved)
        completed = distance < 0.012 and self.gripper_opening() >= OPEN_THRESH
        if completed and self.stage < len(self.stages):
            self.stage += 1
            self.milestones = set()
        success = self.stage == len(self.stages)
        done = success or self.steps >= self.horizon
        reward_state = {"block": block.copy(), "target": target.copy(),
                        "ee": self.ee_pos(), "grasped": grasped}
        previous_reward_state = self.previous_reward_state
        self.previous_reward_state = None if completed else reward_state
        info = {"reward_state": reward_state, "previous_reward_state": previous_reward_state,
                "success": success, "stage": self.stage, "stages": len(self.stages),
                "distance_m": distance, "block_positions": self.block_positions(),
                "pad_positions": self.pad_positions(), "ee_pos": self.ee_pos(),
                "active_block": stage["block"], "target_pos": target,
                "grasped": grasped, "lifted": lifted, "aligned": aligned,
                "placed": placed, "new_milestones": sorted(new_milestones)}
        return self.obs(), float(-distance + (1.0 if completed else 0.0) + (20.0 if success else 0.0)), done, info
