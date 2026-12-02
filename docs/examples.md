# Copy-paste examples

Read [GUIDE.md](GUIDE.md) first (what's available, how to choose, expected, output). This page is files only.

Local check is not a certificate:

```bash
pip install -e .
python -m twin eval --skill barrier --policy scripted --episodes 8
```

## Manifest only — scripted exam

Gyms with a teacher: `barrier`, `place`, `aloha-reach`.

```bash
python -m skills.registry create my-barrier --from barrier --summary "Pick, clear the fence, place."
```

Or write `skills/my-barrier/skill.yaml`:

```yaml
skill: my-barrier
version: 0.1.0
gym: barrier
summary: Pick the can, clear the fence, set it down on pad B with the jaw open.
task_spec:
  observation:
    - joint_pos(6)
    - joint_vel(6)
    - ee_pos(3)
    - block_pos(3)
    - goal_pos(3)
    - gripper_opening(1)
    - block_to_goal(1)
    - wall_pos(3)
    - wall_size(3)
    - episode_frac(1)
  action: joint_position_delta(6)
  horizon_steps: 600
preconditions:
  robot: so101-12v
  dof: 6
  workspace_radius_m: 0.35
  camera_required: false
policy:
  kind: sb3-ppo
  base: null
  checkpoint_uri: null
eval_certificate:
  min_success_rate: 0.8
  min_episodes: 50
  eval_id: null
safety_envelope:
  max_joint_vel_frac: 0.5
  max_torque_frac: 0.5
  estop: ctrl_c
  geofence: workspace_radius_m
```

Live tree: [`skills/barrier/skill.yaml`](../skills/barrier/skill.yaml).

## Reward — PPO then exam

Add `skills/my-barrier/reward.py` next to the manifest. **Add to** `default`. Do not replace pick/place unless you re-implement them.

```python
def reward(obs, action=None, info=None, default=0.0) -> float:
    extra = 0.0
    return float(default) + extra
```

Closed-jaw carry on `barrier` (live: [`skills/barrier-carry/reward.py`](../skills/barrier-carry/reward.py)):

```python
import numpy as np

def reward(obs, action=None, info=None, default=0.0) -> float:
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    cube_x, cube_z, jaw, wall_x = float(obs[15]), float(obs[17]), float(obs[21]), float(obs[23])
    extra = 0.0
    carrying = cube_x <= wall_x and cube_z > 0.05
    if carrying and jaw >= 0.1:
        extra -= 5.0 * jaw
    return float(default) + extra
```

## Policy zip — eval only

`policies/my-barrier/policy.zip`. No `reward.py` in the same PR.

## Five-blocks

`gym: five-blocks` plus `success.stages`. Live: [`skills/five-block-shuttle/skill.yaml`](../skills/five-block-shuttle/skill.yaml).
