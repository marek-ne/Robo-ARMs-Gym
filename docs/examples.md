# Examples

Copy one of these, change the skill name, open a pull request, comment `/train` **once**.

Local check (CPU, including a Mac):

```bash
pip install -e .
python -m unittest tests.test_governance
python -m twin eval --skill barrier --policy scripted --episodes 8
```

The merge bar still comes from the GitHub train job, not from your laptop.

## 1. Manifest only — scripted exam

Use this when the gym already has a scripted policy (`barrier`, `place`, `aloha-reach`).

`skills/my-barrier/skill.yaml`:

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

Create it with:

```bash
python -m skills.registry create my-barrier --from barrier --summary "Pick, clear the fence, place."
```

That command does not train.

## 2. Reward file — PPO then exam

Add `skills/my-barrier/reward.py` **and** the manifest. The trainer always starts from the env reward. Your function must add to `default`, not throw it away, unless you re-implement pick and place yourself.

```python
def reward(obs, action=None, info=None, default=0.0) -> float:
    # Keep pick / carry / place from the gym. Add one extra term.
    extra = 0.0
    return float(default) + extra
```

A closed-jaw carry bonus on `barrier` (same idea as `skills/barrier-carry/reward.py`):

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

## 3. Policy zip — eval only

Put a Stable-Baselines3 zip at `policies/my-barrier/policy.zip`. No `reward.py` in the same pull request.

## Allowed paths

One skill per pull request. Every file must match one of:

- `skills/<name>/skill.yaml`
- `skills/<name>/reward.py`
- `policies/<name>/*.zip`

Anything else (`twin/`, `.github/`, docs) is refused. The GPU job never sees a shell.

## What `/train` does

1. GitHub agent comments that the request was received.
2. Diff allowlist, weekly quota, Snyk Open Source.
3. AI gateway admits a gym runner. If none is free, the job **waits** (up to 45 minutes) and comments that it is waiting. Do not re-comment `/train`.
4. Train or eval, then a certificate comment. Merge when it says pass: Snyk passed, gateway admitted, success ≥ 0.8 over 50 episodes.

## Horizon vs step budget

| Gym | Horizon | What 50k PPO steps can do |
| --- | --- | --- |
| `reach` | 300 | Learnable from scratch. Reach is not certified yet (sampler). |
| `place` | short | Scripted already passes. |
| `barrier` | 600 | From-scratch PPO at 50k does not pick. Use the scripted teacher / residual path, or a reward that still includes pick. |
| `five-blocks` | 1800 | 50k will not certify. Manifest + unit tests first. |
| `aloha-reach` | short | Scripted left-arm reach. |

## Comments you will see

- **Train request received** — checks started.
- **Waiting for a gym runner** — gateway has no free runner yet; the job is polling.
- **Gym runner admitted** — train or eval started.
- **Train already running** — extra `/train` ignored.
- **Train certificate — pass/fail** — the only score that matters.

## Gym names

Set `gym:` when the folder name is not a built-in: `reach`, `place`, `barrier`, `aloha-reach`, `five-blocks`.
