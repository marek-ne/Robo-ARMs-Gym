# End-to-end guide

People come here to **run a desk-arm gym**, **add a skill**, and **get a pass/fail certificate** on GitHub. You never get a shell on the gym.

Read this page once. Copy files from [examples.md](examples.md). Rules-only copy: [CONTRIBUTING.md](../CONTRIBUTING.md). Referee: [GOVERNANCE.md](../GOVERNANCE.md).

## Flow

```mermaid
flowchart TD
  A[1. Pick a gym] --> B[2. Run it on your laptop]
  B --> C[3. Open a PR with only skill files]
  C --> D[4. Comment /train once]
  D --> E[Snyk + weekly quota]
  E --> F[AI gateway admits a gym runner]
  F --> G[Exam: 50 episodes]
  G --> H[Certificate comment on the PR]
  H -->|pass| I[Merge]
  H -->|fail| J[Change the skill files, wait, /train later]
```

**50 episodes is the exam, not training.** `/train` always scores 50 episodes. PPO runs only if the PR has `reward.py`; that path did not pass `barrier` from scratch. Scripted `barrier` and `place` already pass.

Busy runner: the job **waits** and comments. Do not comment `/train` again.

## What's available

Two robots. Five gyms. Skills are folders under `skills/`.

| Gym | Robot | Scene | Pass means | Good first choice when… |
| --- | --- | --- | --- | --- |
| `barrier` | SO-101 | Can, fence, two pads | Can on pad B, jaw open, fence not touched | You want the flagship task |
| `place` | SO-101 | Block, two pads, no fence | Block on pad B, jaw open | You want pick-and-place without a fence |
| `five-blocks` | SO-101 | Five cubes, five pads | Your `success.stages` all complete | You want a multi-step table task |
| `reach` | SO-101 | End-effector to a 3D point | Within 2 cm | You want a short-horizon PPO experiment |
| `aloha-reach` | AlohaMini2 | Left arm to a marker | Left wrist within 2 cm | You want the dual-arm model (left arm only) |

Skills already in the tree:

| Skill | Gym | Status |
| --- | --- | --- |
| [`barrier`](../skills/barrier/skill.yaml) | `barrier` | Scripted exam passes 50/50. Clip: [barrier-carry.mp4](../videos/twin/barrier-carry.mp4) |
| [`barrier-carry`](../skills/barrier-carry/skill.yaml) | `barrier` | Same scene; jaw stays closed until past the fence |
| [`place`](../skills/place/skill.yaml) | `place` | Scripted exam passes 50/50 |
| [`five-block-shuttle`](../skills/five-block-shuttle/skill.yaml) | `five-blocks` | Gym only. Clip: [five-block-shuttle.mp4](../videos/twin/five-block-shuttle.mp4) |
| [`five-block-stack`](../skills/five-block-stack/skill.yaml) | `five-blocks` | Gym only |
| [`reach`](../skills/reach/skill.yaml) | `reach` | Not certified (26/50; sampler puts targets behind the arm) |
| [`aloha-reach`](../skills/aloha-reach/skill.yaml) | `aloha-reach` | Gym only |

## How to choose

**Choose a gym** from the table above. Then choose **what the pull request contains**. That decides what `/train` does.

| I will send | `/train` does | Choose this when… |
| --- | --- | --- |
| Only `skills/<name>/skill.yaml` | Scripted policy, 50 episodes | The gym already has a teacher (`barrier`, `place`, `aloha-reach`) |
| `skill.yaml` **and** `reward.py` | PPO, then 50 episodes | You are shaping reward. Keep the env reward; add terms |
| `policies/<name>/*.zip` | Eval that zip, 50 episodes | You trained elsewhere and want the exam only |

One skill per pull request. Do not mix a zip and a `reward.py`.

Set `gym:` in the manifest when the folder name is not a gym name (`barrier-carry` needs `gym: barrier`).

Honest budgets:

| Gym | Horizon | 50k PPO from scratch |
| --- | --- | --- |
| `reach` | 300 | Can learn; not certified yet |
| `place` | short | Scripted already passes |
| `barrier` | 600 | Does not learn pick. Keep the env reward or use the scripted path |
| `five-blocks` | 1800 | Will not certify at 50k. Land the gym + unit tests first |
| `aloha-reach` | short | Scripted left-arm reach |

## What is expected

On the laptop (not the certificate):

```bash
pip install -e .
python -m twin eval --skill barrier --policy scripted --episodes 8
```

On the pull request:

- Diff is only `skills/<name>/skill.yaml`, optional `skills/<name>/reward.py`, or `policies/<name>/*.zip`
- No edits to `twin/` or `.github/` in the same PR
- `reward.py` is `def reward(obs, action, info, default) -> float` and **adds to** `default`
- Comment `/train` **once** (author or collaborator). One successful job per GitHub user per week
- Merge bar: Snyk passed, gateway admitted a gym runner, success **≥ 0.8 over 50 episodes**

Refused: any other path, cloud model on the probe, score under the bar. Busy runner is **not** a refuse.

## Examples

Copy-paste files: [examples.md](examples.md).

Worked trees in this repo:

- Scripted fence exam: [`skills/barrier/`](../skills/barrier/)
- Reward on the fence gym: [`skills/barrier-carry/reward.py`](../skills/barrier-carry/reward.py)
- Multi-stage gym: [`skills/five-block-shuttle/skill.yaml`](../skills/five-block-shuttle/skill.yaml)

Create a new folder without training:

```bash
python -m skills.registry create my-job --from barrier --summary "Pass = can on pad B, fence untouched."
```

## Output

The only score is the pull-request comment:

```markdown
## Train certificate — pass

- skill: `barrier`
- gym: `barrier`
- policy: `scripted`
- success: 1.0 over 50 episodes
- mean distance cm: 0.68
- checkpoint sha256: `n/a`
- git sha: `abc123`
- snyk: `passed`
- gateway: `ok` runner `gym-runner`

Merge bar: Snyk passed, the AI gateway admitted a gym runner, and the eval is at least 0.8 over 50 episodes. Gateway: `ok`.
```

`pass` → merge. `fail` → change skill files, wait for quota if you already succeeded this week, comment `/train` once.

While the job runs you may also see:

| Comment | Meaning |
| --- | --- |
| Train request received | Checks started |
| Waiting for a gym runner | No free runner yet; wait |
| Gym runner admitted | The 50-episode exam started (PPO first only if you sent `reward.py`) |
| Train already running | Extra `/train` ignored |
| Train refused | Diff or quota; fix, then `/train` once |
| Train wait ended | No runner in time; try later |

Motion on the landing page is the same tasks: [barrier-carry.gif](images/barrier-carry.gif), [five-block-shuttle.gif](images/five-block-shuttle.gif).
