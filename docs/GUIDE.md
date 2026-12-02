# End-to-end guide

You need two things: **what to know** (gym, files, exam), then **how to get there** (laptop → PR → `/train` → certificate). You never get a shell.

Copy files: [examples.md](examples.md). Rules: [CONTRIBUTING.md](../CONTRIBUTING.md). Gate: [GOVERNANCE.md](../GOVERNANCE.md).

## What you need to know

**50 episodes is the exam, not training.** Pass = **50/50**. PPO runs only if the PR has `reward.py`. That path did **not** pass `barrier` from scratch (the can never moved). Scripted `barrier` and `place` already pass. Jaw must be **shut in the air** and **open on the pad**.

### What's available

Two robots. Five gyms. Skills are folders under `skills/`.

| Gym | Robot | Scene | Pass means | Pick this if you want… |
| --- | --- | --- | --- | --- |
| `barrier` | SO-101 | Can, fence, two pads | Can on pad B, jaw shut in the air then open on the pad, fence not touched | The flagship task |
| `place` | SO-101 | Block, two pads, no fence | Block on pad B, jaw shut in the air then open on the pad | Pick-and-place without a fence |
| `five-blocks` | SO-101 | Five cubes, five pads | Your `success.stages` all complete | A multi-step table task |
| `reach` | SO-101 | End-effector to a 3D point | Within 2 cm | A short-horizon PPO experiment |
| `aloha-reach` | AlohaMini2 | Left arm to a marker | Left wrist within 2 cm | The dual-arm model (left arm only) |

| Skill | Gym | You need to know |
| --- | --- | --- |
| [`barrier`](../skills/barrier/skill.yaml) | `barrier` | Scripted exam 50/50. Clip: [barrier-carry.mp4](../videos/twin/barrier-carry.mp4) |
| [`barrier-carry`](../skills/barrier-carry/skill.yaml) | `barrier` | Same scene; jaw stays closed until past the fence |
| [`place`](../skills/place/skill.yaml) | `place` | Scripted exam 50/50 |
| [`five-block-shuttle`](../skills/five-block-shuttle/skill.yaml) | `five-blocks` | Scripted teacher. Zip exam after BC. Clip: [five-block-shuttle.mp4](../videos/twin/five-block-shuttle.mp4) |
| [`five-block-stack`](../skills/five-block-stack/skill.yaml) | `five-blocks` | Scripted teacher. Zip exam after BC. |
| [`reach`](../skills/reach/skill.yaml) | `reach` | Not certified (26/50) |
| [`aloha-reach`](../skills/aloha-reach/skill.yaml) | `aloha-reach` | Gym only |

### How to choose files

| You send | `/train` does | Pick when |
| --- | --- | --- |
| Only `skills/<name>/skill.yaml` | Scripted **exam**, 50 episodes | Gym has a teacher (`barrier`, `place`, `aloha-reach`) |
| `skill.yaml` **and** `reward.py` | PPO, **then** the exam | You add terms to `default`. Will not pass `barrier` from scratch |
| `policies/<name>/*.zip` | Exam that zip | You already have weights |

One skill per PR. Do not mix a zip and a `reward.py`. Set `gym:` when the folder name is not a gym (`barrier-carry` needs `gym: barrier`).

| Gym | Horizon | 50k PPO from scratch |
| --- | --- | --- |
| `reach` | 300 | Can learn; not certified yet |
| `place` | short | Scripted already passes |
| `barrier` | 600 | Does not learn pick |
| `five-blocks` | 1800 | From scratch: no. Teacher + BC: yes |
| `aloha-reach` | short | Scripted left-arm reach |

### Target metrics (the bar)

Every `/train` exam (this is the score):

| Metric | Target |
| --- | --- |
| Episodes | **50** |
| Success rate | **50/50** (`1.0`). One fail is a fail. |
| Goal distance | **2 cm** (`0.02 m`) |
| Snyk | passed |
| Gym runner | admitted |
| PPO (`reward.py` PRs) | **BC of the teacher, then short PPO**. Skip is a fail. |
| Policy zip | `policies/<skill>/*.zip` on GitHub |

One successful episode:

| Gym | Success | Fail if |
| --- | --- | --- |
| `barrier` | Can within 2 cm of pad B, on the table, jaw shut in the air then open on the pad, 600 steps | Fence contact, can off table, jaw open in the air |
| `place` | Block within 2 cm of pad B, on the table, jaw shut in the air then open on the pad, 600 steps | Jaw open in the air, horizon |
| `reach` | End-effector within 2 cm, 300 steps | Horizon |
| `aloha-reach` | Left wrist within 2 cm | Horizon |
| `five-blocks` | Every `success.stages` row, 1800 steps | Horizon |

Mean distance, **path length (m)**, and **steps** are reported, not a gate. Shorter path/steps is more efficient. Barrier and five-block PPO zips are residual (scripted teacher + 0.1 × net); load them the same way on the arm.

### What is expected (the PR)

- Diff is only those skill files. No `twin/` or `.github/` in the same PR.
- `reward.py` is `def reward(obs, action, info, default) -> float` and **adds to** `default`.
- `/train` **once**. One successful job per GitHub user per week (`marek-ne` and `cdevr` unlimited).
- Busy runner is not a fail. The job waits.

### Output

The only score is this comment. It has the full exam numbers and a GIF posted on GitHub:

```markdown
## Train certificate — pass

### Exam (this is the score)

- kind: 50-episode scripted exam
- result: **50/50** succeeded (`1.0`)
- pass bar: **50/50**
- mean distance: `1.2` cm

### Exam clip

![exam](https://raw.githubusercontent.com/marek-ne/Robo-ARMs-Gym/exam/pr-N/videos/exam/barrier-RUN.gif)
```

`pass` → merge. `fail` → change skill files, `/train` later.

| Comment | You do |
| --- | --- |
| Train request received | Nothing. Checks started. |
| Waiting for a gym runner | Wait. Do not re-comment. |
| Gym runner admitted | Wait. Exam started. |
| Train already running | Ignore the extra `/train`. |
| Train refused | Fix the diff or quota, then `/train` once. |
| Train wait ended | Comment `/train` later. |
| Train certificate — pass/fail | Merge or change files. |

## How you get there

1. Laptop (not the certificate):

```bash
pip install -e .
python -m twin eval --skill barrier --policy scripted --episodes 8
```

2. Copy a file from [examples.md](examples.md), or:

```bash
python -m skills.registry create my-job --from barrier --summary "Pass = can on pad B, fence untouched."
```

Worked trees: [`skills/barrier/`](../skills/barrier/), [`skills/barrier-carry/reward.py`](../skills/barrier-carry/reward.py), [`skills/five-block-shuttle/skill.yaml`](../skills/five-block-shuttle/skill.yaml).

3. Open a PR with only those files. Comment `/train` once.
4. Read the certificate comment. That is the exam, including the clip.
