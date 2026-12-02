# Robo ARM(s) Gym

You came here to run a desk-arm gym, add a skill, and get a **pass/fail certificate** on GitHub. You never get a shell.

| I want to… | Open |
| --- | --- |
| Understand the whole path | [End-to-end](#end-to-end-flow) |
| See what gyms exist and pick one | [What's available](#whats-available) |
| Know which files to send | [How to choose](#how-to-choose) |
| Know the merge bar | [What is expected](#what-is-expected) |
| Copy a working file | [examples](docs/examples.md) |
| See the certificate | [Output](#output) |
| Read the full guide | [docs/GUIDE.md](docs/GUIDE.md) |

<p align="center">
  <a href="videos/twin/barrier-carry.mp4">
    <img src="docs/images/barrier-carry.gif" width="48%" alt="Can over the fence">
  </a>
  <a href="videos/twin/five-block-shuttle.mp4">
    <img src="docs/images/five-block-shuttle.gif" width="48%" alt="Five cubes on the table">
  </a>
</p>

Left: barrier (can over a fence). Right: five blocks. Click for mp4.

## End-to-end flow

```mermaid
flowchart TD
  pick[Pick a gym] --> laptop[Run on your laptop]
  laptop --> pr[PR: skill files only]
  pr --> train["Comment /train once"]
  train --> gate[Snyk + quota + AI gateway]
  gate --> exam[Exam: 50 episodes]
  exam --> cert[Certificate on the PR]
  cert -->|pass| merge[Merge]
  cert -->|fail| fix[Change the skill, /train later]
```

**50 episodes is the exam, not the training.** `/train` always scores 50 episodes. Extra PPO only runs if you sent `reward.py`, and from-scratch PPO does **not** pass `barrier` (the cube never moves). Scripted `barrier` / `place` already pass the exam. Do not comment `/train` again while a job is waiting.

## What's available

SO-101 is the six-joint desk arm. AlohaMini2 is the dual-arm robot (left arm only in the gym that runs today).

| Gym | Pass means | Start here if… |
| --- | --- | --- |
| `barrier` | Can on pad B, jaw open, fence not touched | You want the flagship task |
| `place` | Block on pad B, jaw open | Pick-and-place, no fence |
| `five-blocks` | Your stage list completes | Multi-step table task |
| `reach` | End-effector within 2 cm | Short-horizon PPO (not certified yet) |
| `aloha-reach` | Left wrist within 2 cm | Dual-arm model |

| Skill in this repo | Gym | Today |
| --- | --- | --- |
| `barrier` | `barrier` | Scripted 50/50 |
| `barrier-carry` | `barrier` | Fence skill with a closed-jaw reward |
| `place` | `place` | Scripted 50/50 |
| `five-block-shuttle` | `five-blocks` | Gym only |
| `five-block-stack` | `five-blocks` | Gym only |
| `reach` | `reach` | 26/50, not certified |
| `aloha-reach` | `aloha-reach` | Gym only |

<p align="center">
  <img src="docs/images/so101-arm.jpg" width="24%" alt="SO-101">
  <img src="docs/images/so101-barrier.jpg" width="24%" alt="Fence">
  <img src="docs/images/aloha-arms.jpg" width="24%" alt="AlohaMini2">
  <img src="docs/images/aloha-reach.jpg" width="24%" alt="Left-arm reach">
</p>

## How to choose

One skill per pull request.

| Files in the PR | `/train` runs | Pick when |
| --- | --- | --- |
| `skills/<name>/skill.yaml` only | Scripted exam, 50 episodes | Gym has a teacher (`barrier`, `place`, `aloha-reach`) |
| yaml + `reward.py` | PPO, **then** the 50-episode exam | Reward shaping. Does not pass `barrier` from scratch |
| `policies/<name>/*.zip` | Eval that zip, 50 episodes | You already have weights |

`barrier` at 50k PPO from scratch does not pick. `five-blocks` at 50k does not certify (horizon 1800). Details: [docs/GUIDE.md](docs/GUIDE.md).

## What is expected

Laptop (CPU, including a Mac) — this is not the certificate:

```bash
pip install -e .
python -m twin eval --skill barrier --policy scripted --episodes 8
```

Pull request:

- Only `skills/<name>/skill.yaml`, optional `reward.py`, or `policies/<name>/*.zip`
- Comment `/train` **once**
- Pass = Snyk ok, gym runner admitted, **≥ 80% over 50 episodes**

Copy-paste: [docs/examples.md](docs/examples.md). PR template is the same checklist.

## Output

The score is this comment, nothing else:

```markdown
## Train certificate — pass

- skill: `barrier`
- gym: `barrier`
- policy: `scripted`
- success: 1.0 over 50 episodes
- snyk: `passed`
- gateway: `ok` runner `gym-runner`
```

`pass` → merge. `fail` → change skill files and `/train` later.

While it runs: **received** → maybe **waiting** → **admitted** → **certificate**.

## Docs

| Page | Use it for |
| --- | --- |
| [docs/GUIDE.md](docs/GUIDE.md) | Full path: available, choose, expected, examples, output |
| [docs/examples.md](docs/examples.md) | Copy-paste manifests and reward |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Rules |
| [GOVERNANCE.md](GOVERNANCE.md) | Certificate JSON and the gate |

SO-101 meshes: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) `a758567`, Apache-2.0. AlohaMini2: [liyiteng/AlohaMini](https://github.com/liyiteng/AlohaMini) `17c6a98`, Apache-2.0. See `NOTICE`.
