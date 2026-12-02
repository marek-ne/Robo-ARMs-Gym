# Robo ARM(s) Gym

Train a desk arm in MuJoCo. Open a pull request. Comment `/train`. You get a pass/fail certificate. You never get a shell.

<p align="center">
  <a href="videos/twin/barrier-carry.mp4">
    <img src="docs/images/barrier-carry.gif" width="48%" alt="Can over the fence">
  </a>
  <a href="videos/twin/five-block-shuttle.mp4">
    <img src="docs/images/five-block-shuttle.gif" width="48%" alt="Five cubes on the table">
  </a>
</p>

Click a clip for the mp4. Left is barrier (can over a fence). Right is five blocks.

## Do this

**1. Run it on your laptop** (CPU, including a Mac)

```bash
pip install -e .
python -m twin eval --skill barrier --policy scripted --episodes 8
```

**2. Add a skill** — only these files, one skill per pull request

- `skills/<name>/skill.yaml`
- `skills/<name>/reward.py` (optional)
- `policies/<name>/*.zip` (optional, not with a reward)

Copy a working file from [docs/examples.md](docs/examples.md).

**3. Comment `/train` once** on the pull request

**4. Merge only if the certificate comment says pass** — Snyk ok, gym runner admitted, ≥ 80% over 50 episodes

If a runner is busy, the job **waits** and comments. Do not comment `/train` again.

## What you will see on the pull request

1. **Train request received** — checks started
2. **Waiting for a gym runner** — only if every runner is busy; wait, do not re-comment
3. **Gym runner admitted** — train or eval started
4. **Train certificate — pass** or **fail** — this is the only score

## Skills in this repo

| Skill | Pass means | Today |
| --- | --- | --- |
| `barrier` | Can on pad B, jaw open, fence not touched | Scripted, 50/50 |
| `barrier-carry` | Same, jaw stays closed until past the fence | Certified on the fence teacher |
| `place` | Block on pad B, jaw open | Scripted, 50/50 |
| `five-block-shuttle` | Move block 0 across two pads | Gym only, not certified |
| `reach` | End-effector within 2 cm | Not certified (26/50) |
| `aloha-reach` | Left wrist within 2 cm | Gym only |

SO-101 is the six-joint arm. AlohaMini2 is the dual-arm robot; only the left arm moves in the gym that runs today.

<p align="center">
  <img src="docs/images/so101-arm.jpg" width="24%" alt="SO-101">
  <img src="docs/images/so101-barrier.jpg" width="24%" alt="Fence scene">
  <img src="docs/images/aloha-arms.jpg" width="24%" alt="AlohaMini2">
  <img src="docs/images/aloha-reach.jpg" width="24%" alt="Left arm reach">
</p>

## Rules in one line

Diff is a skill contract, not trainer code. `/train` is one job per GitHub user per week. A cloud model answering the probe is a fail. Busy runner is not a fail — it waits.

Full copies: [examples](docs/examples.md) · [contributing](CONTRIBUTING.md) · [governance](GOVERNANCE.md)

SO-101 meshes: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) `a758567`, Apache-2.0. AlohaMini2: [liyiteng/AlohaMini](https://github.com/liyiteng/AlohaMini) `17c6a98`, Apache-2.0. See `NOTICE`.
