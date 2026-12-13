# Robo ARM(s) Gym

Want the robot hackathon? Read [HACKATHON.md](HACKATHON.md), then [join](https://robo-hack.fimpo.net/join.html) and [see the quests](https://robo-hack.fimpo.net/quests.html).

You run a desk-arm gym on your laptop, open a skill pull request, comment `/train` once, and get a pass/fail on GitHub. You never get a shell.

<p align="center">
  <a href="videos/twin/barrier-carry.mp4">
    <img src="docs/images/barrier-carry.gif" width="48%" alt="Can over the fence">
  </a>
  <a href="videos/twin/five-block-shuttle.mp4">
    <img src="docs/images/five-block-shuttle.gif" width="48%" alt="Five cubes on the table">
  </a>
</p>

Left: can over a fence. Right: five blocks. Click for mp4.

## What you need to know

- **The score is 50 exam episodes**, not training. Pass = **50/50**, goal **2 cm**, jaw **shut in the air** then **open on the pad**. A `reward.py` PR must run PPO (50k steps) and leave a zip in `policies/<skill>/`.
- **`/train` is one comment.** If the job is waiting, leave it.
- **Your PR may contain only** `skills/<name>/skill.yaml`, optional `reward.py`, or `policies/<name>/*.zip`.
- **Pick a gym:**

| You want | Gym | You need to know |
| --- | --- | --- |
| Can over a fence | `barrier` | Scripted exam already passes. PPO from scratch does not (can never moves). |
| Block, no fence | `place` | Scripted exam already passes. |
| Several cubes | `five-blocks` | Scripted teacher; certify a BC zip (50k from scratch will not). |
| Touch a point | `reach` | Not certified (26/50). |
| Dual-arm model | `aloha-reach` | Left arm only. |

| You send | What happens on `/train` |
| --- | --- |
| `skill.yaml` only | Scripted **exam**, 50 episodes |
| yaml + `reward.py` | PPO **50k steps**, then the exam, then `policies/<skill>/*.zip`. Does not pass `barrier` from scratch |
| `*.zip` | Exam that zip, 50 episodes |

Copy-paste: [docs/examples.md](docs/examples.md). Full page: [docs/GUIDE.md](docs/GUIDE.md).

## How you get there

1. On your laptop (CPU, including a Mac):

```bash
pip install -e .
python -m twin eval --skill barrier --policy scripted --episodes 8
```

That is practice. It is not the certificate.

2. Open a pull request with only the files in the table above. One skill.
3. Comment `/train` once.
4. Wait for **Train certificate — pass** or **fail**. That comment is the exam (counts + clip). `pass` → merge. `fail` → change those files, `/train` later.

<p align="center">
  <img src="docs/images/so101-arm.jpg" width="24%" alt="SO-101">
  <img src="docs/images/so101-barrier.jpg" width="24%" alt="Fence">
  <img src="docs/images/aloha-arms.jpg" width="24%" alt="AlohaMini2">
  <img src="docs/images/aloha-reach.jpg" width="24%" alt="Left-arm reach">
</p>

Rules: [CONTRIBUTING.md](CONTRIBUTING.md). Gate: [GOVERNANCE.md](GOVERNANCE.md).

SO-101: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) `a758567`, Apache-2.0. AlohaMini2: [liyiteng/AlohaMini](https://github.com/liyiteng/AlohaMini) `17c6a98`, Apache-2.0. See `NOTICE`.
