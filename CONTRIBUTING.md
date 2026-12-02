# Contributing

Read [docs/examples.md](docs/examples.md) first. Copy a manifest from there.

## Local

```bash
pip install -e .
python -m unittest tests.test_governance tests.test_skills_registry
python -m twin eval --skill barrier --policy scripted --episodes 50
```

A Mac is enough for the MuJoCo twin. The certificate still comes from GitHub Actions.

## A pull request that can train

One skill per pull request. The diff may contain only:

| File | What the runner does |
| --- | --- |
| `skills/<name>/skill.yaml` | Scripted eval, 50 episodes |
| `skills/<name>/reward.py` | PPO, then 50 episodes |
| `policies/<name>/*.zip` | Eval that zip, no training |

`reward.py` must define `reward(obs, action, info, default) -> float` and **add to** `default` (the env reward). It is imported by the fixed trainer. It is not a script, and it does not see gateway credentials.

Set `gym: reach`, `gym: place`, `gym: barrier`, `gym: aloha-reach`, or `gym: five-blocks` when the skill name is not one of those.

Comment `/train` **once** on the pull request, or add the label `train-on-node`. The pull request author or a collaborator can spend the job. One successful job per GitHub user each week.

The AI gateway admits a gym runner. If none is free, the job waits and comments. You do not pick a machine.

## What will be refused

- Any other path in the diff
- A change to `twin/` or `.github/workflows/` in the same pull request
- Snyk failing on the train job
- A gateway reply from a cloud model (the probe has no cloud fallback)
- Success rate under 0.8, or fewer than 50 episodes

Busy runners are not a refusal. The job waits until one is free, or until the wait budget ends.

## Manifest

`skills/schema.json` is the contract. `python -m skills.registry create my-job --from barrier --summary "..."` copies a template and clears the certificate. That command does not train.
