# Contributing

The path is [docs/GUIDE.md](docs/GUIDE.md). Copy files from [docs/examples.md](docs/examples.md).

## Laptop

```bash
pip install -e .
python -m unittest tests.test_governance tests.test_skills_registry
python -m twin eval --skill barrier --policy scripted --episodes 8
```

That is not the certificate. The certificate is the `/train` comment on GitHub: exam counts plus a clip.

## Pull request that can train

One skill. Diff may contain only:

| File | `/train` does |
| --- | --- |
| `skills/<name>/skill.yaml` | Scripted eval, 50 episodes |
| `skills/<name>/reward.py` | PPO 50k steps, 50-episode exam, zip in `policies/<name>/` |
| `policies/<name>/*.zip` | Eval that zip |

`reward.py`: `reward(obs, action, info, default) -> float`, **add to** `default`.

Comment `/train` **once**. Author or collaborator. One successful job per GitHub user per week (`marek-ne` and `cdevr` have no cap; `HACKATHON_ACTORS` in `governance/quota.py` have no cap through `HACKATHON_UNTIL`).

## Refused

- Any other path, or `twin/` / `.github/` in the same PR
- Snyk fail on the train job
- Cloud model on the gateway probe
- Success under 50/50 or fewer than 50 episodes

Busy runner: not refused. The job waits.
