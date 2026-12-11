# Governance

How to contribute: [docs/GUIDE.md](docs/GUIDE.md). This page is the referee only. No shell.

```
pull request
  -> GitHub agent acks /train (one job per pull request)
  -> diff is only a skill manifest, a reward, or a policy zip
  -> Snyk Open Source passes
  -> one successful job for this GitHub user in the last 7 days (`marek-ne` and `cdevr` unlimited; `HACKATHON_ACTORS` in `governance/quota.py` unlimited through `HACKATHON_UNTIL`)
  -> AI gateway admits a gym runner (waits if busy)
  -> twin train (PPO, 50k steps; skip is a fail) or eval
  -> twin eval, 50/50, 2 cm, jaw shut in the air then open on the pad
  -> policy zip in policies/<skill>/ when PPO ran
  -> one exam episode recorded (GIF on GitHub)
  -> node agent releases the runner
  -> certificate comment on the pull request (metrics + exam + clip + zip)
```

Merge when the certificate says `passed`. That means Snyk passed, the gateway receipt says `admitted`, and the exam is **50/50**. The same comment posts the exam GIF on GitHub (`exam/pr-<n>`).

## What a certificate looks like

```json
{
  "skill": "barrier",
  "gym": "barrier",
  "policy": "scripted",
  "success_rate": 1.0,
  "n_episodes": 50,
  "snyk": {"status": "passed", "project": "robo-arm-gym", "commit": "abc123"},
  "gateway": {
    "admitted": true,
    "reason": "ok",
    "model": "gym-probe",
    "worker": "gym-runner",
    "request_id": "req-example",
    "route": "ai-gateway"
  },
  "passed": true
}
```

The virtual key, the Snyk token, and the gateway admin key are not in that file. `governance/redact.py` drops fields whose names contain `key`, `token`, `secret`, `password`, `authorization`, or `credential`. Host names and device stats are stripped by `governance/public.py`.

## Gateway

Calls go to `https://ai-gateway.fimpo.net/v1` unless `AI_GATEWAY_BASE_URL` is set on the runner. The probe alias is `robo-arm-gpu-probe`. That alias has no cloud fallback. A cloud-model reply is a refusal, not a confirmation that a gym runner is up.

If the gateway says the runner is busy, the train job **waits** and retries. Contributors do not choose a machine. See [docs/agents.md](docs/agents.md).

## Snyk

Every pull request runs `.github/workflows/snyk.yml`. Forks without a Snyk token skip that check; `/train` still runs Snyk with repository secrets and uploads the receipt.

## Runner

The train job is `runs-on: [self-hosted, robo-arm]`. Install it with `governance/install-runner.sh`. The admit step is the only step that sees `AI_GATEWAY_KEY`. Training runs with that variable unset. After the job, the node agent releases the runner.

A pull request that edits `twin/train.py` or `.github/workflows/` cannot start a gym-runner job in the same diff. The guard that checks the diff is the copy on the default branch, not the copy in the pull request.
