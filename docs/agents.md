# Agents

Two small agents run the train workflow. They do not give you a shell on the gym.

## GitHub agent

`python -m governance.github_agent`

Posts the public comments on a pull request: received, waiting, admitted, duplicate, refused, timeout. Wording is fixed. It will not print host names or device inventory.

Triggered by `/train` or the `train-on-node` label. One train workflow per pull request at a time; a second `/train` waits in line or is ignored as a duplicate.

## Node agent

`python -m governance.node_agent`

Runs on a gym runner. Serves an OpenAI-style `/v1/chat/completions` so the **AI gateway** can admit or wait:

- `ready` (HTTP 200) — this runner can take a job
- `busy` (HTTP 503) — GitHub keeps polling until it is free or the wait budget ends

Operators on the runner (not on GitHub) may set:

- `ROBOARM_GPU_RESERVE_CMD` — run once when a job needs the card
- `ROBOARM_GPU_RELEASE_CMD` — run after the certificate
- `ROBOARM_LEASE` — lease file path

```bash
python -m governance.node_agent status
python -m governance.node_agent serve
python -m governance.node_agent reserve --run-id local
python -m governance.node_agent release
```

The public receipt always names the worker `gym-runner`. Capacity is controlled through the gateway probe, not by asking contributors to pick a machine.
