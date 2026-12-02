#!/usr/bin/env bash
# Run a guarded train or eval in a pull-request checkout.
# The gate code is imported from the trusted tree. Secrets must already be unset.
set -euo pipefail

if [[ $# -ne 9 ]]; then
  echo "usage: run_job.sh TRUSTED PR MODE GYM SKILL MODEL SNYK_JSON GATEWAY_JSON OUT_JSON" >&2
  exit 2
fi

TRUSTED="$1"
PR="$2"
MODE="$3"
GYM="$4"
SKILL="$5"
MODEL="$6"
SNYK="$7"
GATEWAY="$8"
OUT="$9"

cd "$PR"
export PYTHONPATH="$PR"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
unset AI_GATEWAY_KEY AI_GATEWAY_BASE_URL SNYK_TOKEN GITHUB_TOKEN GH_TOKEN || true

# The GPU node has python3 and no python on PATH. Keep the install out of the OS Python.
VENV="${ROBOARM_VENV:-$HOME/.cache/robo-arm-gym-venv}"
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

python -m pip install -e "$PR" >/tmp/roboarm-pip.log

CKPT=""
POLICY="scripted"
rm -f /tmp/roboarm-train-meta.json /tmp/roboarm-exam.json /tmp/roboarm-exam.gif /tmp/roboarm-exam.mp4 /tmp/roboarm-policy.zip
if [[ "$MODE" == "train" ]]; then
  STEPS=8192
  BC_STEPS=25000
  python -m twin train --skill "$SKILL" --steps "$STEPS" --bc-steps "$BC_STEPS" --no-catalog
  CKPT=$(python - <<'PY'
import json
from pathlib import Path
runs = sorted(Path(".cache/twin-runs").glob("*/*/run.json"), key=lambda path: path.stat().st_mtime)
if not runs:
    raise SystemExit("no run.json written")
doc = json.loads(runs[-1].read_text())
Path("/tmp/roboarm-train-meta.json").write_text(json.dumps({
    "skipped_ppo": bool(doc.get("skipped_ppo")),
    "timesteps": doc.get("timesteps"),
    "bc_success_rate": doc.get("bc_success_rate"),
    "checkpoint": doc.get("checkpoint"),
}) + "\n")
print(doc["checkpoint"])
PY
  )
  POLICY="ppo"
elif [[ "$MODE" == "eval-zip" ]]; then
  CKPT="$MODEL"
  POLICY="ppo"
fi

if [[ -n "$CKPT" ]]; then
  python -m twin eval --skill "$SKILL" --policy "$POLICY" --model "$CKPT" --episodes 50 > /tmp/roboarm-eval.json
else
  python -m twin eval --skill "$SKILL" --policy scripted --episodes 50 > /tmp/roboarm-eval.json
fi

# One episode for the GitHub comment. Failure here must not drop the exam score.
set +e
python "$TRUSTED/twin/exam_clip.py" \
  --skill "$SKILL" --policy "$POLICY" --model "${CKPT:-}" \
  --out /tmp/roboarm-exam
set -e

PYTHONPATH="$TRUSTED" python - "$SKILL" "$GYM" "$POLICY" "$CKPT" "$SNYK" "$GATEWAY" "$PR" "$OUT" "$MODE" <<'PY'
import json
import sys
from pathlib import Path

from governance.certificate import (
    build_certificate,
    install_policy_zip,
    render_comment,
    stamp_manifest,
)

skill, gym, policy, ckpt, snyk_path, gateway_path, repo, out, mode = sys.argv[1:10]
repo_path = Path(repo)
if mode == "train" and ckpt and Path(ckpt).is_file():
    dest = install_policy_zip(repo_path, skill, Path(ckpt))
    ckpt = str(dest)
    Path("/tmp/roboarm-policy.zip").write_bytes(dest.read_bytes())
eval_doc = json.loads(Path("/tmp/roboarm-eval.json").read_text(encoding="utf-8"))
meta = {}
meta_path = Path("/tmp/roboarm-train-meta.json")
if meta_path.is_file():
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
clip = {}
clip_path = Path("/tmp/roboarm-exam.json")
if clip_path.is_file():
    clip = json.loads(clip_path.read_text(encoding="utf-8"))
n_ep = int(eval_doc["n_episodes"])
n_success = eval_doc.get("n_success")
if n_success is None:
    n_success = int(round(float(eval_doc["success_rate"]) * n_ep))
certificate = build_certificate(
    skill=skill,
    gym=gym,
    success_rate=float(eval_doc["success_rate"]),
    n_episodes=n_ep,
    n_success=int(n_success),
    mean_distance_cm=eval_doc.get("mean_distance_cm"),
    mean_path_length_m=eval_doc.get("mean_path_length_m"),
    mean_cube_path_length_m=eval_doc.get("mean_cube_path_length_m"),
    mean_steps=eval_doc.get("mean_steps"),
    checkpoint=ckpt or None,
    snyk=json.loads(Path(snyk_path).read_text(encoding="utf-8")),
    gateway=json.loads(Path(gateway_path).read_text(encoding="utf-8")),
    repo=repo_path,
    policy=policy,
    mode=mode,
    skipped_ppo=bool(meta.get("skipped_ppo")),
    timesteps=meta.get("timesteps"),
    bc_success_rate=meta.get("bc_success_rate"),
    clip_ok=bool(clip.get("ok")) if clip else None,
    clip_success=clip.get("success") if clip else None,
    clip_error=str(clip.get("error") or ""),
)
dest = Path(out)
dest.write_text(json.dumps(certificate, indent=2) + "\n", encoding="utf-8")
dest.with_suffix(".md").write_text(render_comment(certificate), encoding="utf-8")
stamp_manifest(repo_path, certificate)
print(json.dumps({"passed": certificate["passed"]}))
PY
