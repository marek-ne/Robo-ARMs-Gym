"""Certificate that ties an eval to a Snyk result and a gateway receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from governance.messages import certificate_footer
from governance.metrics import EXAM_EPISODES, MIN_SUCCESS_RATE, target_lines
from governance.public import WORKER, public_reason, publicize_receipt, scrub
from governance.redact import public_mapping

MIN_RATE = MIN_SUCCESS_RATE
MIN_EPISODES = EXAM_EPISODES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def git_sha(repo: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def gate_passes(
    *,
    success_rate: float,
    n_episodes: int,
    snyk: dict[str, Any] | None,
    gateway: dict[str, Any] | None,
    min_rate: float = MIN_RATE,
    min_episodes: int = MIN_EPISODES,
    mode: str | None = None,
    skipped_ppo: bool = False,
    timesteps: int | None = None,
    checkpoint: str | None = None,
) -> bool:
    if not isinstance(snyk, dict) or snyk.get("status") != "passed":
        return False
    if not isinstance(gateway, dict) or not gateway.get("admitted"):
        return False
    if n_episodes < min_episodes:
        return False
    if success_rate < min_rate:
        return False
    if mode == "train":
        if skipped_ppo:
            return False
        if not timesteps:
            return False
        if not checkpoint or not Path(checkpoint).is_file():
            return False
    return True


def install_policy_zip(repo: Path, skill: str, src: Path) -> Path:
    """Copy a trained zip into policies/<skill>/ so GitHub can store it."""
    dest_dir = repo / "policies" / skill
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    shutil.copy2(src, dest)
    return dest


def public_checkpoint_uri(repo: Path, checkpoint: str | Path) -> str:
    path = Path(checkpoint)
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_certificate(
    *,
    skill: str,
    gym: str,
    success_rate: float,
    n_episodes: int,
    mean_distance_cm: float | None,
    checkpoint: str | None,
    snyk: dict[str, Any] | None,
    gateway: dict[str, Any] | None,
    repo: Path,
    policy: str,
    min_rate: float = MIN_RATE,
    min_episodes: int = MIN_EPISODES,
    n_success: int | None = None,
    mode: str | None = None,
    skipped_ppo: bool | None = None,
    timesteps: int | None = None,
    bc_success_rate: float | None = None,
    clip_ok: bool | None = None,
    clip_success: bool | None = None,
    clip_error: str | None = None,
    mean_path_length_m: float | None = None,
    mean_cube_path_length_m: float | None = None,
    mean_steps: float | None = None,
) -> dict[str, Any]:
    snyk_public = public_mapping(snyk)
    gateway_public = publicize_receipt(gateway) if isinstance(gateway, dict) else public_mapping(gateway)
    digest = ""
    if checkpoint:
        path = Path(checkpoint)
        if path.is_file():
            digest = sha256_file(path)
    passed = gate_passes(
        success_rate=success_rate,
        n_episodes=n_episodes,
        snyk=snyk_public,
        gateway=gateway_public,
        min_rate=min_rate,
        min_episodes=min_episodes,
        mode=mode,
        skipped_ppo=bool(skipped_ppo),
        timesteps=timesteps,
        checkpoint=checkpoint,
    )
    if n_success is None and n_episodes:
        n_success = int(round(float(success_rate) * int(n_episodes)))
    policy_uri = ""
    if checkpoint:
        policy_uri = public_checkpoint_uri(repo, checkpoint)
    return {
        "skill": skill,
        "gym": gym,
        "policy": policy,
        "mode": mode or "",
        "success_rate": success_rate,
        "n_episodes": n_episodes,
        "n_success": n_success,
        "mean_distance_cm": mean_distance_cm,
        "mean_path_length_m": mean_path_length_m,
        "mean_cube_path_length_m": mean_cube_path_length_m,
        "mean_steps": mean_steps,
        "skipped_ppo": bool(skipped_ppo),
        "timesteps": timesteps,
        "bc_success_rate": bc_success_rate,
        "clip_ok": clip_ok,
        "clip_success": clip_success,
        "clip_error": clip_error or "",
        "checkpoint": checkpoint,
        "policy_uri": policy_uri,
        "checkpoint_sha256": digest,
        "git_sha": git_sha(repo),
        "snyk": snyk_public,
        "gateway": gateway_public,
        "min_success_rate": min_rate,
        "min_episodes": min_episodes,
        "passed": passed,
    }


def _exam_kind(certificate: dict[str, Any]) -> str:
    mode = str(certificate.get("mode") or "")
    if certificate.get("skipped_ppo"):
        return "50-episode exam after a residual teacher check (PPO was not run)"
    if mode == "train":
        return "50-episode exam after PPO"
    if mode == "eval-zip":
        return "50-episode exam of the zip in this PR"
    return "50-episode scripted exam"


def render_comment(certificate: dict[str, Any]) -> str:
    """Pull-request comment. Receipts are already redacted."""
    passed = "pass" if certificate.get("passed") else "fail"
    gateway = certificate.get("gateway") or {}
    snyk = certificate.get("snyk") or {}
    n_ep = certificate.get("n_episodes")
    n_ok = certificate.get("n_success")
    rate = certificate.get("success_rate")
    waited = gateway.get("waited_s")
    clip_line = "Exam clip: publishing next (GIF on this comment)."
    if certificate.get("clip_ok") is False:
        err = certificate.get("clip_error") or "record failed"
        clip_line = f"Exam clip: not recorded (`{err}`)."
    elif certificate.get("clip_ok"):
        tag = "PASS" if certificate.get("clip_success") else "FAIL"
        clip_line = f"Exam clip: one episode recorded ({tag}). GIF is on GitHub below."
    training = []
    if certificate.get("skipped_ppo"):
        training = [
            "- training: **PPO was not run.** A residual teacher already scored "
            f"≥ 0.85 on a 12-episode check (rate `{certificate.get('bc_success_rate')}`). "
            "Do not read this as a learned policy.",
        ]
    elif certificate.get("mode") == "train":
        training = [
            f"- training: BC then PPO `{certificate.get('timesteps')}` steps, then the exam"
        ]
    elif certificate.get("mode") == "eval-zip":
        training = ["- training: none (zip exam only)"]
    else:
        training = ["- training: none (scripted exam)"]
    uri = certificate.get("policy_uri") or ""
    if uri:
        training.append(f"- policy zip: `{uri}`")
    lines = [
        f"## Train certificate — {passed}",
        "",
        *target_lines(gym=str(certificate.get("gym") or ""), mode=str(certificate.get("mode") or "")),
        "",
        "### Exam (this is the score)",
        "",
        f"- kind: {_exam_kind(certificate)}",
        f"- result: **{n_ok}/{n_ep}** succeeded (`{rate}`)",
        f"- pass bar: ≥ `{certificate.get('min_success_rate')}` over `{certificate.get('min_episodes')}` episodes",
        f"- mean distance: `{certificate.get('mean_distance_cm')}` cm (reported; not a gate)",
        f"- mean path (end-effector): `{certificate.get('mean_path_length_m')}` m (reported; not a gate)",
        f"- mean path (can/block): `{certificate.get('mean_cube_path_length_m')}` m (reported; not a gate)",
        f"- mean steps: `{certificate.get('mean_steps')}` (reported; not a gate; shorter is more efficient)",
        f"- {clip_line}",
        "",
        "### Skill",
        "",
        f"- skill: `{certificate.get('skill')}`",
        f"- gym: `{certificate.get('gym')}`",
        f"- policy: `{certificate.get('policy')}`",
        *training,
        f"- checkpoint sha256: `{certificate.get('checkpoint_sha256') or 'n/a'}`",
        f"- git sha: `{certificate.get('git_sha') or 'n/a'}`",
        "",
        "### Gate",
        "",
        f"- snyk: `{snyk.get('status')}`",
        f"- gateway: `{public_reason(gateway.get('reason'))}` runner `{gateway.get('worker') or WORKER}`",
        f"- waited: `{waited if waited is not None else 0}` s",
        "",
        certificate_footer(certificate),
    ]
    return scrub("\n".join(lines) + "\n")


def stamp_manifest(repo: Path, certificate: dict[str, Any], *, version: str | None = None) -> dict[str, Any] | None:
    """Write eval_id and checkpoint_uri when the gate passed. Returns the manifest or None."""
    if not certificate.get("passed"):
        return None
    import sys

    import yaml

    root = str(repo)
    if root not in sys.path:
        sys.path.insert(0, root)
    from skills.registry import write_certificate

    skill = str(certificate["skill"])
    manifest_path = repo / "skills" / skill / "skill.yaml"
    current = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    pinned = version or str(current.get("version") or "0.1.0")
    eval_id = f"eval-{certificate.get('git_sha') or 'local'}-{skill}"
    checkpoint = certificate.get("policy_uri") or certificate.get("checkpoint") or f"twin:{certificate.get('policy')}"
    return write_certificate(
        skill,
        pinned,
        eval_id=eval_id,
        checkpoint_uri=str(checkpoint),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a train certificate JSON")
    parser.add_argument("--skill", required=True)
    parser.add_argument("--gym", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--success-rate", type=float, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--mean-distance-cm", type=float, default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--snyk", required=True, help="Snyk receipt JSON file")
    parser.add_argument("--gateway", required=True, help="Gateway receipt JSON file")
    parser.add_argument("--repo", default=".")
    parser.add_argument("--out", required=True)
    parser.add_argument("--comment", help="Also write the pull-request comment markdown")
    parser.add_argument("--stamp", action="store_true", help="Update skill.yaml when the gate passes")
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve()
    snyk = json.loads(Path(args.snyk).read_text(encoding="utf-8"))
    gateway = json.loads(Path(args.gateway).read_text(encoding="utf-8"))
    certificate = build_certificate(
        skill=args.skill,
        gym=args.gym,
        success_rate=args.success_rate,
        n_episodes=args.episodes,
        mean_distance_cm=args.mean_distance_cm,
        checkpoint=args.checkpoint,
        snyk=snyk,
        gateway=gateway,
        repo=repo,
        policy=args.policy,
    )
    dest = Path(args.out)
    dest.write_text(json.dumps(certificate, indent=2) + "\n", encoding="utf-8")
    if args.comment:
        Path(args.comment).write_text(render_comment(certificate), encoding="utf-8")
    if args.stamp:
        stamp_manifest(repo, certificate)
    print(json.dumps({"passed": certificate["passed"], "out": str(dest)}))
    return 0 if certificate["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
