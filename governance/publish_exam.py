"""Push the exam GIF/mp4 to GitHub and append links on the PR comment body."""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
from pathlib import Path


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True, env=env, capture_output=True, text=True)


def _git_env(work: Path, token: str) -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.pop("GIT_ASKPASS", None)
    askpass = work / ".askpass"
    askpass.write_text("#!/bin/sh\nprintf '%s\\n' \"$ROBOARM_GIT_PASS\"\n", encoding="utf-8")
    askpass.chmod(askpass.stat().st_mode | stat.S_IEXEC)
    env["GIT_ASKPASS"] = str(askpass)
    env["ROBOARM_GIT_PASS"] = token
    return env


def append_clip_markdown(comment_md: Path, urls: dict[str, str]) -> None:
    extra = ["", "## Exam clip", ""]
    if urls.get("gif"):
        extra.append(f"![exam]({urls['gif']})")
        extra.append("")
    if urls.get("mp4"):
        extra.append(f"[Download mp4]({urls['mp4']})")
        extra.append("")
    if urls.get("zip"):
        extra.append(f"[Policy zip]({urls['zip']})")
        extra.append("")
    if not urls:
        extra.append("Exam clip: not published.")
        extra.append("")
    body = comment_md.read_text(encoding="utf-8") if comment_md.is_file() else ""
    comment_md.write_text(body.rstrip() + "\n" + "\n".join(extra), encoding="utf-8")


def publish(
    *,
    repo: str,
    pr: str,
    skill: str,
    gif: Path | None,
    mp4: Path | None,
    zip_path: Path | None = None,
    comment_md: Path,
    run_id: str,
    token: str,
) -> dict[str, str]:
    urls: dict[str, str] = {}
    if not token or not repo:
        append_clip_markdown(comment_md, urls)
        return urls
    work = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / f"exam-publish-{pr}"
    if work.exists():
        import shutil

        shutil.rmtree(work)
    work.mkdir(parents=True)
    dest = work / "videos" / "exam"
    dest.mkdir(parents=True)
    policy_dir = work / "policies" / skill
    branch = f"exam/pr-{pr}"
    copied = False
    if gif and gif.is_file():
        target = dest / f"{skill}-{run_id}.gif"
        target.write_bytes(gif.read_bytes())
        copied = True
        urls["gif"] = f"https://raw.githubusercontent.com/{repo}/{branch}/videos/exam/{target.name}"
    if mp4 and mp4.is_file():
        target = dest / f"{skill}-{run_id}.mp4"
        target.write_bytes(mp4.read_bytes())
        copied = True
        urls["mp4"] = f"https://github.com/{repo}/blob/{branch}/videos/exam/{target.name}"
    if zip_path and zip_path.is_file() and zip_path.stat().st_size > 0:
        policy_dir.mkdir(parents=True, exist_ok=True)
        target = policy_dir / f"{skill}-{run_id}.zip"
        target.write_bytes(zip_path.read_bytes())
        copied = True
        urls["zip"] = f"https://github.com/{repo}/blob/{branch}/policies/{skill}/{target.name}"
    if not copied:
        append_clip_markdown(comment_md, {})
        return {}
    env = _git_env(work, token)
    remote = f"https://x-access-token@github.com/{repo}.git"
    try:
        _run(["git", "init"], cwd=work, env=env)
        _run(["git", "config", "user.email", "robo-arms-gym@users.noreply.github.com"], cwd=work, env=env)
        _run(["git", "config", "user.name", "Robo-ARMs-Gym"], cwd=work, env=env)
        _run(["git", "add", "videos/exam"], cwd=work, env=env)
        if policy_dir.is_dir():
            _run(["git", "add", f"policies/{skill}"], cwd=work, env=env)
        _run(["git", "commit", "-m", f"Exam clip for PR {pr} skill {skill}"], cwd=work, env=env)
        _run(["git", "branch", "-M", branch], cwd=work, env=env)
        _run(["git", "remote", "add", "origin", remote], cwd=work, env=env)
        _run(["git", "push", "-f", "origin", f"HEAD:{branch}"], cwd=work, env=env)
    except subprocess.CalledProcessError:
        urls = {}
        body = comment_md.read_text(encoding="utf-8") if comment_md.is_file() else ""
        comment_md.write_text(
            body.rstrip() + "\n\n## Exam clip\n\nExam clip: recorded, but publishing to GitHub failed.\n",
            encoding="utf-8",
        )
        return urls
    append_clip_markdown(comment_md, urls)
    return urls


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish exam clip to GitHub")
    parser.add_argument("--pr", required=True)
    parser.add_argument("--skill", required=True)
    parser.add_argument("--gif", default="")
    parser.add_argument("--mp4", default="")
    parser.add_argument("--zip", default="")
    parser.add_argument("--comment", required=True)
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID") or "local")
    args = parser.parse_args(argv)
    repo = os.environ.get("GH_REPO") or os.environ.get("GITHUB_REPOSITORY") or ""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    gif = Path(args.gif) if args.gif else None
    mp4 = Path(args.mp4) if args.mp4 else None
    zip_file = Path(args.zip) if args.zip else None
    urls = publish(
        repo=repo,
        pr=args.pr,
        skill=args.skill,
        gif=gif,
        mp4=mp4,
        zip_path=zip_file,
        comment_md=Path(args.comment),
        run_id=str(args.run_id),
        token=token,
    )
    print({"ok": bool(urls), "urls": list(urls)})
    return 0 if urls else 2


if __name__ == "__main__":
    raise SystemExit(main())
