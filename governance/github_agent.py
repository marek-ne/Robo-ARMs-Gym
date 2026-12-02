"""Post train-status comments on a pull request. Deterministic, no lab names."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from governance import messages
from governance.public import scrub

FetchRuns = Callable[[], list[dict[str, Any]]]


def render(kind: str, **kwargs: Any) -> str:
    if kind == "received":
        return messages.received(pr=kwargs.get("pr"))
    if kind == "waiting":
        return messages.waiting(waited_s=kwargs.get("waited_s") or 0, reason=kwargs.get("reason"))
    if kind == "admitted":
        return messages.admitted(waited_s=kwargs.get("waited_s") or 0)
    if kind == "duplicate":
        return messages.duplicate()
    if kind == "timeout":
        return messages.timeout(waited_s=kwargs.get("waited_s") or 0)
    if kind == "refused":
        return messages.refused(reason=str(kwargs.get("reason") or "refused"))
    raise ValueError(f"unknown comment kind: {kind}")


def post_comment(pr: str, body: str, *, run: Callable[..., Any] | None = None) -> int:
    text = scrub(body)
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        print(text)
        return 0
    runner = run or subprocess.run
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".md", delete=False) as handle:
        handle.write(text)
        path = handle.name
    try:
        completed = runner(
            ["gh", "pr", "comment", str(pr), "--body-file", path],
            check=False,
        )
        code = getattr(completed, "returncode", 0) if completed is not None else 0
        return int(code or 0)
    finally:
        Path(path).unlink(missing_ok=True)


def _pr_numbers(run: dict[str, Any]) -> set[int]:
    found: set[int] = set()
    for item in run.get("pull_requests") or []:
        if isinstance(item, dict) and item.get("number") is not None:
            found.add(int(item["number"]))
    title = str(run.get("display_title") or run.get("head_branch") or "")
    if title.startswith("Add ") or "#" in title:
        pass
    return found


def other_train_runs(
    pr: int,
    run_id: int,
    runs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Runs that already occupy the train workflow for this pull request."""
    others: list[dict[str, Any]] = []
    for run in runs:
        rid = int(run.get("id") or run.get("databaseId") or 0)
        if rid == run_id:
            continue
        status = str(run.get("status") or "")
        if status not in {"queued", "in_progress", "waiting", "pending", "requested"}:
            continue
        numbers = _pr_numbers(run)
        if pr in numbers:
            others.append(run)
            continue
        # issue_comment runs often omit pull_requests; match the name suffix.
        name = str(run.get("name") or "")
        display = str(run.get("display_title") or "")
        if f"#{pr}" in name or f"#{pr}" in display:
            others.append(run)
    return others


def fetch_active_runs(*, run: Callable[..., Any] | None = None) -> list[dict[str, Any]]:
    repo = os.environ.get("GH_REPO") or os.environ.get("GITHUB_REPOSITORY") or ""
    if not repo:
        return []
    runner = run or subprocess.run
    rows: list[dict[str, Any]] = []
    for status in ("in_progress", "queued"):
        completed = runner(
            [
                "gh",
                "api",
                f"repos/{repo}/actions/workflows/train.yml/runs?status={status}&per_page=50",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if getattr(completed, "returncode", 1) != 0:
            continue
        payload = json.loads(getattr(completed, "stdout", "") or "{}")
        rows.extend(payload.get("workflow_runs") or [])
    return rows


def dedup(pr: int, run_id: int, runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """True ``ok`` when this run is the oldest active train job for the pull request."""
    active = runs if runs is not None else fetch_active_runs()
    others = other_train_runs(pr, run_id, active)
    earlier = [item for item in others if int(item.get("id") or 0) < run_id]
    return {"ok": not earlier, "others": len(others), "earlier": len(earlier)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GitHub train-status agent")
    parser.add_argument("--pr", required=True)
    parser.add_argument(
        "--kind",
        required=True,
        choices=("received", "waiting", "admitted", "duplicate", "timeout", "refused", "dedup"),
    )
    parser.add_argument("--reason", default="")
    parser.add_argument("--waited-s", type=float, default=0)
    parser.add_argument("--run-id", default="", help="This workflow run id (dedup)")
    args = parser.parse_args(argv)
    if args.kind == "dedup":
        run_id = int(args.run_id or os.environ.get("GITHUB_RUN_ID") or "0")
        decision = dedup(int(args.pr), run_id)
        print(json.dumps({"ok": decision["ok"], "others": decision["others"]}))
        if not decision["ok"]:
            post_comment(args.pr, render("duplicate"))
            return 2
        return 0
    body = render(
        args.kind,
        pr=args.pr,
        reason=args.reason,
        waited_s=args.waited_s,
    )
    return post_comment(args.pr, body)


if __name__ == "__main__":
    raise SystemExit(main())
