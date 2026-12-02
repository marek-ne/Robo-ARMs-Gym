"""GitHub comment text. No host names, no device inventory."""

from __future__ import annotations

from typing import Any

from governance.public import WORKER, public_reason, scrub


def received(*, pr: str | None = None) -> str:
    return scrub(
        "\n".join(
            [
                "## Train request received",
                "",
                "Security checks run next (diff allowlist, quota, Snyk).",
                "Then the AI gateway admits a gym runner.",
                "If every runner is busy, this job **waits** until one is free.",
                "Comment `/train` once. A second comment does not speed this up.",
                "",
            ]
        )
    )


def waiting(*, waited_s: float | int = 0, reason: str | None = None) -> str:
    label = public_reason(reason) if reason else "busy"
    minutes = max(0, int(waited_s) // 60)
    return scrub(
        "\n".join(
            [
                "## Waiting for a gym runner",
                "",
                f"The AI gateway has no free `{WORKER}` yet (`{label}`).",
                f"Waited about {minutes} min. The job keeps polling until a runner is free or the wait budget ends.",
                "You do not need to re-comment `/train`.",
                "",
            ]
        )
    )


def admitted(*, waited_s: float | int = 0) -> str:
    minutes = max(0, int(waited_s) // 60)
    extra = f" Waited about {minutes} min." if minutes else ""
    return scrub(
        "\n".join(
            [
                "## Gym runner admitted",
                "",
                f"The AI gateway admitted a `{WORKER}`.{extra} Training or eval starts now.",
                "",
            ]
        )
    )


def duplicate() -> str:
    return scrub(
        "\n".join(
            [
                "## Train already running",
                "",
                "This pull request already has a train job in the queue or in progress.",
                "The extra `/train` was ignored. Watch the first job for the certificate.",
                "",
            ]
        )
    )


def timeout(*, waited_s: float | int = 0) -> str:
    minutes = max(0, int(waited_s) // 60)
    return scrub(
        "\n".join(
            [
                "## Train wait ended",
                "",
                f"No gym runner became free within about {minutes} min.",
                "The certificate is a fail. Comment `/train` later; the next job will wait again.",
                "",
            ]
        )
    )


def refused(*, reason: str) -> str:
    return scrub(
        "\n".join(
            [
                "## Train refused",
                "",
                f"{reason}",
                "Fix the pull request (or wait for quota) and comment `/train` once.",
                "",
            ]
        )
    )


def certificate_footer(certificate: dict[str, Any]) -> str:
    gateway = certificate.get("gateway") or {}
    return scrub(
        "Merge bar: Snyk passed, the AI gateway admitted a gym runner, and the 50-episode exam is at least "
        f"{certificate.get('min_success_rate')} over {certificate.get('min_episodes')} episodes. "
        f"Gateway: `{public_reason(gateway.get('reason'))}`."
    )
