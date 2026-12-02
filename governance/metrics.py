"""Target metrics for the gym exam and for a policy zip the arm can load."""

from __future__ import annotations

EXAM_EPISODES = 50
MIN_SUCCESS_RATE = 1.0
GOAL_WITHIN_M = 0.02
GOAL_WITHIN_CM = 2.0

# What one successful episode means. The exam is 50 of these.
GYM_SUCCESS = {
    "barrier": (
        "can within 2 cm of pad B, resting on the table, jaw open, "
        "jaw was shut while the can was in the air, fence not touched, 600 steps"
    ),
    "place": (
        "block within 2 cm of pad B, resting on the table, jaw open, "
        "jaw was shut while the block was in the air, 600 steps"
    ),
    "reach": "end-effector within 2 cm of the target, done in 300 steps",
    "aloha-reach": "left wrist within 2 cm of the marker",
    "five-blocks": "every stage in the skill manifest, done in 1800 steps",
}

GYM_TRAIN_STEPS = {
    "barrier": 50_000,
    "place": 50_000,
    "reach": 50_000,
    "aloha-reach": 50_000,
    "five-blocks": 50_000,
}


def exam_success_line(gym: str) -> str:
    return GYM_SUCCESS.get(gym, "see skills/<name>/skill.yaml success:")


def target_lines(*, gym: str, mode: str | None = None) -> list[str]:
    lines = [
        "### Target metrics",
        "",
        f"- exam: **{EXAM_EPISODES}/{EXAM_EPISODES}** (`{MIN_SUCCESS_RATE}`). One fail is a fail.",
        f"- one episode: {exam_success_line(gym)}",
        f"- goal distance: **{GOAL_WITHIN_CM:g} cm** (`{GOAL_WITHIN_M} m`)",
        "- Snyk: passed; gym runner: admitted",
        "- path length (m) and steps: **reported**, not a fail",
    ]
    if mode == "train":
        steps = GYM_TRAIN_STEPS.get(gym, 50_000)
        lines.append(f"- PPO must run: `{steps}` steps, then the exam")
        lines.append("- policy zip: `policies/<skill>/*.zip` (this is the arm artifact)")
        if gym == "barrier":
            lines.append(
                "- barrier PPO is residual (scripted teacher + 0.1 × net); load it the same way on the arm"
            )
    elif mode == "eval-zip":
        lines.append("- zip exam: the file in `policies/` is the artifact under test")
    else:
        lines.append("- scripted exam: no new zip (teacher only, not a learned policy)")
    return lines
