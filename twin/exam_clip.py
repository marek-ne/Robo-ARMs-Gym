"""Record one exam episode to a GIF (and mp4 if ffmpeg exists)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

# Insert cwd last so it sits first: the PR tree is the exam, trusted is fallback.
_cwd = str(Path.cwd())
_here = str(Path(__file__).resolve().parents[1])
for _p in (_here, _cwd):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from twin.gif import encode_gif
from twin.gym_env import TwinGym, gym_name_of
from twin.record import Camera, encode, hide_marker


def record_gym(skill: str, policy: str, model, dest: Path, *, seed: int = 0) -> dict:
    """Drive TwinGym so residual PPO matches the exam, write PNG frames."""
    import mujoco
    from PIL import Image, ImageDraw

    from twin.__main__ import _policy_action
    from twin.train import predict_action

    residual = policy == "ppo" and gym_name_of(skill) in {"barrier", "five-blocks"}
    env = TwinGym(skill=skill, seed=seed, residual=residual)
    inner = env._inner
    hide_marker(inner.model)
    width, height = 640, 360
    renderer = mujoco.Renderer(inner.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(inner.model, cam)
    cam.azimuth = Camera.azimuth
    cam.elevation = Camera.elevation
    cam.distance = Camera.distance
    cam.lookat[:] = Camera.lookat
    dest.mkdir(parents=True, exist_ok=True)
    obs, _ = env.reset(seed=seed)
    info = {"success": False}
    n = 0
    kept = 0
    limit = int(getattr(inner, "horizon", 600) or 600)
    stride = 3
    try:
        while n < limit:
            if n % stride == 0:
                renderer.update_scene(inner.data, camera=cam)
                img = Image.fromarray(renderer.render())
                ImageDraw.Draw(img).text((10, 8), f"{skill} exam", fill=(255, 255, 255))
                img.save(dest / f"frame-{kept:04d}.png")
                kept += 1
            if policy == "ppo":
                action = predict_action(model, obs)
                obs, _rew, term, trunc, info = env.step(action)
                done = bool(term or trunc)
            else:
                action = _policy_action(inner, skill, policy, model=model)
                _obs, _rew, done, info = inner.step(action)
            n += 1
            if done:
                break
        renderer.update_scene(inner.data, camera=cam)
        last = Image.fromarray(renderer.render())
        tag = "PASS" if info.get("success") else "FAIL"
        ImageDraw.Draw(last).text((10, 8), f"{skill} exam  {tag}", fill=(255, 255, 255))
        for _ in range(12):
            last.save(dest / f"frame-{kept:04d}.png")
            kept += 1
    finally:
        renderer.close()
        env.close()
    return {**info, "frames": kept, "steps": n}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record one exam episode")
    parser.add_argument("--skill", required=True)
    parser.add_argument("--policy", default="scripted")
    parser.add_argument("--model", default="")
    parser.add_argument("--out", required=True, help="Prefix path without suffix")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    prefix = Path(args.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    frames = prefix.parent / f".{prefix.name}-frames"
    model = None
    receipt = {"gif": "", "mp4": "", "ok": False, "error": ""}
    try:
        if args.policy == "ppo":
            from twin.__main__ import _load_ppo

            model = _load_ppo(args.model)
        info = record_gym(args.skill, args.policy, model, frames, seed=args.seed)
        gif = prefix.with_suffix(".gif")
        encode_gif(frames, gif)
        receipt["gif"] = str(gif)
        receipt["ok"] = True
        receipt["success"] = bool(info.get("success"))
        receipt["frames"] = info.get("frames")
        receipt["steps"] = info.get("steps")
        try:
            mp4 = prefix.with_suffix(".mp4")
            encode([frames], mp4)
            receipt["mp4"] = str(mp4)
        except Exception as exc:
            receipt["mp4_error"] = str(exc)
    except Exception as exc:
        receipt["error"] = str(exc)
    prefix.with_suffix(".json").write_text(json.dumps(receipt) + "\n", encoding="utf-8")
    print(json.dumps(receipt))
    return 0 if receipt.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
