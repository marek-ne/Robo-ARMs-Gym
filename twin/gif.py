"""GIF encode for exam clips. No MuJoCo — GitHub comments embed GIFs."""

from __future__ import annotations

from pathlib import Path


def encode_gif(
    frame_dir: Path,
    out_gif: Path,
    *,
    max_frames: int = 80,
    width: int = 640,
    duration_ms: int = 80,
) -> Path:
    from PIL import Image

    frames = sorted(frame_dir.glob("frame-*.png"))
    if not frames:
        raise RuntimeError(f"no frames in {frame_dir}")
    step = max(1, len(frames) // max_frames)
    picked = [Image.open(p).convert("RGB") for p in frames[::step]]
    if width and picked[0].size[0] > width:
        ratio = width / picked[0].size[0]
        size = (width, max(1, int(picked[0].size[1] * ratio)))
        picked = [im.resize(size) for im in picked]
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    picked[0].save(
        out_gif,
        save_all=True,
        append_images=picked[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    for im in picked:
        im.close()
    return out_gif
