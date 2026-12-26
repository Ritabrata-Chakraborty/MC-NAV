"""Write GIFs from images or numbered PNG frames (used instead of mp4)."""

import argparse
from pathlib import Path

from PIL import Image


def save_gif(images: list[Image.Image], out: Path, fps: float, hold_s: float = 0.0) -> None:
    """Write a looping GIF; the last image stays for hold_s more."""
    # Octree keeps rare colors; median cut merges the small red drone into others.
    frames = [image.quantize(256, Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
              for image in images]
    durations = [round(1000 / fps)] * len(frames)
    durations[-1] += round(1000 * hold_s)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0, duration=durations)


def merge_frames(frame_dir: Path, out: Path, fps: float = 10.0, stride: int = 1,
                 width: int | None = 640) -> int:
    """Write the sorted frames to a looping GIF; return the number of frames used."""
    paths = sorted(frame_dir.glob("*.png"))[::stride]
    if not paths:
        raise FileNotFoundError(f"No PNG frames in {frame_dir}")
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frame = image.convert("RGB")
        if width and frame.width > width:
            frame = frame.resize((width, round(frame.height * width / frame.width)))
        frames.append(frame)
    save_gif(frames, out, fps)
    return len(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()
    count = merge_frames(args.frame_dir, args.out, args.fps, args.stride, args.width)
    print(f"{args.out}: {count} frames, {args.out.stat().st_size / 1e6:.2f} MB")
