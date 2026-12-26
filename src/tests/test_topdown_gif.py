"""Check that top-down frames merge into an ordered, resized GIF."""

import pytest
from PIL import Image

from src.draw.topdown_gif import merge_frames


def test_merge_frames(tmp_path):
    for i in range(6):
        Image.new("RGB", (200, 100), (i * 40, 0, 0)).save(tmp_path / f"frame_{i:05d}.png")
    out = tmp_path / "out" / "run.gif"
    assert merge_frames(tmp_path, out, fps=10, stride=2, width=100) == 3
    with Image.open(out) as gif:
        assert gif.n_frames == 3 and gif.size == (100, 50) and gif.info["duration"] == 100


def test_merge_frames_rejects_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        merge_frames(tmp_path, tmp_path / "x.gif")


def test_small_drone_keeps_its_color(tmp_path):
    frame = Image.linear_gradient("L").convert("RGB").resize((480, 480))
    frame.paste((230, 40, 30), (100, 100, 106, 106))
    for i in range(2):
        frame.save(tmp_path / f"frame_{i:05d}.png")
    merge_frames(tmp_path, tmp_path / "run.gif", width=480)
    with Image.open(tmp_path / "run.gif") as gif:
        red, green, blue = gif.convert("RGB").getpixel((103, 103))
    assert red > 180 and green < 90 and blue < 90
