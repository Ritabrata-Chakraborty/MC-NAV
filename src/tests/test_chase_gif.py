"""Check the chase camera and its GIF."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image, ImageFont, ImageSequence

from src.draw.chase_gif import HOLD_S, SIZE, ChaseView, Track, camera_directions, make_chase_gif
from src.maps.config import MapConfig
from src.maps.generate import generate_map

ROOM = MapConfig(size_m=(20.0, 20.0, 20.0), density=0.01, num_points=8)


@pytest.fixture(scope="module")
def room():
    return generate_map(ROOM, 0, "small")


@pytest.fixture(scope="module")
def track(room) -> Track:
    start, goal = room.points[0], room.points[1]
    pos = np.linspace(start, start + 0.1 * (goal - start), 21)
    return Track("small", 3.0, pos, np.tile([1.0, 0, 0, 0], (21, 1)), goal,
                 np.full(21, 0.54), 0, "mc_sum", 250, 0.05)


def test_camera_is_behind_and_never_inside_a_block(room, track):
    view = ChaseView(room, "cpu")
    for i, point in enumerate(torch.tensor(room.points, dtype=torch.float)):
        forward = torch.tensor([np.cos(i), np.sin(i), 0.3], dtype=torch.float)
        forward = forward / forward.norm()
        eye, axes = view.place(point, forward)
        torch.testing.assert_close(axes @ axes.T, torch.eye(3), atol=1e-5, rtol=0)
        x, y, depth = view.project(point[None], eye, axes)[0]
        assert depth > 0 and abs(x - SIZE[0] / 2) < 2 and SIZE[1] / 2 < y < SIZE[1]
        assert view.world.clearance(view.world.boxes(), eye[None, None]).min() > 0


def test_directions_are_unit_and_not_vertical():
    pos = np.c_[np.zeros((50, 2)), np.linspace(1, 9, 50)]  # straight up
    out = camera_directions(pos, np.array([0.0, 0, 15]), 0.05)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1, atol=1e-6)
    assert np.abs(out[:, 2]).max() <= 0.8 + 1e-9


def test_a_block_ahead_is_drawn_in_its_color(room):
    view = ChaseView(room, "cpu")
    view.world.static_center[0, 0] = torch.tensor([3.0, 0.0, 10.0])
    view.world.static_half[0, 0] = 1.0
    view.colors[0] = torch.tensor([1.0, 0.0, 0.0])
    view.world.static_center[0, 1:] = 1e6
    axes = torch.tensor([[0.0, -1, 0], [0, 0, 1], [1, 0, 0]])
    image = view.render(torch.tensor([0.0, 0.0, 10.0]), axes, 0.0)
    red, green, _ = image[SIZE[1] // 2, SIZE[0] // 2].tolist()
    assert red > 0.7 and green < 0.1
    assert image[2, 2, 1] > 0.3  # wall or sky in the corner


def test_gif_and_track_round_trip(room, track, tmp_path):
    track.save(tmp_path / "a.npz")
    again = Track.load(tmp_path / "a.npz")
    np.testing.assert_array_equal(again.pos, track.pos)
    assert (again.map_name, again.method, again.iteration) == ("small", "mc_sum", 250)
    assert make_chase_gif(again, tmp_path / "a.gif", "cpu", room) == 11
    with Image.open(tmp_path / "a.gif") as gif:
        assert gif.n_frames == 11 and gif.size == SIZE


@pytest.mark.parametrize("step_s, stride", [(0.05, 2), (0.02, 5)])
def test_long_flights_play_in_real_time(room, track, tmp_path, monkeypatch, step_s, stride):
    monkeypatch.setattr(ChaseView, "render", lambda *_: torch.zeros(SIZE[1], SIZE[0], 3))
    count = 200 * stride + 1  # 20 s; the old limit was 150 frames
    long = replace(track, pos=np.linspace(track.pos[0], track.pos[-1], count), step_s=step_s,
                   quat=np.tile([1.0, 0, 0, 0], (count, 1)), throttle=np.full(count, 0.54))
    assert make_chase_gif(long, tmp_path / "a.gif", "cpu", room) == 201
    with Image.open(tmp_path / "a.gif") as gif:
        shown_ms = [frame.info["duration"] for frame in ImageSequence.Iterator(gif)]
    assert sum(shown_ms) == 201 * 100 + 1000 * HOLD_S


@pytest.mark.parametrize("line", [
    "mc_norm_gamma | Mode: MC | Iteration: 10000 | Density: 3.6%",
    "T: 75.0 s | Throttle: 100% | Speed: 10.0 m/s | Goal: 40.0 m"])
def test_header_lines_fit(line):
    assert ImageFont.load_default(13).getlength(line) < SIZE[0] - 10
