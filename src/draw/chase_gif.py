"""Draw a recorded flight as a GIF from a camera just behind the UAV, by ray casting the map.

Dark gray: blocks on the floor. Light gray: floating. Teal: moving. Orange: resizing. Purple: both.
Yellow ring: goal. Tracks come from src/learn/evaluate.py. Every GIF plays in real time.
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

import config as Config
from src.env import rays
from src.env.cube_world import CubeWorld
from src.env.hummingbird import ARM_M
from src.env.rotation import quat_to_matrix
from src.maps import style
from src.maps.obstacle_map import ObstacleMap

SIZE = (480, 360)
FOV_DEG = 80.0  # horizontal
BEHIND_M, ABOVE_M, AHEAD_M = 1.8, 0.6, 3.0
VIEW_M = 35.0  # farther surfaces fade into the sky
FPS = 10  # of every GIF, however long the flight
HOLD_S = 2.0  # the last frame stays longer, so the end can be seen
MAX_CLIMB = 0.8  # steepest camera direction, so "up" stays defined
TURN_S = 0.6  # smoothing time of the camera direction
SKY = (0.80, 0.88, 0.96)
GOOD, BAD = "#006300", "#b3261e"
RESULTS = (("Timeout", BAD), ("Success", GOOD), ("Collision (Static)", BAD),
           ("Collision (Dynamic)", BAD), ("Collision (Room)", BAD))  # by nav_env outcome
LINE_PX, HEADER_PX = 17, 57
RAYS_PER_CHUNK = 16384


@dataclass
class Track:
    """One recorded flight; the last row is where it ended."""

    map_name: str
    begin_s: float  # map time at the first row
    pos: np.ndarray  # [T, 3]
    quat: np.ndarray  # [T, 4], wxyz
    goal: np.ndarray  # [3]
    throttle: np.ndarray  # [T], mean rotor speed as a share of the maximum
    outcome: int  # nav_env codes; 0 is a timeout
    method: str
    update: int
    step_s: float = Config.TaskConfig.dt_s

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path: Path) -> "Track":
        with np.load(path) as data:
            return cls(str(data["map_name"]), float(data["begin_s"]), data["pos"], data["quat"],
                       data["goal"], data["throttle"], int(data["outcome"]), str(data["method"]),
                       int(data["update"]), float(data["step_s"]))


def camera_directions(pos: np.ndarray, goal: np.ndarray, step_s: float) -> np.ndarray:
    """Smoothed unit travel direction [T, 3], starting toward the goal."""
    velocity = np.gradient(pos, step_s, axis=0) if len(pos) > 1 else np.zeros_like(pos)
    current = (goal - pos[0]) / max(np.linalg.norm(goal - pos[0]), 1e-6)
    out = np.empty_like(pos)
    for i, v in enumerate(velocity):
        speed = np.linalg.norm(v)
        if speed > 0.3:  # keep the view while hovering
            current = current + min(step_s / TURN_S, 1.0) * (v / speed - current)
        current = current / max(np.linalg.norm(current), 1e-6)
        out[i] = current
    flat = np.linalg.norm(out[:, :2], axis=1, keepdims=True)
    level = np.where(flat > 1e-6, out[:, :2] / flat.clip(1e-6), [1.0, 0.0])
    climb = out[:, 2:].clip(-MAX_CLIMB, MAX_CLIMB)
    return np.hstack([level * np.sqrt(1 - climb**2), climb])


class ChaseView:
    """Renders one map from any pose."""

    def __init__(self, room: ObstacleMap, device: str) -> None:
        self.world, self.device = CubeWorld([room], 1, device), device
        colors = [*style.static_colors(room.static_center[:, 2] - room.static_size[:, 2] / 2),
                  *style.dynamic_colors(room.dynamic)]
        self.colors = torch.tensor(colors, device=device)
        self.focal = SIZE[0] / 2 / math.tan(math.radians(FOV_DEG) / 2)
        x = torch.arange(SIZE[0], device=device) + 0.5 - SIZE[0] / 2
        y = SIZE[1] / 2 - 0.5 - torch.arange(SIZE[1], device=device)
        rows, columns = torch.meshgrid(y, x, indexing="ij")
        rays = torch.stack([columns, rows, torch.full_like(rows, self.focal)], -1).view(-1, 3)
        self.rays = rays / rays.norm(dim=1, keepdim=True)  # right, up, forward

    def render(self, eye: Tensor, axes: Tensor, time_s: float) -> Tensor:
        """Image [H, W, 3] in [0, 1]. Rows of axes are the camera's right, up and forward."""
        self.world.time_s[:] = time_s
        center, half = self.world.boxes()
        offset, radius = center[0] - eye, half[0].norm(dim=1)
        is_seen = (offset.norm(dim=1) < VIEW_M + radius) & (offset @ axes[2] > -radius)
        kept = is_seen.nonzero().squeeze(1)
        center, half = center[:, kept], half[:, kept]
        direction = (self.rays @ axes)[None]
        return torch.cat([self._shade(eye[None], d, center, half, kept)
                          for d in direction.split(RAYS_PER_CHUNK, 1)]).view(SIZE[1], SIZE[0], 3)

    def _shade(self, eye: Tensor, direction: Tensor, center: Tensor, half: Tensor,
               kept: Tensor) -> Tensor:
        distance = self.world.room_hit(eye, direction)
        point = eye[:, None] + direction * distance[..., None]
        # A 2 m grid on the room's sides shows the motion.
        is_line = ((point / 2 - (point / 2).round()).abs() < 0.02).sum(-1) > 1
        floor, wall = torch.tensor([style.FLOOR, style.WALL], device=self.device)
        color = torch.where(point[..., 2:] < 1e-3, floor, wall)
        color = color * torch.where(is_line, 0.75, 1.0)[..., None]
        if len(kept):
            near, box = rays.trace(eye, direction, center, half)
            point = eye[:, None] + direction * near.clamp_max(1e3)[..., None]
            face = ((point - center[0, box]).abs() / half[0, box]).argmax(-1)
            light = torch.tensor([0.75, 0.9, 1.1], device=self.device)[face]
            shaded = (self.colors[kept[box]] * light[..., None]).clamp_max(1)
            color = torch.where((near < distance)[..., None], shaded, color)
            distance = torch.minimum(distance, near)
        fade = (distance / VIEW_M).clamp_max(1)[..., None] ** 2
        return (color * (1 - fade) + torch.tensor(SKY, device=self.device) * fade)[0]

    def place(self, pos: Tensor, forward: Tensor) -> tuple[Tensor, Tensor]:
        """Camera position and axes behind pos, pulled in when a block is in between."""
        up = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        arm = -BEHIND_M * forward + ABOVE_M * up
        length = arm.norm()
        free = self.world.scan(self.world.boxes(), pos[None], (arm / length)[None, None],
                               float(length) + 0.3)
        eye = pos + arm / length * (free[0, 0] - 0.2).clamp(0.3, length)
        look = pos + AHEAD_M * forward - eye
        look = look / look.norm()
        right = torch.linalg.cross(look, up)
        right = right / right.norm()
        return eye, torch.stack([right, torch.linalg.cross(right, look), look])

    def project(self, points: Tensor, eye: Tensor, axes: Tensor) -> list[list[float]]:
        """Pixel x, y and depth of world points [K, 3]."""
        x, y, z = ((points - eye) @ axes.T).unbind(1)
        scale = self.focal / z.clamp_min(1e-3)
        return torch.stack([SIZE[0] / 2 + x * scale, SIZE[1] / 2 - y * scale, z], 1).tolist()


def save_gif(images: list[Image.Image], out: Path, fps: float, hold_s: float) -> None:
    """Write a looping GIF; the last image stays for hold_s more."""
    # Octree keeps rare colors; median cut merges the small red drone into others.
    frames = [image.quantize(256, Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
              for image in images]
    durations = [round(1000 / fps)] * len(frames)
    durations[-1] += round(1000 * hold_s)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0, duration=durations)


@torch.no_grad()
def make_chase_gif(track: Track, out: Path, device: str, room: ObstacleMap | None = None) -> int:
    """Write the GIF in real time; return the frame count."""
    room = room or ObstacleMap.load(Config.MAPS_DIR / track.map_name / "map.json")
    view, step_s, last = ChaseView(room, device), track.step_s, len(track.pos) - 1
    stride = max(1, round(1 / (FPS * step_s)))
    pos, goal = (torch.tensor(x, dtype=torch.float, device=device) for x in (track.pos, track.goal))
    turn = quat_to_matrix(torch.tensor(track.quat, dtype=torch.float, device=device))
    forward = torch.tensor(camera_directions(track.pos, track.goal, step_s), dtype=torch.float,
                           device=device)
    speed = np.r_[0, np.linalg.norm(np.diff(track.pos, axis=0), axis=1) / step_s]
    title = (f"{track.method} | Update: {track.update} | "
             f"Density: {room.config['density']:.1%}")
    result, color = RESULTS[track.outcome]
    ending = (f"Total time: {last * step_s:.1f} s | Result: {result}", color)
    images = []
    for t in sorted({*range(0, last + 1, stride), last}):
        time_s = track.begin_s + t * step_s
        view.world.time_s[:] = time_s
        eye, axes = view.place(pos[t], forward[t])
        pixels = (view.render(eye, axes, time_s) * 255).byte().cpu().numpy()
        image = Image.fromarray(pixels)
        draw = ImageDraw.Draw(image)
        _draw_goal(draw, view, goal, eye, axes)
        _draw_drone(draw, view, pos[t], turn[t], eye, axes)
        remaining = float((goal - pos[t]).norm())
        numbers = (f"T: {t * step_s:.1f} s | Throttle: {track.throttle[t]:.0%} | "
                   f"Speed: {speed[t]:.1f} m/s | Goal: {remaining:.1f} m")
        _draw_header(draw, [(title, "black"), (numbers, "black"), ending])
        images.append(image)
    save_gif(images, out, fps=1 / (stride * step_s), hold_s=HOLD_S)
    return len(images)


def _draw_goal(draw: ImageDraw.ImageDraw, view: ChaseView, goal: Tensor, eye: Tensor,
               axes: Tensor) -> None:
    """A ring at the goal, dashed while something hides it."""
    x, y, depth = view.project(goal[None], eye, axes)[0]
    if depth <= 0.1:
        return
    offset = goal - eye
    reach = float(offset.norm())
    free = view.world.scan(view.world.boxes(), eye[None], (offset / reach)[None, None], reach)
    radius = max(Config.TaskConfig.goal_radius_m * view.focal / depth, 5)
    box = [x - radius, y - radius, x + radius, y + radius]
    step = 360 if free[0, 0].isinf() else 45
    for angle in range(0, 360, step):
        draw.arc(box, angle, angle + (360 if step == 360 else 25), fill=(240, 180, 0), width=3)


def _draw_drone(draw: ImageDraw.ImageDraw, view: ChaseView, pos: Tensor, turn: Tensor, eye: Tensor,
                axes: Tensor) -> None:
    """Two arms and four rotor discs in the true attitude and size."""
    angle = torch.arange(4, device=view.device) * math.pi / 2 + math.pi / 4
    tips = ARM_M * torch.stack([angle.cos(), angle.sin(), torch.zeros_like(angle)], 1)
    around = torch.arange(16, device=view.device) * math.pi / 8
    disc = 0.1 * torch.stack([around.cos(), around.sin(), torch.zeros_like(around)], 1)
    ends = view.project(pos + tips @ turn.T, eye, axes)
    for a, b in ((0, 2), (1, 3)):
        draw.line([ends[a][:2], ends[b][:2]], fill=(25, 25, 25), width=4)
    for k, tip in enumerate(tips):
        rim = view.project(pos + (tip + disc) @ turn.T, eye, axes)
        draw.polygon([p[:2] for p in rim], fill=(215, 40, 40) if k in (0, 3) else (60, 60, 60))


def _draw_header(draw: ImageDraw.ImageDraw, lines: list[tuple[str, str]]) -> None:
    """Centered lines, each with its color: the run, the flight now, and how it will end."""
    font = ImageFont.load_default(13)
    draw.rectangle([0, 0, SIZE[0], HEADER_PX], fill="white")
    for i, (line, color) in enumerate(lines):
        draw.text((SIZE[0] / 2, 3 + LINE_PX * i), line, fill=color, font=font, anchor="ma")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    count = make_chase_gif(Track.load(args.track), args.out, args.device)
    print(f"{args.out}: {count} frames, {args.out.stat().st_size / 1e6:.2f} MB")
