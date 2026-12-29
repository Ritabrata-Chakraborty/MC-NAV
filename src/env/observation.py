"""What the policy sees and commands, in a frame laid along the 3-D line from start to goal.

A climb, a level flight and a dive then look alike apart from the direction of gravity, and the
goal stays near the middle of the lidar image. The body's yaw appears nowhere: the drone and its
lidar are the same in every heading.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from config import TaskConfig
from src.env.hummingbird import HOVER_FRACTION

STATE_DIM, ACT_DIM, GRID_CHANNELS = 22, 4, 4
SPEED_SCALE_MPS = 5.0
NEAR_SCALE_M = 0.5


def route_frame(direction: Tensor) -> Tensor:
    """Rows [N, 3, 3] are the axes: x along direction, z as close to up as possible."""
    x = direction / direction.norm(dim=1, keepdim=True)
    up = torch.tensor([0.0, 0.0, 1.0], device=x.device).expand_as(x)
    side = torch.tensor([1.0, 0.0, 0.0], device=x.device).expand_as(x)
    up = torch.where(x[:, 2:].abs() > 0.9999, side, up)
    z = up - (up * x).sum(1, keepdim=True) * x
    z = z / z.norm(dim=1, keepdim=True)
    return torch.stack([x, torch.linalg.cross(z, x), z], 1)


def grid_rays(task: TaskConfig, device: str) -> Tensor:
    """Unit directions [V * H, 3] through the cell centers; forward is the middle column."""
    rows, columns = task.ray_grid
    elevation = ((torch.arange(rows, device=device) + 0.5) / rows - 0.5) * math.pi
    azimuth = ((torch.arange(columns, device=device) + 0.5) / columns - 0.5) * 2 * math.pi
    e, a = torch.meshgrid(elevation, azimuth, indexing="ij")
    return torch.stack([e.cos() * a.cos(), e.cos() * a.sin(), e.sin()], -1).view(-1, 3)


def pool_scan(task: TaskConfig, distance: Tensor) -> tuple[Tensor, Tensor]:
    """Nearest and farthest distance [N, V / pool, H / pool] in each coarse cell, at most the
    lidar range. The farthest one shows a cell that is only partly blocked."""
    image = distance.clamp_max(task.sense_range_m).unflatten(1, task.ray_grid)[:, None]
    return -F.max_pool2d(-image, task.pool)[:, 0], F.max_pool2d(image, task.pool)[:, 0]


def make_grid(task: TaskConfig, nearest: Tensor, farthest: Tensor, before: Tensor) -> Tensor:
    """Image [N, 4, V, H]: nearness of the nearest and farthest return now, of the nearest one
    before, and a channel that resolves the last meter."""
    reach = task.sense_range_m
    return torch.stack([1 - nearest / reach, 1 - farthest / reach, 1 - before / reach,
                        NEAR_SCALE_M / (NEAR_SCALE_M + nearest)], 1)


def goal_features(frame: Tensor, rel_goal: Tensor) -> Tensor:
    """[N, 5] direction to the goal in the route frame, and its distance on two scales."""
    distance = rel_goal.norm(dim=1, keepdim=True)
    direction = torch.einsum("nij,nj->ni", frame, rel_goal / distance.clamp_min(1e-6))
    return torch.cat([direction, distance.clamp_max(5) / 5, distance / 40], 1)


def make_state(task: TaskConfig, frame: Tensor, rel_goal: Tensor, vel: Tensor, thrust_axis: Tensor,
               spin: Tensor, action: Tensor, time_left: Tensor) -> Tensor:
    """[N, 22] in the route frame, each entry about 1 in size. The goal features come first."""
    vel, axis, spin = (torch.einsum("nij,nj->ni", frame, v) for v in (vel, thrust_axis, spin))
    return torch.cat([goal_features(frame, rel_goal), vel / SPEED_SCALE_MPS, frame[:, :, 2], axis,
                      spin / task.max_rates_rps[0], action, time_left[:, None]], 1)


def make_command(task: TaskConfig, action: Tensor, frame: Tensor, rot: Tensor) -> Tensor:
    """Share of full thrust and body rates [N, 4] from an action in [-1, 1].

    The action's last three entries are the angular velocity in the route frame. Zero hovers.
    """
    a = action[:, :1]
    thrust = HOVER_FRACTION * (1 + a) + (1 - 2 * HOVER_FRACTION) * a.clamp_min(0)
    limit = torch.tensor(task.max_rates_rps, device=action.device)
    world = torch.einsum("nji,nj->ni", frame, action[:, 1:]) * limit[0]
    body = torch.einsum("nji,nj->ni", rot, world)
    return torch.cat([thrust, body.maximum(-limit).minimum(limit)], 1)
