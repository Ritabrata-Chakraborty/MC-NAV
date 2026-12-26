"""Body-rate flight: commands, body shape, observation and reward."""

import math

import torch
from torch import Tensor

from config import PPOConfig, TaskConfig
from src.env.hummingbird import GRAVITY, HOVER_FRACTION

STATE_DIM, ACT_DIM = 24, 4
RINGS = ((0.5, 6), (1.0, 12))  # radius as a share of the outermost ring, balls on it


# ── Action ───────────────────────────────────────────────────────────────────
def make_command(task: TaskConfig, action: Tensor) -> Tensor:
    """Share of full thrust and body rates [N, 4] in rad/s from an action in [0, 1].

    The middle of the range hovers, so an untrained policy neither falls nor climbs on average.
    """
    a = action[:, :1]
    thrust = torch.where(a < 0.5, 2 * a * HOVER_FRACTION,
                         HOVER_FRACTION + (2 * a - 1) * (1 - HOVER_FRACTION))
    limit = torch.tensor(task.max_rates_rps, device=action.device)
    return torch.cat([thrust, (2 * action[:, 1:] - 1) * limit], 1)


# ── Body ─────────────────────────────────────────────────────────────────────
def body_balls(task: TaskConfig, device: str) -> Tensor:
    """Centers [19, 3] in the body frame of balls of radius body_half_height_m filling the disc."""
    rim, points = task.body_radius_m - task.body_half_height_m, [(0.0, 0.0, 0.0)]
    for share, count in RINGS:
        points += [(share * rim * math.cos(2 * math.pi * k / count),
                    share * rim * math.sin(2 * math.pi * k / count), 0.0) for k in range(count)]
    return torch.tensor(points, device=device)


def mean_attitude(a: Tensor, b: Tensor) -> Tensor:
    """Quaternion halfway between a and b [N, 4]; q and -q are the same attitude."""
    middle = a + torch.where((a * b).sum(1, keepdim=True) < 0, -b, b)
    return middle / middle.norm(dim=1, keepdim=True)


# ── Observation ──────────────────────────────────────────────────────────────
def make_state(task: TaskConfig, frame: Tensor, rel_goal: Tensor, vel: Tensor, acc: Tensor,
               rot: Tensor, rates: Tensor, action: Tensor) -> Tensor:
    """[N, 24], each about 1 in size: goal direction, planar and vertical distance, velocity,
    acceleration, body x and z axes (all in the goal frame), body rates and the last action."""
    unit = rel_goal / rel_goal.norm(dim=1, keepdim=True).clamp_min(1e-6)
    goal, vel, acc, x_axis, z_axis = (torch.einsum("nij,nj->ni", frame, v)
                                      for v in (unit, vel, acc, rot[:, :, 0], rot[:, :, 2]))
    return torch.cat([goal, rel_goal[:, :2].norm(dim=1, keepdim=True) / 10, rel_goal[:, 2:] / 10,
                      vel / task.speed_scale_mps, acc / (2 * GRAVITY), x_axis, z_axis,
                      rates / torch.tensor(task.max_rates_rps, device=rates.device),
                      2 * action - 1], -1)


# ── Reward ───────────────────────────────────────────────────────────────────
def potential(task: TaskConfig, goal_m: Tensor) -> Tensor:
    """Shaping potential, higher closer to the goal."""
    return task.progress * (task.far_m - goal_m).clamp_min(0)


def slew(task: TaskConfig, change: Tensor) -> Tensor:
    """Mean squared share [N] of the reference slew rate, from the change of the action [N, 4]."""
    return (change.abs() * task.slew_s / task.dt_s).clamp_max(1).square().mean(1)


def channel_rewards(task: TaskConfig, old_goal_m: Tensor, goal_m: Tensor, is_goal: Tensor,
                    is_hit: Tensor, clearance_m: Tensor, change: Tensor) -> Tensor:
    """[N, 3] in config.CHANNELS order (docs/REWARD_DESIGN.md).

    The potential ends at 0 in the goal and in a crash, so shaping never changes which policy is
    best.
    """
    after = torch.where(is_goal | is_hit, 0.0, potential(task, goal_m))
    shaping = PPOConfig.gamma * after - potential(task, old_goal_m)
    near = (1 - clearance_m / task.near_m).clamp(0, 1)
    return torch.stack([
        task.goal_reward * is_goal + shaping - task.time_cost * task.dt_s,
        -task.hit_cost * is_hit - task.near_cost * task.dt_s * near.square(),
        -task.slew_cost * task.dt_s * slew(task, change)], -1)
