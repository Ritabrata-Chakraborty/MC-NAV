"""Hindsight for PPO: imitate actions that safely led to a point near the route's line.

A point that a drone reached later in the rollout is moved onto its start-to-goal line and treated
as if it had been the goal. The lidar image and the frame stay valid, and only the goal entries of
the state change. The actor gets a small extra loss toward the recorded action. The critics and the
PPO loss do not change, so every method gets the same add-on.
"""

import torch
from torch import Tensor

from config import TaskConfig
from src.env.observation import goal_features

SAMPLES = 512  # drawn per rollout; most are rejected
MIN_GAP_M = 0.2  # to every surface, all the way to the new goal


@torch.no_grad()
def relabel(rollout: dict[str, Tensor], task: TaskConfig,
            rng: torch.Generator) -> dict[str, Tensor] | None:
    """Observations with the new goals and the recorded actions as targets, or None."""
    done, device = rollout["done"], rollout["done"].device
    ticks, drones = done.shape
    now = torch.randint(ticks - 1, (SAMPLES,), generator=rng, device=device)
    ahead = torch.rand(SAMPLES, generator=rng, device=device) * (ticks - 1 - now)
    later = now + 1 + ahead.long()
    i = torch.randint(drones, (SAMPLES,), generator=rng, device=device)

    # Position t is where step t begins, so steps now ... later - 1 lead to the new goal.
    broken = (done | (rollout["gap_m"] < MIN_GAP_M)).long().cumsum(0)
    broken = torch.cat([torch.zeros_like(broken[:1]), broken])
    pos, reached, frame = rollout["pos"][now, i], rollout["pos"][later, i], rollout["frame"][now, i]
    line, goal = frame[:, 0], rollout["goal"][now, i]
    new_goal = goal + ((reached - goal) * line).sum(1, keepdim=True) * line
    ahead_m = ((new_goal - pos) * line).sum(1)
    is_valid = ((broken[later, i] == broken[now, i]) & (ahead_m > 0)
                & ((new_goal - reached).norm(dim=1) < task.goal_radius_m)
                & ((new_goal - pos).norm(dim=1) > task.goal_radius_m))
    if not is_valid.any():
        return None
    now, i, frame = now[is_valid], i[is_valid], frame[is_valid]
    rel_goal = (new_goal - pos)[is_valid]
    features = goal_features(frame, rel_goal)
    state = torch.cat([features, rollout["state"][now, i, features.shape[1]:]], 1)
    return {"grid": rollout["grid"][now, i], "state": state,
            "target": rollout["action"][now, i].clamp(-1, 1)}
