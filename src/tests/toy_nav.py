"""Small batched 2-D velocity-control world used to test learners without Isaac."""

import torch
from torch import Tensor, nn

from src.learn.ppo import Obs, Step

NUM_RAYS = 24


class FlatEncoder(nn.Module):
    """Two-layer encoder for the toy observation."""

    def __init__(self, obs_dim: int, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(obs_dim, width), nn.LayerNorm(width), nn.ELU(),
                                    nn.Linear(width, width), nn.LayerNorm(width), nn.ELU())

    def forward(self, obs: Obs) -> Tensor:
        return self.layers(obs["flat"])


class ToyNav:
    """Point robot among static and moving circles; rewards follow config.CHANNELS."""

    def __init__(self, num_envs: int, num_static: int = 4, num_dynamic: int = 2,
                 seed: int = 0) -> None:
        self.num_envs, self.num_static = num_envs, num_static
        self.num_obstacles = num_static + num_dynamic
        self.half_size_m, self.radius_m, self.range_m = 4.0, 0.4, 3.0
        self.dt_s, self.max_speed, self.max_steps = 0.1, 2.0, 100
        self.obs_dim, self.act_dim = NUM_RAYS + 5, 2
        self.rng = torch.Generator().manual_seed(seed)
        angles = torch.arange(NUM_RAYS) * 2 * torch.pi / NUM_RAYS
        self.rays = torch.stack([angles.cos(), angles.sin()], -1)
        self.pos, self.vel, self.goal = (torch.zeros(num_envs, 2) for _ in range(3))
        self.obstacles = torch.zeros(num_envs, self.num_obstacles, 2)
        self.obstacle_vel = torch.zeros_like(self.obstacles)
        self.steps = torch.zeros(num_envs, dtype=torch.long)
        self.success = self.collision = torch.zeros(num_envs, dtype=torch.bool)  # in the last step
        self.reset(torch.ones(num_envs, dtype=torch.bool))

    def _uniform(self, *shape: int) -> Tensor:
        return torch.rand(*shape, generator=self.rng) * 2 - 1

    def reset(self, mask: Tensor) -> None:
        n = int(mask.sum())
        side = self._uniform(n, 1) * 3
        self.pos[mask] = torch.cat([torch.full((n, 1), -3.5), side], -1)
        self.goal[mask] = torch.cat([torch.full((n, 1), 3.5), self._uniform(n, 1) * 3], -1)
        self.vel[mask] = 0.0
        self.obstacles[mask] = self._uniform(n, self.num_obstacles, 2) * torch.tensor([2.2, 3.5])
        speed = self._uniform(n, self.num_obstacles, 2)
        speed[:, :self.num_static] = 0.0
        self.obstacle_vel[mask] = speed
        self.steps[mask] = 0

    def observe(self) -> Obs:
        rel = self.obstacles - self.pos[:, None]
        along = torch.einsum("nod,rd->nor", rel, self.rays)
        miss_sq = (rel**2).sum(-1, keepdim=True) - along**2
        hit = along - (self.radius_m**2 - miss_sq).clamp_min(0).sqrt()
        hit = torch.where((miss_sq < self.radius_m**2) & (along > 0), hit, self.range_m)
        lidar = hit.min(1).values.clamp(0, self.range_m)
        to_goal = self.goal - self.pos
        distance = to_goal.norm(dim=-1, keepdim=True)
        return {"flat": torch.cat([1 - lidar / self.range_m, to_goal / distance.clamp_min(1e-6),
                                   distance / 7, self.vel / self.max_speed], -1)}

    def step(self, action: Tensor) -> Step:
        command = (2 * action - 1) * self.max_speed
        before = (self.goal - self.pos).norm(dim=-1)
        effort = (command - self.vel).norm(dim=-1)
        self.vel = command
        self.pos = self.pos + command * self.dt_s
        self.obstacles = self.obstacles + self.obstacle_vel * self.dt_s
        self.obstacle_vel = torch.where(self.obstacles.abs() > 3.5,
                                        -self.obstacles.sign() * self.obstacle_vel.abs(),
                                        self.obstacle_vel)
        self.steps += 1

        distance = (self.goal - self.pos).norm(dim=-1)
        clearance = (self.obstacles - self.pos[:, None]).norm(dim=-1).min(1).values - self.radius_m
        is_out = (self.pos.abs() > self.half_size_m + 0.5).any(-1)
        collision = (clearance < 0.1) | is_out
        success = (distance < 0.4) & ~collision
        reward = torch.stack([
            (before - distance) + 5.0 * success,
            -5.0 * collision - 0.5 * (0.5 - clearance).clamp(0, 0.5),
            -0.02 * effort,
        ], -1)
        terminated = collision | success
        done = terminated | (self.steps >= self.max_steps)
        self.success, self.collision = success, collision
        done_ids = done.nonzero().squeeze(1)
        final_obs = {"flat": self.observe()["flat"][done_ids]} if len(done_ids) else None
        if len(done_ids):
            self.reset(done)
        return Step(self.observe(), reward, terminated, done_ids, final_obs)
