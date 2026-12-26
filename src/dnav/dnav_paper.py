"""D-NAV's lidar observation and encoder as the paper describes them, adapted to 3-D cubes.

Top-3 bins and 3 frames come from the paper; where it gives no value, the released code's is
used. Assumptions and adaptations are marked where they are made.
"""

import math

import torch
from torch import Tensor, nn

from config import TaskConfig
from src.dnav.dnav_policy import make_mlp
from src.env import acro
from src.env.cube_world import Boxes, CubeWorld

H_CELLS, V_CELLS = 36, 6  # released code, here over the whole sphere
H_BINS, V_BINS = 6, 2  # paper: "m = 6, n = 2"
VERTICAL_ROUTE_M = 1e-3  # a shorter horizontal start-to-goal line gives no direction


# ── Observation ──────────────────────────────────────────────────────────────
def sphere_rays(count: int, device: str) -> Tensor:
    """Unit directions [count, 3] spread evenly over the sphere (Fibonacci lattice)."""
    index = torch.arange(count, device=device, dtype=torch.double) + 0.5
    z = 1 - 2 * index / count
    angle = math.pi * (1 + math.sqrt(5)) * index
    radius = (1 - z**2).sqrt()
    return torch.stack([radius * angle.cos(), radius * angle.sin(), z], -1).float()


def goal_frame(direction: Tensor) -> Tensor:
    """Rows are the goal-frame axes: x along the horizontal start-to-goal line, z up."""
    length = direction[:, :2].norm(dim=1, keepdim=True)
    east = torch.tensor([1.0, 0.0], device=direction.device)
    x = torch.where(length > VERTICAL_ROUTE_M, direction[:, :2] / length.clamp_min(1e-9), east)
    frame = torch.zeros(len(x), 3, 3, device=x.device)
    frame[:, 0, :2] = x
    frame[:, 1, 0], frame[:, 1, 1] = -x[:, 1], x[:, 0]
    frame[:, 2, 2] = 1
    return frame


class Observer:
    """Aligned lidar frames as depth grids plus points of the most changed bins."""

    def __init__(self, task: TaskConfig, num_envs: int, device: str) -> None:
        self.task = task
        self.rays = sphere_rays(task.num_rays, device)  # goal frame, so tilting changes nothing
        # Ring buffers of the last scans: distance along each ray, inf for a miss, and position.
        stored = (task.num_frames - 1) * task.frame_gap + 1
        self.dist = torch.zeros(num_envs, stored, task.num_rays, device=device)
        self.origin = torch.zeros(num_envs, stored, 3, device=device)
        self.newest = torch.zeros(num_envs, dtype=torch.long, device=device)  # last scan
        self.ages = torch.arange(task.num_frames, device=device) * task.frame_gap
        self.age = torch.zeros_like(self.newest)  # scans in this episode, up to stored - 1

    def _grid(self, points: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Minimum distance per cell [N, F, H, V] and each point's bin."""
        dist = points.norm(dim=-1).clamp_min(1e-6)
        azimuth = torch.atan2(points[..., 1], points[..., 0])
        elevation = torch.asin((points[..., 2] / dist).clamp(-1, 1))
        u = ((azimuth / (2 * math.pi) + 0.5) * H_CELLS).long().clamp(0, H_CELLS - 1)
        v = ((elevation / math.pi + 0.5) * V_CELLS).long().clamp(0, V_CELLS - 1)
        far = self.task.sense_range_m
        grid = torch.full((*points.shape[:2], H_CELLS * V_CELLS), far, device=points.device)
        grid.scatter_reduce_(2, u * V_CELLS + v, torch.where(mask, dist, far), "amin")
        bins = (u // (H_CELLS // H_BINS)) * V_BINS + v // (V_CELLS // V_BINS)
        return grid.unflatten(2, (H_CELLS, V_CELLS)), bins

    def _select(self, grid: Tensor) -> Tensor:
        """Indices [N, K] of the bins whose cells changed most (equations 6 and 7)."""
        change = (grid[:, 1:] - grid[:, :-1]).abs().sum(1)
        blocks = change.view(-1, H_BINS, H_CELLS // H_BINS, V_BINS, V_CELLS // V_BINS)
        return blocks.amax((2, 4)).flatten(1).topk(self.task.num_bins, dim=1).indices

    def _sample(self, points: Tensor, mask: Tensor, bins: Tensor, chosen: Tensor) -> Tensor:
        """The points nearest each bin's centroid [N, K, F, S, 3], zero padded."""
        out = []
        for k in range(self.task.num_bins):
            inside = mask & (bins == chosen[:, k, None, None])
            count = inside.sum(-1, keepdim=True).clamp_min(1)
            center = (points * inside[..., None]).sum(2) / count
            dist = torch.where(inside, (points - center[:, :, None]).norm(dim=-1), math.inf)
            value, index = dist.topk(self.task.num_points, dim=-1, largest=False)
            picked = points.gather(2, index[..., None].expand(-1, -1, -1, 3))
            out.append(torch.where(value.isinf()[..., None], 0.0, picked))
        return torch.stack(out, 1)

    def observe(self, world: CubeWorld, boxes: Boxes, pos: Tensor, frame: Tensor,
                ids: Tensor) -> tuple[Tensor, Tensor]:
        """Scan for drones ids among boxes, the blocks around them; pos and frame hold all drones.

        Returns inverse depth [M, F, H, V] and bin points [M, K, F, S, 3].
        """
        pos, frame, reach = pos[ids], frame[ids], self.task.sense_range_m
        stored, age = self.dist.shape[1], self.age[ids]
        newest = (self.newest[ids] + 1) % stored
        self.dist[ids, newest] = world.scan(boxes, pos, self.rays @ frame, reach)
        self.origin[ids, newest] = pos
        self.newest[ids], self.age[ids] = newest, (age + 1).clamp_max(stored - 1)

        # Newest first. A young episode repeats its first scan in place of older ones.
        frames = ids[:, None], (newest[:, None] - self.ages.minimum(age[:, None])) % stored
        shift = torch.einsum("nij,nfj->nfi", frame, self.origin[frames] - pos[:, None])
        dist = self.dist[frames]
        mask = dist.isfinite()
        points = self.rays * torch.where(mask, dist, 0.0)[..., None] + shift[:, :, None]
        grid, bins = self._grid(points, mask)
        return 1 - grid / reach, self._sample(points, mask, bins, self._select(grid))


# ── Encoder ──────────────────────────────────────────────────────────────────
class Encoder(nn.Module):
    """D-NAV's features with the released layer sizes; width scales the fully connected trunk."""

    def __init__(self, task: TaskConfig, width: int) -> None:
        super().__init__()
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(task.num_frames, 16, (5, 3), padding=(2, 1)), nn.ELU(),
            nn.Conv2d(16, 16, (5, 3), stride=(2, 1), padding=(2, 1)), nn.ELU(),
            nn.Conv2d(16, 16, (5, 3), stride=(2, 2), padding=(2, 1)), nn.ELU(),
            nn.Flatten(), nn.Linear(432, width), nn.LayerNorm(width))
        self.point_encoder = make_mlp([3, 32, 8])
        self.diff_mlp = make_mlp([8 * task.num_frames, 64, 8])
        self.state_encoder = make_mlp([acro.STATE_DIM + int(task.deadline_terminal), 32])
        self.trunk = make_mlp([width + 16 * task.num_bins + 32, 2 * width, width])

    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        each = self.point_encoder(obs["points"]).amax(3)  # [B, K, F, 8]
        local = torch.cat([each[:, :, 0], self.diff_mlp(each.flatten(2))], -1).flatten(1)
        return self.trunk(torch.cat([self.depth_encoder(obs["depth"]), local,
                                     self.state_encoder(obs["state"])], -1))
