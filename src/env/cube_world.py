"""Many saved cube maps (src/maps) as batched tensors: motion, routes, lidar and clearance."""

import math

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

import config as Config
from src.maps.obstacle_map import ObstacleMap

FAR_M = 1e6  # padding boxes sit here
SURFACES = ("static", "moving", "room")  # columns of a clearance
Boxes = tuple[Tensor, Tensor]  # centers and half sizes [N, B, 3]


def load_maps(split: str) -> tuple[list[int], list[ObstacleMap]]:
    """Density level and map for every map in the split."""
    names = Config.map_names(split)
    paths = [Config.MAPS_DIR / name / "map.json" for _, name in names]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} maps missing, e.g. {missing[0]}; "
                                f"run python -m src.env.make_maps --split {split}")
    return [level for level, _ in names], [ObstacleMap.load(p) for p in paths]


def clear_short_pairs(room: ObstacleMap, margin_m: float) -> np.ndarray:
    """Short point pairs with a straight corridor clear for every obstacle phase."""
    near, far = Config.SHORT_ROUTE_LENGTH_M
    pairs = room.pairs(near)
    ends = room.points[pairs]
    corner = np.array([-room.size_m[0] / 2, -room.size_m[1] / 2, 0])
    in_room = ((ends >= corner + margin_m)
               & (ends <= corner + room.size_m - margin_m)).all(axis=(1, 2))
    short = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) <= far
    pairs, ends = pairs[short & in_room], ends[short & in_room]

    swept_low, swept_high = room.dynamic.swept()
    low = np.vstack([room.static_center - room.static_size / 2, swept_low]) - margin_m
    high = np.vstack([room.static_center + room.static_size / 2, swept_high]) + margin_m
    start = ends[:, :1]
    delta = ends[:, 1:] - start
    parallel = delta == 0
    divisor = np.where(parallel, 1, delta)
    first, last = (low - start) / divisor, (high - start) / divisor
    entry = np.where(parallel, -np.inf, np.minimum(first, last)).max(axis=2)
    exit_ = np.where(parallel, np.inf, np.maximum(first, last)).min(axis=2)
    outside = (parallel & ((start < low) | (start > high))).any(axis=2)
    crosses = ~outside & (np.maximum(entry, 0) <= np.minimum(exit_, 1))
    return pairs[~crosses.any(axis=1)]


class CubeWorld:
    """Every drone flies alone in its own copy of a map, at its own time."""

    def __init__(self, maps: list[ObstacleMap], num_envs: int, device: str) -> None:
        from src.env import rays  # Isaac has to start first
        self.maps, self.device, self.rays = maps, device, rays
        if any((m.size_m != maps[0].size_m).any() for m in maps):
            raise ValueError("all maps must have the same room size")
        self.size_m = self._tensor(maps[0].size_m)
        self.static_center = self._pad([m.static_center for m in maps], FAR_M)
        self.static_half = self._pad([m.static_size / 2 for m in maps], 0.0)
        blocks = [m.dynamic for m in maps]
        fill = {"path_start": FAR_M, "path_end": FAR_M, "path_period_s": 1.0,
                "resize_period_s": 1.0}
        self.blocks = {key: self._pad([getattr(b, key) for b in blocks], fill.get(key, 0.0))
                       for key in vars(blocks[0])}
        self.points = self._pad([m.points for m in maps], 0.0)
        pairs = [m.pairs(Config.TaskConfig.min_route_m) for m in maps]
        if min(map(len, pairs)) == 0:
            raise ValueError("a map has no route of the required length")
        self.num_pairs = self._tensor([len(p) for p in pairs])
        self.pairs = self._pad(pairs, 0).long()
        self.map_id = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.time_s = torch.zeros(num_envs, device=device)

    def _tensor(self, values: object) -> Tensor:
        return torch.as_tensor(np.asarray(values), dtype=torch.float, device=self.device)

    def _pad(self, arrays: list[np.ndarray], fill: float) -> Tensor:
        """Stack arrays of different lengths into [maps, longest, ...]."""
        out = np.full((len(arrays), max(map(len, arrays)), *arrays[0].shape[1:]), fill)
        for row, array in zip(out, arrays):
            row[:len(array)] = array
        return self._tensor(out)

    # ── Routes ───────────────────────────────────────────────────────────────
    def enable_short_routes(self, task: Config.TaskConfig) -> None:
        """Cache feasible short routes for training on these maps only."""
        radius_m = math.hypot(task.body_radius_m, task.body_half_height_m)
        pairs = [clear_short_pairs(room, radius_m + task.near_m) for room in self.maps]
        if not any(map(len, pairs)):
            raise ValueError("the training maps have no clear short routes")
        self.num_short_pairs = self._tensor([len(p) for p in pairs])
        self.short_pairs = self._pad(pairs, 0).long()

    def sample_routes(self, map_id: Tensor, rng: torch.Generator) -> tuple[Tensor, Tensor]:
        """Random start and goal [N, 3], every allowed pair and direction equally likely."""
        u = torch.rand(2, len(map_id), generator=rng, device=self.device)
        pair = self.pairs[map_id, (u[0] * self.num_pairs[map_id]).long()]
        pair = torch.where(u[1, :, None] < 0.5, pair, pair.flip(1))
        return self.points[map_id, pair[:, 0]], self.points[map_id, pair[:, 1]]

    def sample_short_routes(self, map_id: Tensor, rng: torch.Generator,
                            share: float) -> tuple[Tensor, Tensor, Tensor]:
        """Mix clear short routes with the regular routes on the same sampled maps."""
        start, goal = self.sample_routes(map_id, rng)
        counts = self.num_short_pairs[map_id]
        pick, direction, choose_short = torch.rand(3, len(map_id), device=self.device, generator=rng)
        is_short = (choose_short < share) & (counts > 0)
        pair = self.short_pairs[map_id, (pick * counts).long()]
        pair = torch.where(direction[:, None] < 0.5, pair, pair.flip(1))
        return (torch.where(is_short[:, None], self.points[map_id, pair[:, 0]], start),
                torch.where(is_short[:, None], self.points[map_id, pair[:, 1]], goal), is_short)

    # ── Geometry ─────────────────────────────────────────────────────────────
    def boxes(self, ids: Tensor | slice = slice(None)) -> Boxes:
        """The blocks around drones ids now, static ones first (as ObstacleMap.boxes)."""
        which, time_s = self.map_id[ids], self.time_s[ids, None]
        b = {key: value[which] for key, value in self.blocks.items()}
        phase = (b["path_phase"] + time_s / b["path_period_s"]) % 1.0
        travelled = 1 - (2 * phase - 1).abs()
        angle = 2 * math.pi * (b["resize_phase"] + time_s / b["resize_period_s"])
        grown = 0.5 - 0.5 * angle.cos()
        center = b["path_start"] + (b["path_end"] - b["path_start"]) * travelled[..., None]
        size = b["size_min"] + (b["size_max"] - b["size_min"]) * grown[..., None]
        return (torch.cat([self.static_center[which], center], 1),
                torch.cat([self.static_half[which], size / 2], 1))

    def room_hit(self, origin: Tensor, direction: Tensor) -> Tensor:
        """Distance [N, R] to the floor, ceiling or wall for rays from inside the closed room."""
        d = torch.where(direction.abs() < 1e-8, 1e-8, direction)
        high = self.size_m * torch.tensor([0.5, 0.5, 1.0], device=self.device)
        low = high - self.size_m
        return ((torch.where(d > 0, high, low) - origin[:, None]) / d).amin(-1)

    def clearance(self, boxes: Boxes, pos: Tensor) -> Tensor:
        """Distance [N, 3] from the closest of the points [N, P, 3] to each of the SURFACES."""
        gap, count = self.rays.box_gaps(pos, *boxes), self.static_center.shape[1]
        room = torch.cat([self.size_m[:2] / 2 - pos[..., :2].abs(), pos[..., 2:],
                          self.size_m[2] - pos[..., 2:]], -1).amin(1)
        # The padding keeps maps without static or without moving blocks valid.
        return torch.stack([F.pad(part, (0, 1), value=FAR_M).amin(1)
                            for part in (gap[:, :count], gap[:, count:], room)], 1)

    def scan(self, boxes: Boxes, pos: Tensor, direction: Tensor, reach_m: float) -> Tensor:
        """Lidar distance [N, R] from pos [N, 3] along direction [N, R, 3], inf beyond reach_m."""
        block, _ = self.rays.trace(pos, direction, *boxes, reach_m)
        hit = torch.minimum(self.room_hit(pos, direction), block)
        return torch.where(hit <= reach_m, hit, math.inf)
