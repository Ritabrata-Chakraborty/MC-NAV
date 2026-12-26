"""Place points and blocks at random so that nothing overlaps and all points are connected."""

import math
from dataclasses import asdict

import numpy as np
from scipy import ndimage

from .config import MapConfig
from .obstacle_map import DynamicBlocks, ObstacleMap

SPOTS_PER_BATCH = 100
MAX_BATCHES = 200
MAX_LAYOUTS = 5


class MapError(ValueError):
    """The settings do not allow a valid map."""


def generate_map(config: MapConfig, seed: int, name: str = "map") -> ObstacleMap:
    """The same config and seed always give the same map. Raises MapError if none fits."""
    for layout in range(MAX_LAYOUTS):
        try:
            obstacle_map = _Builder(config, np.random.default_rng([seed, layout])).build(name, seed)
        except MapError as error:
            problem = str(error)
            continue
        if is_reachable(obstacle_map):
            return obstacle_map
        problem = "some point is unreachable; lower the density"
    raise MapError(f"{name}: {MAX_LAYOUTS} layouts failed, the last because {problem}")


# ── Checks ───────────────────────────────────────────────────────────────────
def box_gaps(low: np.ndarray, high: np.ndarray, other_low: np.ndarray,
             other_high: np.ndarray) -> np.ndarray:
    """Largest per-axis gap [A, B] between two sets of boxes; negative means overlap."""
    return np.maximum(other_low - high[:, None], low[:, None] - other_high).max(-1)


def free_cells(obstacle_map: ObstacleMap, margin_m: float, cell_m: float) -> np.ndarray:
    """Grid [X, Y, Z] of cells that stay margin_m away from everything at all times.

    Cell (0, 0, 0) is at the low corner of the room; see cell_index.
    """
    axes = [(np.arange(round(side / cell_m)) + 0.5) * cell_m for side in obstacle_map.size_m]
    edges = [(a > margin_m) & (a < side - margin_m) for a, side in zip(axes, obstacle_map.size_m)]
    is_free = edges[0][:, None, None] & edges[1][None, :, None] & edges[2][None, None, :]

    static_half = obstacle_map.static_size / 2
    swept_low, swept_high = obstacle_map.dynamic.swept()
    lows = np.vstack([obstacle_map.static_center - static_half, swept_low]) - margin_m
    highs = np.vstack([obstacle_map.static_center + static_half, swept_high]) + margin_m
    corner = low_corner(obstacle_map)
    for low, high in zip(lows - corner, highs - corner):
        spans = (slice(*np.searchsorted(a, (lo, hi))) for a, lo, hi in zip(axes, low, high))
        is_free[tuple(spans)] = False
    return is_free


def low_corner(obstacle_map: ObstacleMap) -> np.ndarray:
    return np.array([*-obstacle_map.size_m[:2] / 2, 0.0])


def cell_index(obstacle_map: ObstacleMap, points: np.ndarray, cell_m: float) -> np.ndarray:
    """Grid index [N, 3] of each point [N, 3]."""
    return ((points - low_corner(obstacle_map)) / cell_m).astype(int)


def is_reachable(obstacle_map: ObstacleMap, margin_m: float = 0.5, cell_m: float = 0.25) -> bool:
    """True if a path with margin_m to spare joins all points, waiting for no moving block."""
    region, _ = ndimage.label(free_cells(obstacle_map, margin_m, cell_m), np.ones((3, 3, 3)))
    found = region[tuple(cell_index(obstacle_map, obstacle_map.points, cell_m).T)]
    return bool(found[0] > 0 and (found == found[0]).all())


# ── Placement ────────────────────────────────────────────────────────────────
class _Builder:
    """Works with the room's low corner at the origin; build() moves it to the floor center.

    Moving blocks reserve all the space they ever use, so nothing can meet later.
    """

    def __init__(self, config: MapConfig, rng: np.random.Generator) -> None:
        self.config, self.rng = config, rng
        self.room = np.array(config.size_m)
        self.filled = 0.0  # m^3
        self.count = 0
        self.low, self.high = np.empty((256, 3)), np.empty((256, 3))

    def build(self, name: str, seed: int) -> ObstacleMap:
        cfg = self.config
        points = self._place_points()
        target = cfg.density * self.room.prod()
        odds = np.array(cfg.kind_odds) / sum(cfg.kind_odds)
        blocks: list[dict] = []
        while self.filled < target * cfg.dynamic_share:
            kind = self.rng.choice(3, p=odds)
            blocks.append(self._add_dynamic(is_moving=kind != 1, is_resizing=kind != 0))
        num_reserved = self.count
        while self.filled < target:
            widths = self.rng.choice(cfg.pillar_widths_m, 2)
            size = self.rng.permutation([*widths, self.rng.uniform(*cfg.pillar_length_m)])
            self._place(size, size.prod())

        shift = np.array([*self.room[:2] / 2, 0.0])
        low, high = self.low[num_reserved:self.count], self.high[num_reserved:self.count]
        dynamic = _stack_blocks(blocks)
        dynamic.path_start -= shift
        dynamic.path_end -= shift
        return ObstacleMap(name, seed, self.room, (low + high) / 2 - shift, high - low, dynamic,
                           points - shift, cfg.loop_s, asdict(cfg))

    def _place_points(self) -> np.ndarray:
        """Points [K, 3], each with its own reserved zone."""
        cfg = self.config
        half = cfg.zone_m / 2
        margin = cfg.clearance_m + half
        points = np.empty((0, 3))
        for _ in range(10_000):
            if len(points) == cfg.num_points:
                return points
            point = self.rng.uniform(margin, self.room - margin)
            is_far = np.linalg.norm(points - point, axis=1) >= cfg.point_spacing_m
            has_gap = np.abs(points - point).max(1) >= cfg.zone_m + cfg.clearance_m
            if (is_far & has_gap).all():
                points = np.vstack([points, point])
                self._reserve(point - half, point + half)
        raise MapError("no space for the points; lower num_points or point_spacing_m")

    def _add_dynamic(self, is_moving: bool, is_resizing: bool) -> dict:
        cfg, rng = self.config, self.rng
        if is_resizing or rng.random() < 0.5:
            shape = [cfg.slab_thickness_m, rng.uniform(*cfg.slab_width_m), cfg.slab_length_m]
        else:
            shape = [*[rng.uniform(*cfg.rod_width_m)] * 2, cfg.rod_length_m]
        size_max = rng.permutation(shape)
        size_min = size_max.copy()
        if is_resizing:  # the thin side stays
            size_min[size_max > cfg.slab_thickness_m] *= rng.uniform(*cfg.shrink, 2)

        shift, path_period = np.zeros(3), cfg.loop_s
        if is_moving:
            # clearance_m stays free, or a block touching one wall could nearly touch the other.
            longest = np.minimum(cfg.travel_m[1], self.room - size_max - cfg.clearance_m)
            axes = np.flatnonzero(longest >= cfg.travel_m[0])
            if not len(axes):
                raise MapError("the room is too small for travel_m")
            axis = rng.choice(axes)
            shift[axis] = rng.uniform(cfg.travel_m[0], longest[axis])
            there_and_back = 2 * shift[axis]
            path_period = self._period(there_and_back / cfg.speed_mps[1],
                                       there_and_back / cfg.speed_mps[0])
        first = self._place(size_max + shift, size_max.prod()) + size_max / 2
        return {"path_start": first, "path_end": first + shift,
                "size_min": size_min, "size_max": size_max,
                "path_period_s": path_period, "path_phase": rng.random(),
                "resize_period_s": self._period(*cfg.resize_period_s),
                "resize_phase": rng.random()}

    def _period(self, shortest_s: float, longest_s: float) -> float:
        """A random period in the range that fits a whole number of times into loop_s."""
        loop_s = self.config.loop_s
        fewest, most = math.ceil(loop_s / longest_s), math.floor(loop_s / shortest_s)
        if most < max(fewest, 1):
            raise MapError("loop_s is too short for the speeds or resize periods")
        return loop_s / self.rng.integers(max(fewest, 1), most + 1)

    def _place(self, size: np.ndarray, volume: float) -> np.ndarray:
        """Reserve a free spot and return its low corner. volume is what the block itself fills."""
        gap = self.config.clearance_m
        for _ in range(MAX_BATCHES):
            low = self.rng.uniform(0, self.room - size, (SPOTS_PER_BATCH, 3))
            # Push blocks against a wall they nearly touch, so walls get no empty lane.
            low = np.where(low < gap, 0, low)
            low = np.where(self.room - low - size < gap, self.room - size, low)
            taken = self.low[:self.count], self.high[:self.count]
            is_clear = (box_gaps(low, low + size, *taken) >= gap).all(1)
            if is_clear.any():
                spot = low[is_clear.argmax()]
                self._reserve(spot, spot + size)
                self.filled += volume
                return spot
        raise MapError(f"the room is full at density {self.filled / self.room.prod():.3f}, below "
                       f"the requested {self.config.density}; lower density or clearance_m")

    def _reserve(self, low: np.ndarray, high: np.ndarray) -> None:
        if self.count == len(self.low):
            self.low = np.vstack([self.low, np.empty_like(self.low)])
            self.high = np.vstack([self.high, np.empty_like(self.high)])
        self.low[self.count], self.high[self.count] = low, high
        self.count += 1


def _stack_blocks(blocks: list[dict]) -> DynamicBlocks:
    if blocks:
        return DynamicBlocks(**{key: np.array([b[key] for b in blocks]) for key in blocks[0]})
    points = [np.empty((0, 3)) for _ in range(4)]
    return DynamicBlocks(*points, *[np.empty(0) for _ in range(4)])
