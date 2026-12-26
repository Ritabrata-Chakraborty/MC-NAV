"""The map every simulator reads: static boxes, dynamic boxes and points, saved as JSON."""

import json
from dataclasses import asdict, dataclass, fields
from itertools import product
from pathlib import Path

import numpy as np

FORMAT = 2


@dataclass
class DynamicBlocks:
    """M blocks that move back and forth between two places and may change size."""

    path_start: np.ndarray  # [M, 3] center
    path_end: np.ndarray  # [M, 3]; equal to path_start if the block does not move
    size_min: np.ndarray  # [M, 3]
    size_max: np.ndarray  # [M, 3]; equal to size_min if the block does not resize
    path_period_s: np.ndarray  # [M] there and back
    path_phase: np.ndarray  # [M] in [0, 1)
    resize_period_s: np.ndarray  # [M]
    resize_phase: np.ndarray  # [M] in [0, 1)

    def __len__(self) -> int:
        return len(self.path_start)

    @property
    def is_moving(self) -> np.ndarray:
        return (self.path_start != self.path_end).any(1)

    @property
    def is_resizing(self) -> np.ndarray:
        return (self.size_min != self.size_max).any(1)

    def state(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Centers and full sizes [M, 3] at a given time."""
        phase = (self.path_phase + time_s / self.path_period_s) % 1.0
        travelled = 1 - np.abs(2 * phase - 1)
        angle = 2 * np.pi * (self.resize_phase + time_s / self.resize_period_s)
        grown = 0.5 - 0.5 * np.cos(angle)
        center = self.path_start + (self.path_end - self.path_start) * travelled[:, None]
        return center, self.size_min + (self.size_max - self.size_min) * grown[:, None]

    def parts(self) -> tuple[np.ndarray, np.ndarray]:
        """Owner block [P] and signs [P, 3] of the fixed-size boxes that draw every block.

        Simulators cannot rescale a solid shape while running. Equal boxes of size_min that slide
        apart along each changing axis form one exact cuboid up to twice that size.
        """
        signs = [list(product(*[(-1, 1) if a != b else (0,) for a, b in zip(low, high)]))
                 for low, high in zip(self.size_min, self.size_max)]
        owner = np.repeat(np.arange(len(self)), [len(s) for s in signs])
        return owner, np.array([sign for s in signs for sign in s], dtype=float).reshape(-1, 3)

    def part_centers(self, time_s: float, owner: np.ndarray, signs: np.ndarray) -> np.ndarray:
        """Centers [P, 3] of the boxes from parts() at a given time."""
        center, size = self.state(time_s)
        return center[owner] + signs * ((size - self.size_min) / 2)[owner]

    def swept(self) -> tuple[np.ndarray, np.ndarray]:
        """Low and high corners [M, 3] of all the space each block ever uses."""
        low = np.minimum(self.path_start, self.path_end) - self.size_max / 2
        return low, np.maximum(self.path_start, self.path_end) + self.size_max / 2


@dataclass
class ObstacleMap:
    """Origin at the middle of the floor, z up, meters. Boxes are axis aligned."""

    name: str
    seed: int
    size_m: np.ndarray  # [3]
    static_center: np.ndarray  # [N, 3]
    static_size: np.ndarray  # [N, 3]
    dynamic: DynamicBlocks
    points: np.ndarray  # [K, 3], free at all times and connected to each other
    loop_s: float  # the motion repeats after this time
    config: dict  # settings that made the map

    def boxes(self, time_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Centers and sizes of all blocks at a given time, static ones first."""
        center, size = self.dynamic.state(time_s)
        return np.vstack([self.static_center, center]), np.vstack([self.static_size, size])

    def pairs(self, min_distance_m: float) -> np.ndarray:
        """Indices [P, 2] of every two points at least min_distance_m apart, each pair once."""
        first, second = np.triu_indices(len(self.points), 1)
        distance = np.linalg.norm(self.points[first] - self.points[second], axis=1)
        return np.stack([first, second], 1)[distance >= min_distance_m]

    def sample_route(self, rng: np.random.Generator,
                     min_distance_m: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
        """A random start [3] and goal [3] for one run, at least min_distance_m apart."""
        pairs = self.pairs(min_distance_m)
        if not len(pairs):
            raise ValueError(f"{self.name}: no two points are {min_distance_m} m apart")
        start, goal = self.points[rng.permutation(rng.choice(pairs))]
        return start, goal

    def density(self) -> float:
        """Share of the room filled, counting resizing blocks at full size."""
        filled = self.static_size.prod(1).sum() + self.dynamic.size_max.prod(1).sum()
        return float(filled / self.size_m.prod())

    def save(self, path: Path) -> None:
        data = {"format": FORMAT} | asdict(self)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, default=lambda array: array.tolist()) + "\n")

    @classmethod
    def load(cls, path: Path) -> "ObstacleMap":
        data = json.loads(path.read_text())
        if data.pop("format", None) != FORMAT:
            raise ValueError(f"{path} is not a version {FORMAT} map")
        data["dynamic"] = blocks_from_dict(data["dynamic"])
        for key in ("static_center", "static_size", "points"):
            data[key] = np.array(data[key], dtype=float).reshape(-1, 3)
        data["size_m"] = np.array(data["size_m"], dtype=float)
        return cls(**data)


def blocks_from_dict(data: dict) -> DynamicBlocks:
    """Rebuild the arrays of DynamicBlocks, keeping their shape when there are no blocks."""
    vectors = {"path_start", "path_end", "size_min", "size_max"}
    return DynamicBlocks(**{
        f.name: np.array(data[f.name], dtype=float).reshape((-1, 3) if f.name in vectors else -1)
        for f in fields(DynamicBlocks)})
