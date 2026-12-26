"""Camera poses for map previews: four from outside and one flight inside."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .generate import cell_index, free_cells, low_corner
from .obstacle_map import ObstacleMap

# Walls between each camera and the room are left out; their outline stays.
HIDDEN_WALLS = {"corner": ("west", "south", "ceiling"), "back": ("east", "north", "ceiling"),
                "side": ("south",), "top": ("ceiling",), "fly": ()}
VERTICAL_FOV_DEG = {"corner": 40, "back": 40, "side": 32, "top": 32, "fly": 80}
FLY_SPEED_MPS = 3.0

Pose = tuple[tuple, tuple, tuple]  # eye, target, up


def camera_poses(room: ObstacleMap, view: str, num_frames: int, fps: int) -> list[Pose]:
    """One pose per frame. fly may return fewer, when its route ends first."""
    if view != "fly":
        return [_outside_pose(view, room.size_m)] * num_frames
    route = plan_route(room, FLY_SPEED_MPS / fps, FLY_SPEED_MPS * (num_frames / fps + 2))
    targets = gaussian_filter1d(route, fps / 2, axis=0, mode="nearest")[fps:]  # 1 s ahead
    return [(tuple(eye), tuple(target), (0, 0, 1))
            for eye, target in zip(route[:num_frames].tolist(), targets.tolist())]


def _outside_pose(view: str, size_m: np.ndarray) -> Pose:
    x, y, z = size_m.tolist()
    if view in ("corner", "back"):
        sign = -1 if view == "corner" else 1
        return (sign * 1.3 * x, sign * 1.65 * y, z / 2 + 1.1 * x), (0, 0, 0.42 * z), (0, 0, 1)
    if view == "side":
        return (0, -2.5 * y, z / 2), (0, 0, z / 2), (0, 0, 1)
    return (0, 0, z + 1.95 * y), (0, 0, 0), (0, 1, 0)


def plan_route(room: ObstacleMap, step_m: float, length_m: float,
               cell_m: float = 0.5) -> np.ndarray:
    """Smoothed shortest route [K, 3] from point to point, sampled every step_m.

    It ends at the first point at which it is at least length_m long, or at the last point.
    """
    is_free = free_cells(room, margin_m=0.6, cell_m=cell_m)
    index = np.arange(is_free.size).reshape(is_free.shape)
    rows, columns, lengths = [], [], []
    moves = [m for m in np.ndindex(3, 3, 3) if m > (1, 1, 1)]
    for move in np.array(moves) - 1:
        here = tuple(slice(max(0, -d), n - max(0, d)) for d, n in zip(move, is_free.shape))
        there = tuple(slice(max(0, d), n - max(0, -d)) for d, n in zip(move, is_free.shape))
        both = is_free[here] & is_free[there]
        rows.append(index[here][both])
        columns.append(index[there][both])
        lengths.append(np.full(both.sum(), np.linalg.norm(move) * cell_m))
    graph = coo_matrix((np.concatenate(lengths), (np.concatenate(rows), np.concatenate(columns))),
                       shape=(is_free.size, is_free.size)).tocsr()

    straight = np.cumsum(np.linalg.norm(np.diff(room.points, axis=0), axis=1))
    stops = room.points[:np.searchsorted(straight, length_m) + 2]
    nodes = index[tuple(cell_index(room, stops, cell_m).T)]
    cells = []
    for begin, end in zip(nodes, nodes[1:]):
        _, previous = dijkstra(graph, directed=False, indices=begin, return_predecessors=True)
        leg = [end]
        while leg[-1] != begin:
            leg.append(previous[leg[-1]])
            if leg[-1] < 0:
                raise ValueError(f"{room.name}: no route between points at {cell_m} m resolution")
        cells += leg[::-1]
    points = (np.stack(np.unravel_index(cells, is_free.shape), 1) + 0.5) * cell_m + low_corner(room)
    points = gaussian_filter1d(points, 1.5, axis=0, mode="nearest")
    travelled = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    wanted = np.arange(0, travelled[-1], step_m)
    return np.stack([np.interp(wanted, travelled, points[:, k]) for k in range(3)], 1)
