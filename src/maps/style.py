"""Colors (RGB), walls and room outline shared by every simulator."""

import numpy as np

from .obstacle_map import DynamicBlocks

FLOOR = (0.85, 0.85, 0.83)
WALL = (0.45, 0.58, 0.8)
EDGE = (0.1, 0.2, 0.55)
STANDING, FLOATING = (0.35, 0.36, 0.38), (0.62, 0.66, 0.74)
MOVING, RESIZING, BOTH = (0.1, 0.65, 0.6), (0.95, 0.45, 0.05), (0.6, 0.25, 0.8)
POINT = (0.95, 0.75, 0.05)
MARKER_RADIUS_M = 0.5
WALL_THICKNESS_M = 0.2


def static_colors(low_z: np.ndarray) -> list[tuple]:
    """Blocks standing on the floor are darker than floating ones."""
    return [STANDING if z < 1e-6 else FLOATING for z in low_z]


def dynamic_colors(blocks: DynamicBlocks) -> list[tuple]:
    return [BOTH if moves and resizes else RESIZING if resizes else MOVING
            for moves, resizes in zip(blocks.is_moving, blocks.is_resizing)]


def wall_boxes(size_m: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Center and size of the floor, ceiling and four walls, all outside the free space."""
    x, y, z = size_m
    t = WALL_THICKNESS_M
    slab = (x + 2 * t, y + 2 * t, t)
    boxes = {"floor": ((0, 0, -t / 2), slab), "ceiling": ((0, 0, z + t / 2), slab)}
    for name, sign in (("east", 1), ("west", -1)):
        boxes[name] = ((sign * (x + t) / 2, 0, z / 2), (t, y + 2 * t, z))
    for name, sign in (("north", 1), ("south", -1)):
        boxes[name] = ((0, sign * (y + t) / 2, z / 2), (x, t, z))
    return {name: (np.array(c, float), np.array(s, float)) for name, (c, s) in boxes.items()}


def edge_boxes(size_m: np.ndarray, width_m: float = 0.3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Center and size of the room's top rim and corner posts, drawn to show its outline."""
    x, y, z = size_m
    w, half_x, half_y = width_m, x / 2 + WALL_THICKNESS_M, y / 2 + WALL_THICKNESS_M
    rim = [((0, sign * half_y, z), (2 * half_x + w, w, w)) for sign in (1, -1)]
    rim += [((sign * half_x, 0, z), (w, 2 * half_y + w, w)) for sign in (1, -1)]
    posts = [((sx * half_x, sy * half_y, z / 2), (w, w, z)) for sx in (1, -1) for sy in (1, -1)]
    return [(np.array(c, float), np.array(s, float)) for c, s in rim + posts]
