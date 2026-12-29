"""Colors (RGB) of the drawn maps."""

import numpy as np

from .obstacle_map import DynamicBlocks

FLOOR = (0.85, 0.85, 0.83)
WALL = (0.45, 0.58, 0.8)
STANDING, FLOATING = (0.35, 0.36, 0.38), (0.62, 0.66, 0.74)
MOVING, RESIZING, BOTH = (0.1, 0.65, 0.6), (0.95, 0.45, 0.05), (0.6, 0.25, 0.8)


def static_colors(low_z: np.ndarray) -> list[tuple]:
    """Blocks standing on the floor are darker than floating ones."""
    return [STANDING if z < 1e-6 else FLOATING for z in low_z]


def dynamic_colors(blocks: DynamicBlocks) -> list[tuple]:
    return [BOTH if moves and resizes else RESIZING if resizes else MOVING
            for moves, resizes in zip(blocks.is_moving, blocks.is_resizing)]
