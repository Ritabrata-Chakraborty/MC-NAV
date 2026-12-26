"""Parameters of one random map. Lengths in m, times in s."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MapConfig:
    """Block sizes default to those of the D-NAV Isaac maps (src/dnav/dnav_world.py)."""

    # Inner size of the closed room; its solid walls, floor and ceiling stand outside it
    size_m: tuple[float, float, float] = (40.0, 40.0, 40.0)

    # Share of the room filled by all blocks, counting resizing blocks at full size
    density: float = 0.03
    dynamic_share: float = 0.25  # part of that volume in moving or resizing blocks
    kind_odds: tuple[float, float, float] = (1.0, 1.0, 1.0)  # moving, resizing, both
    clearance_m: float = 1.0  # smallest gap between blocks and points

    # Static pillars, lying along any axis
    pillar_widths_m: tuple[float, ...] = (0.4, 0.8)
    pillar_length_m: tuple[float, float] = (1.0, 6.0)

    # Moving blocks: thin slabs or square rods. Resizing blocks are always slabs.
    slab_thickness_m: float = 0.375
    slab_width_m: tuple[float, float] = (1.0, 3.0)
    slab_length_m: float = 4.0
    rod_width_m: tuple[float, float] = (0.25, 1.0)
    rod_length_m: float = 5.0

    # Motion. Every period divides loop_s, so the whole map repeats without a jump.
    travel_m: tuple[float, float] = (3.0, 7.0)
    speed_mps: tuple[float, float] = (0.5, 1.0)
    shrink: tuple[float, float] = (0.5, 0.65)  # smallest size as a share of the full size
    resize_period_s: tuple[float, float] = (5.0, 10.0)
    loop_s: float = 60.0

    # Points. Any two of them can be the start and goal of a run; see ObstacleMap.sample_route.
    num_points: int = 50
    zone_m: float = 1.0  # side of the free cube around each point
    point_spacing_m: float = 4.0  # smallest distance between two points

    def __post_init__(self) -> None:
        if not 0 <= self.density < 1 or not 0 <= self.dynamic_share <= 1:
            raise ValueError("density must be in [0, 1) and dynamic_share in [0, 1]")
        if min(self.kind_odds) < 0 or sum(self.kind_odds) <= 0:
            raise ValueError("kind_odds must be non-negative with a positive sum")
        if self.shrink[0] < 0.5 or self.shrink[1] > 1:
            raise ValueError("shrink must stay in [0.5, 1]; Gazebo cannot draw a larger change")
        if self.num_points < 2 or self.clearance_m < 0 or self.zone_m <= 0:
            raise ValueError("need num_points >= 2, clearance_m >= 0 and zone_m > 0")
        longest = max(self.pillar_length_m[1], self.slab_length_m, self.rod_length_m)
        shortest_side = longest + self.clearance_m
        if min(self.size_m) < shortest_side:
            raise ValueError(f"every room side must be at least {shortest_side} m, the longest "
                             "block plus clearance_m")
