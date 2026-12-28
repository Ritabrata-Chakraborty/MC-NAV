"""All parameters: task, reward, PPO, methods, maps and curriculum."""

from dataclasses import dataclass
from pathlib import Path

from src.maps.config import MapConfig

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "iter-3"

# ── Reward channels ──────────────────────────────────────────────────────────
CHANNELS = ("goal", "safety", "effort")


# ── Task: thrust and body-rate flight ────────────────────────────────────────
@dataclass(frozen=True)
class TaskConfig:
    """Flight, sensing and reward settings, identical for every method."""

    dt_s: float = 0.02
    physics_steps: int = 4  # rate controller, rotors and rigid body at 200 Hz
    max_steps: int = 1000  # 20 s; the time left is observed, so running out is a terminal state
    max_rates_rps: tuple[float, float, float] = (10.0, 10.0, 3.0)  # roll, pitch, yaw

    # Lidar: one ray per cell of a sphere grid, then the nearest of each pool x pool cells
    sense_range_m: float = 10.0
    ray_grid: tuple[int, int] = (36, 72)  # elevation, azimuth: 5 degrees
    pool: int = 2
    frame_gap: int = 6  # the older frame is 0.12 s old

    goal_radius_m: float = 0.5
    min_route_m: float = 15.0
    body_radius_m: float = 0.27  # the body is a disc: arm 0.17 m plus rotor 0.1 m
    body_half_height_m: float = 0.06

    # Reward
    progress: float = 1.0  # per m closer to the goal
    paid_speed_mps: float = 1000.0  # approaching faster than this earns nothing more
    goal_reward: float = 10.0
    hit_cost: float = 10.0
    timeout_cost: float = 0.0
    near_m: float = 0.6
    near_cost: float = 2.0  # per s at contact, falling to 0 at near_m
    closing_cost: float = 0.0  # per m/s above the speed that can still stop, per s
    brake_mps2: float = 10.0
    change_cost: float = 0.01  # per step, times the squared change of the action
    rate_cost: float = 0.002  # per step, times the squared commanded rates as a share of the limit


# ── PPO ──────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class PPOConfig:
    """Learner settings shared by every method."""

    num_envs: int = 4096
    rollout_steps: int = 24
    updates: int = 2000
    epochs: int = 4
    minibatches: int = 8
    learning_rate: float = 5e-4  # start; then follows target_kl within lr_range
    lr_range: tuple[float, float] = (2e-5, 1e-3)
    target_kl: float = 0.01
    clip_ratio: float = 0.2
    entropy_coef: float = 1e-3
    init_std: float = 0.5
    min_std: float = 0.05
    gamma: float = 0.995
    gae_lambda: float = 0.95
    max_grad_norm: float = 1.0


# ── Methods ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class MethodConfig:
    """is_decomposed: one critic per reward channel, with their advantages summed."""

    is_decomposed: bool = False


METHODS = {"single": MethodConfig(), "mc_sum": MethodConfig(is_decomposed=True)}

# ── Obstacle maps (src/env/make_maps.py) ─────────────────────────────────────
# 40 m cubes with moving, resizing and moving-and-resizing blocks. mixed_09 is 0.9% full.
MAPS = {f"mixed_{k:02d}": MapConfig(density=k / 1000) for k in range(9, 37, 3)}
MAPS_DIR = ROOT / "maps"
# Map seeds are offset + position in MAPS. "test" stays unused until the methods are final.
MAP_SEEDS = {"train": range(0, 80, 10), "dev": range(1000, 1020, 10), "test": range(2000, 2040, 10)}
ROUTES_PER_MAP = 32  # of an evaluation; the first 8 are the routes of iterations 1 and 2


def map_names(split: str) -> list[tuple[int, str]]:
    """(density level, folder name) of every map in a split, sparsest first."""
    return [(level, f"{name}_s{offset + level}")
            for level, name in enumerate(MAPS) for offset in MAP_SEEDS[split]]


# ── Curriculum ───────────────────────────────────────────────────────────────
START_LEVELS = 2  # densities open from the start
UNLOCK_SUCCESS = 0.6  # success on the densest open level that opens the next one
