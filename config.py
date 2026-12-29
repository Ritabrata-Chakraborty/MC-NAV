"""All parameters: task, reward, settings, PPO, methods, maps and density schedule."""

from dataclasses import dataclass
from pathlib import Path

from src.maps.config import MapConfig

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

# ── Reward channels ──────────────────────────────────────────────────────────
CHANNELS = ("goal", "safety", "effort")  # effort is the cost of rough control


# ── Task: thrust and body-rate flight ────────────────────────────────────────
@dataclass(frozen=True)
class TaskConfig:
    """Flight, sensing and reward."""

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
    paid_speed_mps: float = 6.0  # approaching faster than this earns nothing more
    goal_reward: float = 10.0
    hit_cost: float = 10.0
    near_m: float = 0.6
    near_cost: float = 2.0  # per s at contact, falling to 0 at near_m
    change_cost: float = 0.1  # per step, times the squared change of the action
    rate_cost: float = 0.01  # per step, times the squared commanded rates as a share of the limit
    safety_weight: float = 1.0  # multiplies the whole safety channel
    effort_weight: float = 1.0  # multiplies the whole effort channel


# Reward presets, one for each way in which multiple critics could be useful
SETTINGS = {"normal": {}, "smooth": {"effort_weight": 3.0}, "fast": {"paid_speed_mps": 9.0}}


# ── PPO ──────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class PPOConfig:
    """Learner settings shared by every method."""

    num_envs: int = 4096
    rollout_steps: int = 24
    epochs: int = 4  # the actor may stop earlier, the critics never do
    minibatches: int = 8
    actor_lr: float = 5e-4  # start; then follows target_kl within actor_lr_range
    actor_lr_range: tuple[float, float] = (2e-5, 1e-3)
    critic_lr: float = 3e-4
    target_kl: float = 0.01
    clip_ratio: float = 0.2
    entropy_coef: float = 1e-3
    init_std: float = 0.5
    min_std: float = 0.05
    gamma: float = 0.995
    gae_lambda: float = 0.95
    max_grad_norm: float = 1.0
    hindsight_coef: float = 0.01  # only with train.py --hindsight


# ── Methods ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class MethodConfig:
    """Critic structure.

    is_split: one reward stream and critic per channel instead of one for their sum.
    ensemble: critics per stream; their mean is the baseline.
    gammas: discount of each channel; None uses PPOConfig.gamma for all.
    is_adaptive: channel weights that keep the relative size of the channels' advantages.
    is_projected: one policy gradient per channel, with conflicting parts removed (PCGrad).
    """

    is_split: bool = False
    ensemble: int = 1
    gammas: tuple[float, ...] | None = None
    is_adaptive: bool = False
    is_projected: bool = False


METHODS = {
    "single": MethodConfig(),
    "total_3": MethodConfig(ensemble=3),
    "mc_sum": MethodConfig(is_split=True),
    "mc_gamma": MethodConfig(is_split=True, gammas=(0.9975, 0.995, 0.95)),
    "mc_norm": MethodConfig(is_split=True, is_adaptive=True),
    "mc_pcgrad": MethodConfig(is_split=True, is_projected=True),
}
ADAPT_START = 25  # updates; the channels' sizes at this point are the reference
ADAPT_RATE = 0.02  # of the running size
ADAPT_LIMITS = (0.5, 2.0)

# ── Obstacle maps (src/maps/make_maps.py) ────────────────────────────────────
# 40 m cubes with moving, resizing and moving-and-resizing blocks. mixed_09 is 0.9% full.
MAPS = {f"mixed_{k:02d}": MapConfig(density=k / 1000) for k in range(9, 37, 3)}
MAPS_DIR = ROOT / "maps"
# Map seeds are offset + position in MAPS. "test" stays unused until both phases are finished.
MAP_SEEDS = {"train": range(0, 80, 10), "dev": range(1000, 1020, 10), "test": range(2000, 2040, 10)}
ROUTES_PER_MAP = 32  # of an evaluation


def map_names(split: str) -> list[tuple[int, str]]:
    """(density level, folder name) of every map in a split, sparsest first."""
    return [(level, f"{name}_s{offset + level}")
            for level, name in enumerate(MAPS) for offset in MAP_SEEDS[split]]


# ── Density schedule: a ramp, then all densities evenly ──────────────────────
START_LEVELS = 2  # the sparsest densities, open from the first update
RAMP_START, RAMP_EVERY = 100, 15  # updates: when the next level opens, and each one after it


def open_levels(update: int) -> int:
    """Number of densities in use during an update (counted from 1), the same for every method."""
    if update <= RAMP_START:
        return START_LEVELS
    return min(START_LEVELS + 1 + (update - RAMP_START - 1) // RAMP_EVERY, len(MAPS))
