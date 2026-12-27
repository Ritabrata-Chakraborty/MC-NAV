"""Benchmark parameters: task, PPO, compared methods, obstacle maps and curriculum."""

from dataclasses import dataclass, replace
from pathlib import Path

from src.maps.config import MapConfig

# ── Reward channels ──────────────────────────────────────────────────────────
CHANNELS = ("goal", "safety", "effort")
CHANNEL_WEIGHTS = (1.0, 1.0, 1.0)
SAFETY_INDEX = CHANNELS.index("safety")


# ── Task: thrust and body-rate flight ────────────────────────────────────────
@dataclass(frozen=True)
class TaskConfig:
    """Flight, sensing and reward settings, identical for every method.

    The policy commands collective thrust and body rates, so it decides itself how to tilt, roll
    and flip. Sensing follows D-NAV unless noted; the other values are ours.
    """

    dt_s: float = 0.02
    physics_steps: int = 4  # rate controller, rotors and PhysX at 200 Hz
    max_steps: int = 1000  # 20 s
    max_rates_rps: tuple[float, float, float] = (10.0, 10.0, 3.0)  # roll, pitch, yaw
    speed_scale_mps: float = 8.0  # only scales the observed velocity; speed has no limit

    sense_range_m: float = 10.0
    num_rays: int = 4680  # as many as D-NAV's 180 x 26, spread evenly over the sphere (ours)
    num_frames: int = 3
    frame_gap: int = 3  # control steps between frames: they span 0.12 s, D-NAV's 0.1 s
    num_bins: int = 3  # top-3 most changed bins
    num_points: int = 16

    goal_radius_m: float = 0.5
    min_route_m: float = 15.0  # user's choice
    # The body is a disc, so its tilt decides what it fits through.
    body_radius_m: float = 0.27  # arm 0.17 m plus rotor 0.1 m
    body_half_height_m: float = 0.06

    # Reward (docs/REWARD_DESIGN.md). A crash must cost more than the discounted running costs of
    # flying on forever, or crashing early would pay. A crash must stay cheap next to arrival, or
    # hovering beats trying: with these values trying pays from about 16% success on.
    goal_reward: float = 30.0
    progress: float = 0.40  # potential per m closer to the goal
    far_m: float = 70.0  # the potential is 0 from here on; the room's diagonal is 69 m
    time_cost: float = 0.15  # per s
    hit_cost: float = 7.0
    near_m: float = 0.45
    near_cost: float = 0.15  # per s when touching, falling to 0 at near_m
    slew_cost: float = 0.05  # per s while every command changes at least at the reference rate
    slew_s: float = 0.1  # reference: a command crosses its full range in this time
    deadline_terminal: bool = False
    timeout_cost: float = 0.0
    near_power: float = 2.0
    jerk_cost: float = 0.0  # per s, bounded
    jerk_scale_mps3: float = 30.0  # half of the maximum jerk cost at this magnitude


TASK_PRESETS = {
    "legacy": TaskConfig(),
    "agile": replace(TaskConfig(), deadline_terminal=True, goal_reward=55.0, hit_cost=15.0,
                     timeout_cost=9.0, near_m=0.65, near_cost=0.60, near_power=3.0,
                     jerk_cost=0.10),
}
SHORT_ROUTE_LENGTH_M = (4.0, 10.0)


# ── PPO (D-NAV values where D-NAV defines them) ──────────────────────────────
@dataclass(frozen=True)
class PPOConfig:
    """Settings shared by every method, so methods differ only in MethodConfig."""

    num_envs: int = 256  # PhysX takes as long as for 128
    updates: int = 5000  # 41 M steps, user's choice
    learning_rate: float = 5e-4
    clip_ratio: float = 0.1
    actor_scale: float = 3.0  # released code multiplies the surrogate by the action size
    entropy_coef: float = 1e-3
    # Per step of 0.02 s: D-NAV's 0.95 at 0.05 s for lambda, and a horizon of 17 s for gamma.
    gamma: float = 0.9988
    gae_lambda: float = 0.98
    rollout_steps: int = 32
    epochs: int = 4
    minibatches: int = 32  # of 256 steps, as D-NAV
    max_grad_norm: float = 5.0
    huber_delta: float = 10.0


# ── Methods ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class MethodConfig:
    """One benchmark arm.

    combine: 'adv_sum' (one surrogate on the weighted advantage sum), 'lagrange'
    (adv_sum with a learned safety weight), or a gradient aggregator name.
    norm: 'joint' normalizes the summed advantage, 'channel' each channel first.
    is_shared: actor and critic share one encoder, as in D-NAV.
    """

    is_shared: bool = False
    is_decomposed: bool = False
    num_ensemble: int = 1
    ensemble_reduce: str = "mean"
    critic_width: int = 128
    gammas: tuple[float, ...] | None = None
    norm: str = "joint"
    combine: str = "adv_sum"


SHORT_SAFETY = (PPOConfig.gamma, 0.98, PPOConfig.gamma)  # safety looks 1 s ahead
WIDE = 269  # one wide critic has as many parameters as three of width 128

METHODS = {
    "dnav": MethodConfig(is_shared=True),
    # Scalar critics
    "single": MethodConfig(),
    "single_wide": MethodConfig(critic_width=WIDE),
    "ensemble_mean": MethodConfig(num_ensemble=3),
    "ensemble_min": MethodConfig(num_ensemble=3, ensemble_reduce="min"),
    # Decomposed critics, advantages summed
    "mc_sum": MethodConfig(is_decomposed=True),
    "mc_ensemble": MethodConfig(is_decomposed=True, num_ensemble=3),
    "mc_wide": MethodConfig(is_decomposed=True, critic_width=WIDE),
    "mc_norm": MethodConfig(is_decomposed=True, norm="channel"),
    "mc_gamma": MethodConfig(is_decomposed=True, gammas=SHORT_SAFETY),
    "mc_norm_gamma": MethodConfig(is_decomposed=True, gammas=SHORT_SAFETY, norm="channel"),
    "mc_lagrange": MethodConfig(is_decomposed=True, norm="channel", combine="lagrange"),
    # Decomposed critics, one actor gradient per channel
    "mc_loss_sum": MethodConfig(is_decomposed=True, norm="channel", combine="loss_sum"),
    "mc_pcgrad": MethodConfig(is_decomposed=True, norm="channel", combine="pcgrad"),
    "mc_cagrad": MethodConfig(is_decomposed=True, norm="channel", combine="cagrad"),
    "mc_mgda": MethodConfig(is_decomposed=True, norm="channel", combine="mgda"),
    "mc_upgrad": MethodConfig(is_decomposed=True, norm="channel", combine="upgrad"),
    "mc_config": MethodConfig(is_decomposed=True, norm="channel", combine="config"),
}
AGILE_METHODS = ("mc_sum", "single")


# ── Lagrangian safety weight ─────────────────────────────────────────────────
COLLISION_LIMIT = 0.05  # target fraction of finished episodes ending in collision
LAGRANGE_LR = 0.05  # per update
LAGRANGE_MAX = 10.0

# ── Obstacle maps (src/env/make_maps.py) ─────────────────────────────────────
# 40 m cubes with moving, resizing and moving-and-resizing blocks. mixed_09 is 0.9% full.
# The generator fits about 3.8% at most.
MAPS = {f"mixed_{k:02d}": MapConfig(density=k / 1000) for k in range(9, 37, 3)}
MAPS_DIR = Path(__file__).resolve().parent / "maps"
# Map seeds are offset + position in MAPS, so no two maps share one. "test" stays unused until
# the methods are final.
MAP_SEEDS = {"train": range(0, 80, 10), "dev": range(1000, 1020, 10), "test": range(2000, 2040, 10)}


def map_names(split: str) -> list[tuple[int, str]]:
    """(density level, folder name) of every map in a split, sparsest first."""
    return [(level, f"{name}_s{offset + level}")
            for level, name in enumerate(MAPS) for offset in MAP_SEEDS[split]]


# ── Curriculum: sparse to dense, the same schedule for every method ──────────
CLIMB_SHARE = 0.75  # part of training spent going up the densities, equally long on each
REVIEW_SHARE = 0.2  # resets sent back to sparser maps during the climb


def level_odds(progress: int, total: int, *, climb_share: float = CLIMB_SHARE) -> list[float]:
    """Density odds for an update- or episode-based curriculum."""
    count = len(MAPS)
    level = int(progress * count / (climb_share * total))  # this order rounds correctly
    if level >= count:
        return [1 / count] * count
    if level == 0:
        return [1.0] + [0.0] * (count - 1)
    return [REVIEW_SHARE / level] * level + [1 - REVIEW_SHARE] + [0.0] * (count - level - 1)
