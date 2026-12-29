"""Single-drone navigation in cube maps, batched. Every episode end is a terminal state."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

import config as Config
from src.env import observation as obs_lib
from src.env.cube_world import SURFACES, CubeWorld
from src.env.drones import Drones
from src.env.rotation import quat_to_matrix

TIMEOUT, GOAL, HIT = range(3)  # a collision is HIT + index in SURFACES
OUTCOMES = ("timeout", "success", *(f"hit_{name}" for name in SURFACES))
FLYING = -1
RINGS = ((0.5, 6), (1.0, 12))  # radius as a share of the outermost ring, balls on it
# Per flight: sums or extremes over its steps. Roll and pitch are the lean across and along the
# route, at most 90 degrees each; only the tilt goes on to 180.
METRICS = ("steps", "path_m", "top_speed_mps", "clearance_m", "closest_goal_m", "straight_m",
           "max_tilt_deg", "max_roll_deg", "max_pitch_deg", "jerk_sq", "acc_sum", "throttle_sum",
           "change_sq", "tilt_over_60_steps")
SMALLEST = ("clearance_m", "closest_goal_m")
Obs = dict[str, Tensor]


@dataclass
class Step:
    """obs already belongs to the next episode where done."""

    obs: Obs
    reward: Tensor  # [N, 3] in config.CHANNELS order
    done: Tensor
    outcome: Tensor  # FLYING, TIMEOUT, GOAL or HIT + surface


def flight_table(ended: Tensor, dt_s: float) -> dict[str, Tensor]:
    """One column per quantity from rows [outcome, map, *METRICS] of ended flights."""
    raw = dict(zip(("outcome", "map", *METRICS), ended.unbind(1)))
    steps = raw["steps"]
    kept = ("outcome", "map", "steps", "path_m", "straight_m", "top_speed_mps", "clearance_m",
            "closest_goal_m", "max_tilt_deg", "max_roll_deg", "max_pitch_deg")
    return {key: raw[key] for key in kept} | {
        "speed_mps": raw["path_m"] / (steps * dt_s),
        "route_speed_mps": raw["straight_m"] / (steps * dt_s),  # detours do not raise it
        "jerk_rms_mps3": (raw["jerk_sq"] / steps).sqrt(), "acc_mps2": raw["acc_sum"] / steps,
        "throttle": raw["throttle_sum"] / steps,
        "change_rms": (raw["change_sq"] / steps / obs_lib.ACT_DIM).sqrt(),
        "tilt_over_60_share": raw["tilt_over_60_steps"] / steps}


def body_balls(task: Config.TaskConfig, device: str) -> Tensor:
    """Centers [19, 3] in the body frame of balls of radius body_half_height_m filling the disc."""
    rim, points = task.body_radius_m - task.body_half_height_m, [(0.0, 0.0, 0.0)]
    for share, count in RINGS:
        points += [(share * rim * math.cos(2 * math.pi * k / count),
                    share * rim * math.sin(2 * math.pi * k / count), 0.0) for k in range(count)]
    return torch.tensor(points, device=device)


class NavEnv:
    """Drones cannot see or touch each other, so each one is a single-UAV trial."""

    def __init__(self, world: CubeWorld, task: Config.TaskConfig, seed: int) -> None:
        self.world, self.task, self.device = world, task, world.device
        n = self.count = len(world.map_id)
        self.drones = Drones(n, task, self.device)
        self.rng = torch.Generator(self.device).manual_seed(seed)
        self.map_odds = torch.ones(len(world.maps), device=self.device)
        self.ids = torch.arange(n, device=self.device)
        self.rays = obs_lib.grid_rays(task, self.device)
        self.balls = body_balls(task, self.device)

        def zeros(*shape: int) -> Tensor:
            return torch.zeros(n, *shape, device=self.device)
        self.goal, self.frame, self.directions = zeros(3), zeros(3, 3), zeros(len(self.rays), 3)
        self.steps, self.action, self.acc = zeros().long(), zeros(obs_lib.ACT_DIM), zeros(3)
        self.goal_m, self.gap_m = zeros(), zeros()  # after the last step
        rows, columns = (side // task.pool for side in task.ray_grid)
        self.scans = zeros(task.frame_gap + 1, rows, columns)  # newest last
        self.metrics = {key: zeros() for key in METRICS}
        self.finished: list[Tensor] = []  # [outcome, map, *METRICS] of ended episodes

    # ── Episodes ─────────────────────────────────────────────────────────────
    def begin(self, ids: Tensor, map_id: Tensor, start: Tensor, goal: Tensor,
              time_s: Tensor) -> None:
        """Start the given episodes at rest; observe() must follow."""
        self.world.map_id[ids], self.world.time_s[ids] = map_id, time_s
        self.drones.place(start, goal, ids)
        self.goal[ids], self.goal_m[ids] = goal, (goal - start).norm(dim=1)
        self.frame[ids] = frame = obs_lib.route_frame(goal - start)
        self.directions[ids] = self.rays @ frame
        for value in (self.steps, self.action, self.acc, *self.metrics.values()):
            value[ids] = 0
        for key in SMALLEST:
            self.metrics[key][ids] = 1e3
        self.metrics["straight_m"][ids] = self.goal_m[ids]
        self.gap_m[ids] = self.task.sense_range_m

    def reset(self, ids: Tensor) -> None:
        """Start random episodes on maps drawn with map_odds."""
        map_id = torch.multinomial(self.map_odds, len(ids), replacement=True, generator=self.rng)
        start, goal = self.world.sample_routes(map_id, self.rng)
        phase = torch.rand(len(ids), generator=self.rng, device=self.device)
        self.begin(ids, map_id, start, goal, Config.MapConfig.loop_s * phase)

    def start(self) -> Obs:
        """Begin training: every drone on a random route, their deadlines spread out."""
        self.reset(self.ids)
        self.observe()  # fills the lidar history
        self.steps[:] = torch.randint(self.task.max_steps // 2, (self.count,), generator=self.rng,
                                      device=self.device)
        return self.observe()

    def observe(self) -> Obs:
        """Scan for every drone; call once per step."""
        task, (pos, quat, vel, spin) = self.task, self.drones.state
        distance = self.world.scan(self.world.boxes(), pos, self.directions,
                                   task.sense_range_m)
        scan, farthest = obs_lib.pool_scan(task, distance)
        is_new = (self.steps == 0)[:, None, None, None]
        older = torch.cat([self.scans[:, 1:], scan[:, None]], 1)
        self.scans = torch.where(is_new, scan[:, None], older)
        rot = quat_to_matrix(quat)
        state = obs_lib.make_state(task, self.frame, self.goal - pos, vel, rot[:, :, 2], spin,
                                   self.action, 1 - self.steps / task.max_steps)
        return {"grid": obs_lib.make_grid(task, scan, farthest, self.scans[:, 0]), "state": state}

    # ── Stepping ─────────────────────────────────────────────────────────────
    def advance(self, action: Tensor) -> tuple[Tensor, Tensor]:
        """Fly one control step. Returns channel rewards [N, 3] and outcomes [N]."""
        task = self.task
        action = action.clamp(-1, 1)
        old_pos, old_quat, old_vel, _ = self.drones.state
        self.drones.step(obs_lib.make_command(task, action, self.frame, quat_to_matrix(old_quat)))
        self.steps += 1
        pos, quat, vel, _ = self.drones.state
        rot = quat_to_matrix(quat)
        # Also check halfway, so that a corner passed between two steps is not missed.
        self.world.time_s += task.dt_s / 2
        middle = old_quat + torch.where((old_quat * quat).sum(1, True) < 0, -quat, quat)
        middle = quat_to_matrix(middle / middle.norm(dim=1, keepdim=True))
        halfway = self._clearance((old_pos + pos) / 2, middle)
        self.world.time_s += task.dt_s / 2
        gap, surface = torch.minimum(self._clearance(pos, rot), halfway).min(1)

        goal_m = (self.goal - pos).norm(dim=1)
        outcome = torch.where(self.steps >= task.max_steps, TIMEOUT, FLYING)
        outcome = torch.where(goal_m < task.goal_radius_m, GOAL, outcome)
        outcome = torch.where(gap < 0, HIT + surface, outcome)
        change = (action - self.action).square().sum(1)
        reward = self._reward(goal_m, gap, outcome, action, change)

        acc = (vel - old_vel) / task.dt_s
        self._measure(pos - old_pos, vel, rot, gap, goal_m, acc, change)
        self.action, self.acc, self.goal_m, self.gap_m = action, acc, goal_m, gap
        return reward, outcome

    def _reward(self, goal_m: Tensor, gap: Tensor, outcome: Tensor, action: Tensor,
                change: Tensor) -> Tensor:
        task = self.task
        closer_m = (self.goal_m - goal_m).clamp_max(task.paid_speed_mps * task.dt_s)
        goal = task.progress * closer_m + task.goal_reward * (outcome == GOAL)
        near = (1 - gap / task.near_m).clamp(0, 1).square()
        safety = -task.hit_cost * (outcome >= HIT) - task.dt_s * task.near_cost * near
        effort = -task.change_cost * change - task.rate_cost * action[:, 1:].square().sum(1)
        return torch.stack([goal, task.safety_weight * safety, task.effort_weight * effort], 1)

    def step(self, action: Tensor) -> Step:
        """advance(), then record and restart the episodes that ended."""
        reward, outcome = self.advance(action)
        done = outcome != FLYING
        ids = done.nonzero().squeeze(1)
        if len(ids):
            rows = [outcome.float(), self.world.map_id.float(), *self.metrics.values()]
            self.finished.append(torch.stack(rows, 1)[ids])
            self.reset(ids)
        return Step(self.observe(), reward, done, outcome)

    def _measure(self, move: Tensor, vel: Tensor, rot: Tensor, gap: Tensor, goal_m: Tensor,
                 acc: Tensor, change: Tensor) -> None:
        m = self.metrics
        axis = rot[:, :, 2]
        across = self.frame[:, 1]  # horizontal
        along = torch.stack([across[:, 1], -across[:, 0], torch.zeros_like(gap)], 1)
        up = axis[:, 2].clamp(-1, 1)
        roll, pitch = ((axis * way).sum(1).abs().clamp_max(1).asin().rad2deg()
                       for way in (across, along))
        jerk = (acc - self.acc).norm(dim=1) / self.task.dt_s * (m["steps"] > 0)
        for key, value in (("steps", 1), ("path_m", move.norm(dim=1)),
                           ("jerk_sq", jerk.square()), ("acc_sum", acc.norm(dim=1)),
                           ("change_sq", change),
                           ("throttle_sum", self.drones.rotors.throttle.mean(1)),
                           ("tilt_over_60_steps", up < 0.5)):
            m[key] += value
        for key, value in (("top_speed_mps", vel.norm(dim=1)),
                           ("max_tilt_deg", up.acos().rad2deg()),
                           ("max_roll_deg", roll), ("max_pitch_deg", pitch)):
            m[key] = m[key].maximum(value)
        for key, value in zip(SMALLEST, (gap, goal_m)):
            m[key] = m[key].minimum(value)

    def _clearance(self, pos: Tensor, rot: Tensor) -> Tensor:
        """Distance [N, 3] from the surface of the body to the SURFACES, negative in contact."""
        balls = pos[:, None] + torch.einsum("nij,pj->npi", rot, self.balls)
        return self.world.clearance(self.world.boxes(), balls) - self.task.body_half_height_m

    # ── Resuming ─────────────────────────────────────────────────────────────
    def state_dict(self) -> dict:
        kept = ("goal", "frame", "directions", "steps", "action", "acc", "goal_m", "gap_m", "scans")
        return {key: getattr(self, key) for key in kept} | {
            "metrics": self.metrics, "drones": self.drones.state_dict(),
            "rng": self.rng.get_state(), "map_id": self.world.map_id, "time_s": self.world.time_s}

    def load_state_dict(self, saved: dict) -> None:
        saved = dict(saved)
        self.metrics = saved.pop("metrics")
        self.drones.load_state_dict(saved.pop("drones"))
        self.rng.set_state(saved.pop("rng").cpu())
        self.world.map_id, self.world.time_s = saved.pop("map_id"), saved.pop("time_s")
        for key, value in saved.items():
            setattr(self, key, value)
