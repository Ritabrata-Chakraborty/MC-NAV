"""Single-drone navigation in cube maps, batched: resets, observations, rewards and outcomes."""

import math
from typing import Protocol

import torch
from torch import Tensor

import config as Config
from src.dnav.dnav_paper import Observer, goal_frame
from src.dnav.dnav_world import quat_to_matrix
from src.env import acro
from src.env.cube_world import SURFACES, Boxes, CubeWorld
from src.env.hummingbird import GRAVITY
from src.learn.ppo import Obs, Step

TIMEOUT, GOAL, HIT = range(3)  # a collision is HIT + index in SURFACES
OUTCOMES = ("timeout", "success", *(f"hit_{name}" for name in SURFACES))
MOTION_KEYS = ("jerk_rms_mps3", "jerk_peak_mps3", "near_surface_s", "open_low_speed_s",
               "inverted_s", "powered_dive_s", "peak_descent_mps")
FLIGHT_KEYS = ("clearance_m", "closest_goal_m", "path_m", "top_speed_mps", "max_tilt_deg",
               "max_spin_rps", *MOTION_KEYS)
EPISODE_KEYS = ("outcome", "map", "steps", *FLIGHT_KEYS, *Config.CHANNELS, "short_route")
INVERTED_UP = math.cos(math.radians(170))


class Drones(Protocol):
    """src/env/isaac_drones.py, or src/tests/free_drones.py without Isaac."""

    state: tuple[Tensor, Tensor, Tensor, Tensor]

    def configure(self, task: Config.TaskConfig) -> None: ...
    def place(self, start: Tensor, goal: Tensor, ids: Tensor) -> None: ...
    def step(self, command: Tensor) -> None: ...
    def state_dict(self) -> dict[str, Tensor]: ...
    def load_state_dict(self, saved: dict[str, Tensor]) -> None: ...


class NavEnv:
    """Drones cannot see or touch each other, so each one is a single-UAV trial."""

    def __init__(self, world: CubeWorld, drones: Drones, task: Config.TaskConfig,
                 seed: int, short_route_share: float = 0) -> None:
        self.world, self.drones, self.task = world, drones, task
        self.short_route_share = short_route_share
        if short_route_share:
            world.enable_short_routes(task)
        drones.configure(task)
        self.device, n = world.device, len(world.map_id)
        self.rng = torch.Generator(self.device).manual_seed(seed)
        self.observer = Observer(task, n, self.device)
        self.map_odds = torch.ones(len(world.maps), device=self.device)
        self.ids = torch.arange(n, device=self.device)

        def zeros(*shape: int, dtype: torch.dtype = torch.float) -> Tensor:
            return torch.zeros(n, *shape, dtype=dtype, device=self.device)
        self.goal, self.acc, self.frame = zeros(3), zeros(3), zeros(3, 3)
        self.steps, self.last_action = zeros(dtype=torch.long), zeros(acro.ACT_DIM)
        for key in FLIGHT_KEYS:
            setattr(self, key, zeros())
        self.motion_steps, self.jerk_sq_sum = zeros(dtype=torch.long), zeros()
        self.short_route = zeros(dtype=torch.bool)
        self.short_route_steps = torch.zeros((), dtype=torch.long, device=self.device)
        self.step_jerk, self.step_clearance = zeros(), zeros()
        self.balls = acro.body_balls(task, self.device)
        self.returns = zeros(len(Config.CHANNELS))
        self.episodes: list[Tensor] = []  # finished ones, rows of EPISODE_KEYS
        self.map_steps = torch.zeros(len(world.maps), device=self.device)  # flown per map

    # ── Episodes ─────────────────────────────────────────────────────────────
    def begin(self, ids: Tensor, map_id: Tensor, start: Tensor, goal: Tensor,
              time_s: Tensor) -> None:
        """Start the given episodes."""
        self.world.map_id[ids], self.world.time_s[ids] = map_id, time_s
        self.goal[ids], self.frame[ids] = goal, goal_frame(goal - start)
        self.drones.place(start, goal, ids)
        for value in (self.acc, self.steps, self.observer.age, self.returns, self.motion_steps,
                      self.jerk_sq_sum, *(getattr(self, key) for key in FLIGHT_KEYS)):
            value[ids] = 0
        self.last_action[ids] = 0.5  # hovering
        self.short_route[ids] = False
        self.clearance_m[ids] = self.closest_goal_m[ids] = torch.inf

    def reset(self, ids: Tensor) -> None:
        """Start random episodes on maps drawn with map_odds."""
        map_id = torch.multinomial(self.map_odds, len(ids), replacement=True, generator=self.rng)
        is_short = None
        if self.short_route_share:
            start, goal, is_short = self.world.sample_short_routes(map_id, self.rng,
                                                                  self.short_route_share)
        else:
            start, goal = self.world.sample_routes(map_id, self.rng)
        phase = torch.rand(len(ids), generator=self.rng, device=self.device)
        self.begin(ids, map_id, start, goal, Config.MapConfig.loop_s * phase)
        if is_short is not None:
            self.short_route[ids] = is_short

    def observe(self, ids: Tensor, boxes: Boxes | None = None) -> Obs:
        """Policy inputs for drones ids. boxes are the blocks around them, if known already."""
        pos, quat, vel, spin = self.drones.state
        depth, points = self.observer.observe(self.world, boxes or self.world.boxes(ids), pos,
                                              self.frame, ids)
        rot = quat_to_matrix(quat[ids])
        rates = torch.einsum("nji,nj->ni", rot, spin[ids])
        state = acro.make_state(self.task, self.frame[ids], (self.goal - pos)[ids], vel[ids],
                                self.acc[ids], rot, rates, self.last_action[ids])
        if self.task.deadline_terminal:
            remaining = (1 - self.steps[ids, None] / self.task.max_steps).clamp_min(0)
            state = torch.cat((state, remaining), dim=1)
        return {"depth": depth, "points": points, "state": state}

    # ── Stepping ─────────────────────────────────────────────────────────────
    def advance(self, action: Tensor) -> tuple[Obs, Tensor, Tensor]:
        """Fly one control step without resetting. Returns observation, channel rewards and the
        outcome of this step [N]: GOAL, HIT + surface, or TIMEOUT for neither."""
        old_pos, old_quat, old_vel, _ = self.drones.state
        old_action = self.last_action
        self.drones.step(acro.make_command(self.task, action))
        self.steps += 1
        self.motion_steps += 1
        self.last_action = action.clone()
        pos, quat, vel, spin = self.drones.state
        # Also check halfway: a corner passed between two steps is then missed by a few mm at most.
        self.world.time_s += self.task.dt_s / 2
        halfway = self._clearance(self.world.boxes(), (old_pos + pos) / 2,
                                  acro.mean_attitude(old_quat, quat))
        self.world.time_s += self.task.dt_s / 2
        acceleration = (vel - old_vel) / self.task.dt_s
        jerk = (acceleration - self.acc).norm(dim=1) / self.task.dt_s
        jerk = torch.where(self.motion_steps > 1, jerk, 0.0)
        self.acc = acceleration

        boxes = self.world.boxes()
        obs = self.observe(self.ids, boxes)
        nearest, surface = torch.minimum(self._clearance(boxes, pos, quat), halfway).min(1)
        self.step_jerk, self.step_clearance = jerk, nearest
        goal_m, old_goal_m = (self.goal - pos).norm(dim=1), (self.goal - old_pos).norm(dim=1)
        outcome = torch.where(goal_m < self.task.goal_radius_m, GOAL, TIMEOUT)
        outcome = torch.where(nearest < 0, HIT + surface, outcome)
        reward = acro.channel_rewards(self.task, old_goal_m, goal_m, outcome == GOAL,
                                      outcome >= HIT, nearest, action - old_action,
                                      is_timeout=self.steps >= self.task.max_steps, jerk_mps3=jerk)
        self.path_m = self.path_m + (pos - old_pos).norm(dim=1)
        self.clearance_m = torch.minimum(self.clearance_m, nearest)
        self.closest_goal_m = torch.minimum(self.closest_goal_m, goal_m)
        speed = vel.norm(dim=1)
        self.top_speed_mps = torch.maximum(self.top_speed_mps, speed)
        up = quat_to_matrix(quat)[:, 2, 2].clamp(-1, 1)  # -1 is upside down
        self.max_tilt_deg = torch.maximum(self.max_tilt_deg, up.acos().rad2deg())
        self.max_spin_rps = torch.maximum(self.max_spin_rps, spin.norm(dim=1))
        self._measure_motion(jerk, speed, vel[:, 2], up, nearest)
        self.returns = self.returns + reward
        return obs, reward, outcome

    def step(self, action: Tensor) -> Step:
        """advance(), then record and restart the episodes that ended."""
        obs, reward, outcome = self.advance(action)
        self.map_steps.index_add_(0, self.world.map_id, torch.ones_like(self.path_m))
        if self.short_route_share:
            self.short_route_steps.add_(self.short_route.sum())
        terminated = outcome != TIMEOUT
        expired = self.steps >= self.task.max_steps
        done_ids = (terminated | expired).nonzero().squeeze(1)
        if self.task.deadline_terminal:
            terminated = terminated | expired
        if not len(done_ids):
            return Step(obs, reward, terminated, done_ids, None)

        rows = torch.stack([outcome, self.world.map_id, self.steps,
                            *(getattr(self, key) for key in FLIGHT_KEYS), *self.returns.T,
                            self.short_route], 1)
        self.episodes.append(rows[done_ids])
        final_obs = {k: v[done_ids] for k, v in obs.items()}
        self.reset(done_ids)
        fresh = self.observe(done_ids)
        obs = {k: v.index_copy(0, done_ids, fresh[k]) for k, v in obs.items()}
        return Step(obs, reward, terminated, done_ids, final_obs)

    def _measure_motion(self, jerk: Tensor, speed: Tensor, vertical_speed: Tensor,
                        up: Tensor, clearance: Tensor) -> None:
        dt = self.task.dt_s
        self.jerk_sq_sum = self.jerk_sq_sum + jerk.square()
        samples = (self.motion_steps - 1).clamp_min(1)
        self.jerk_rms_mps3 = (self.jerk_sq_sum / samples).sqrt()
        self.jerk_peak_mps3 = torch.maximum(self.jerk_peak_mps3, jerk)
        self.near_surface_s = self.near_surface_s + dt * (clearance < 0.45)
        self.open_low_speed_s = self.open_low_speed_s + dt * ((clearance >= 1) & (speed < 0.5))
        inverted = up <= INVERTED_UP
        self.inverted_s = self.inverted_s + dt * inverted
        # Only gravity and rotor forces act on the body in Isaac.
        powered = inverted & (vertical_speed < 0) & (self.acc[:, 2] < -GRAVITY - 2)
        self.powered_dive_s = self.powered_dive_s + dt * powered
        self.peak_descent_mps = torch.maximum(self.peak_descent_mps, -vertical_speed)

    def _clearance(self, boxes: Boxes, pos: Tensor, quat: Tensor) -> Tensor:
        """Distance [N, 3] from the surface of the body to the SURFACES, negative in contact."""
        balls = pos[:, None] + torch.einsum("nij,pj->npi", quat_to_matrix(quat), self.balls)
        return self.world.clearance(boxes, balls) - self.task.body_half_height_m

    # ── Resuming ─────────────────────────────────────────────────────────────
    def _tensors(self) -> dict[str, Tensor]:
        """Everything an unfinished episode depends on, except the drones."""
        own = ("goal", "acc", "frame", "steps", "last_action", "returns", "motion_steps",
               "jerk_sq_sum", "short_route", *FLIGHT_KEYS)
        seen = ("dist", "origin", "newest", "age")
        return ({k: getattr(self, k) for k in own} | {k: getattr(self.observer, k) for k in seen}
                | {"map_id": self.world.map_id, "time_s": self.world.time_s})

    def state_dict(self) -> dict:
        return {"tensors": self._tensors(), "drones": self.drones.state_dict(),
                "rng": self.rng.get_state()}

    def load_state_dict(self, saved: dict) -> None:
        tensors = saved["tensors"]
        for key, value in self._tensors().items():
            if key in tensors:
                value.copy_(tensors[key])
            elif key in (*MOTION_KEYS, "jerk_sq_sum"):
                value.fill_(torch.nan)  # these unfinished flights lack their earlier measurements
            elif key in ("motion_steps", "short_route"):
                value.zero_()
            else:
                raise KeyError(key)
        self.drones.load_state_dict(saved["drones"])
        self.rng.set_state(saved["rng"].cpu())
