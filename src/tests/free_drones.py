"""Rigid bodies integrated in torch, so tests can fly without Isaac. Never a source of results."""

import torch
from torch import Tensor

from config import TaskConfig
from src.dnav.dnav_world import quat_multiply, quat_to_matrix
from src.env.hummingbird import GRAVITY, INERTIA, MASS_KG, Hummingbird, RateHummingbird
from src.env.isaac_drones import DT_S, heading_quat


class FreeDrones:
    """Same interface as IsaacDrones; about 1 cm from PhysX after one second of flight."""

    def __init__(self, count: int, device: str) -> None:
        self.model = Hummingbird(count, device)
        self.physics_steps, self.step_s = 1, DT_S
        self.inertia = torch.tensor(INERTIA, device=device)
        self.gravity = torch.tensor([0, 0, -GRAVITY], device=device)
        zero = torch.zeros(count, 3, device=device)
        self.state = (zero, heading_quat(zero, zero), zero, zero)

    def configure(self, task: TaskConfig) -> None:
        self.physics_steps, self.step_s = task.physics_steps, task.dt_s / task.physics_steps
        self.model = RateHummingbird(len(self.state[0]), self.state[0].device, self.step_s)

    def place(self, start: Tensor, goal: Tensor, ids: Tensor) -> None:
        self.state = tuple(x.clone() for x in self.state)
        zero = torch.zeros_like(start)
        for value, new in zip(self.state, (start, heading_quat(start, goal), zero, zero)):
            value[ids] = new
        self.model.reset(ids)

    def step(self, command: Tensor) -> None:
        for _ in range(self.physics_steps):
            self._step_physics(command)

    def _step_physics(self, command: Tensor) -> None:
        dt = self.step_s
        pos, quat, vel, spin = self.state
        force, torque = self.model.step(quat, vel, spin, command)
        rot = quat_to_matrix(quat)
        rate, moment = (torch.einsum("nji,nj->ni", rot, x) for x in (spin, torque))
        rate = rate + dt * (moment - torch.linalg.cross(rate, self.inertia * rate)) / self.inertia
        vel = vel + dt * (force / MASS_KG + self.gravity)
        spin = torch.einsum("nij,nj->ni", rot, rate)
        angle = spin.norm(dim=1, keepdim=True)
        half = angle * dt / 2
        turn = torch.cat([half.cos(), spin / angle.clamp_min(1e-9) * half.sin()], -1)
        quat = quat_multiply(turn, quat)
        self.state = (pos + dt * vel, quat / quat.norm(dim=1, keepdim=True), vel, spin)

    def state_dict(self) -> dict[str, Tensor]:
        return {"state": torch.cat(self.state, 1), "throttle": self.model.throttle}

    def load_state_dict(self, saved: dict[str, Tensor]) -> None:
        self.state = tuple(saved["state"].split([3, 4, 3, 3], 1))
        self.model.throttle[:] = saved["throttle"]
