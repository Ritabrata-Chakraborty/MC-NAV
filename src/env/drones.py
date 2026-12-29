"""Batched quadrotors as rigid bodies, integrated in torch on the GPU."""

import torch
from torch import Tensor

from config import TaskConfig
from src.env.hummingbird import GRAVITY, INERTIA, MASS_KG, Hummingbird
from src.env.rotation import quat_multiply, quat_to_matrix

State = tuple[Tensor, Tensor, Tensor, Tensor]  # position, quaternion wxyz, velocity, spin (world)


def heading_quat(start: Tensor, goal: Tensor) -> Tensor:
    """Level attitude [N, 4] (wxyz) facing goal."""
    yaw = torch.atan2(goal[:, 1] - start[:, 1], goal[:, 0] - start[:, 0]) / 2
    zero = torch.zeros_like(yaw)
    return torch.stack([yaw.cos(), zero, zero, yaw.sin()], -1)


class Drones:
    """About 1 cm from Isaac Sim's PhysX after one second of flight (checked in iteration 3)."""

    def __init__(self, count: int, task: TaskConfig, device: str) -> None:
        self.physics_steps, self.step_s = task.physics_steps, task.dt_s / task.physics_steps
        self.rotors = Hummingbird(count, device, self.step_s)
        self.inertia = torch.tensor(INERTIA, device=device)
        self.gravity = torch.tensor([0, 0, -GRAVITY], device=device)
        zero = torch.zeros(count, 3, device=device)
        self.state: State = (zero, heading_quat(zero, zero), zero, zero)

    def place(self, start: Tensor, goal: Tensor, ids: Tensor) -> None:
        """Put drones ids at rest at start, facing goal."""
        self.state = tuple(x.clone() for x in self.state)
        zero = torch.zeros_like(start)
        for value, new in zip(self.state, (start, heading_quat(start, goal), zero, zero)):
            value[ids] = new
        self.rotors.reset(ids)

    def step(self, command: Tensor) -> None:
        """Advance one control step under [share of full thrust, body rates]."""
        for _ in range(self.physics_steps):
            self._step_physics(command)

    def _step_physics(self, command: Tensor) -> None:
        dt = self.step_s
        pos, quat, vel, spin = self.state
        force, torque = self.rotors.step(quat, spin, command)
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
        return {"state": torch.cat(self.state, 1), "throttle": self.rotors.throttle}

    def load_state_dict(self, saved: dict[str, Tensor]) -> None:
        self.state = tuple(x.clone() for x in saved["state"].split([3, 4, 3, 3], 1))
        self.rotors.throttle[:] = saved["throttle"]
