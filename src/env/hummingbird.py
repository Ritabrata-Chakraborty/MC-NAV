"""Hummingbird rotor model with a velocity (Lee) or a body-rate controller, after OmniDrones."""

import math

import torch
from torch import Tensor

from src.dnav.dnav_world import quat_to_matrix

MASS_KG = 0.716
ARM_M, ROTOR_KG = 0.17, 0.009
# base_link plus four rotor masses at the arm tips (hummingbird.usd)
INERTIA = (0.007 + 2 * ROTOR_KG * ARM_M**2, 0.007 + 2 * ROTOR_KG * ARM_M**2,
           0.012 + 4 * ROTOR_KG * ARM_M**2)
GRAVITY = 9.81
MAX_THRUST_N = 838**2 * 8.54858e-06
MAX_MOMENT_NM = 838**2 * 1.3677728816219314e-07
HOVER_FRACTION = MASS_KG * GRAVITY / (4 * MAX_THRUST_N)  # 0.29 of full thrust
# OmniDrones closes 43% of the throttle gap in each step of 0.016 s. D-NAV keeps the 43% at
# 0.05 s, which makes its rotors three times slower (0.089 s).
ROTOR_LAG_S = -0.016 / math.log(1 - 0.43)


class Hummingbird:
    """Turns world-frame velocity commands into body forces and torques."""

    lag = 0.43  # share of the throttle gap closed per step

    def __init__(self, num_envs: int, device: str) -> None:
        angles = torch.tensor([0.0, math.pi / 2, math.pi, -math.pi / 2], device=device)
        self.spin = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=device)
        ratio = MAX_MOMENT_NM / MAX_THRUST_N
        # Rows: roll, pitch, yaw torque and total thrust per unit rotor force.
        self.allocation = torch.stack([angles.sin() * ARM_M, -angles.cos() * ARM_M,
                                       -self.spin * ratio, torch.ones(4, device=device)])
        inertia = torch.diag(torch.tensor([0.007, 0.007, 0.012, 1.0], device=device))
        a = self.allocation
        self.mixer = a.T @ (a @ a.T).inverse() @ inertia
        self.vel_gain = 2.2
        self.att_gain = torch.tensor([0.7 / 0.007, 0.7 / 0.007, 0.035 / 0.012], device=device)
        self.rate_gain = torch.tensor([0.1 / 0.007, 0.1 / 0.007, 0.025 / 0.012], device=device)
        self.gravity = torch.tensor([0, 0, GRAVITY], device=device)
        self.throttle = torch.zeros(num_envs, 4, device=device)
        self.reset()

    def reset(self, ids: Tensor | slice = slice(None)) -> None:
        self.throttle[ids] = math.sqrt(HOVER_FRACTION)

    def step(self, quat: Tensor, vel: Tensor, ang_vel: Tensor,
             command: Tensor) -> tuple[Tensor, Tensor]:
        """Return the world-frame force and torque for one control step."""
        rot = quat_to_matrix(quat)
        rate = torch.einsum("nji,nj->ni", rot, ang_vel)
        acc = (vel - command) * self.vel_gain - self.gravity
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        b1 = torch.stack([yaw.cos(), yaw.sin(), torch.zeros_like(yaw)], -1)
        b3 = -acc / acc.norm(dim=1, keepdim=True).clamp_min(1e-6)
        b2 = torch.linalg.cross(b3, b1)
        b2 = b2 / b2.norm(dim=1, keepdim=True).clamp_min(1e-6)
        desired = torch.stack([torch.linalg.cross(b2, b3), b2, b3], -1)
        error = 0.5 * (desired.mT @ rot - rot.mT @ desired)
        error = torch.stack([error[:, 2, 1], error[:, 0, 2], error[:, 1, 0]], -1)
        ang_acc = -error * self.att_gain - rate * self.rate_gain
        thrust = -MASS_KG * (acc * rot[:, :, 2]).sum(1, keepdim=True)
        fraction = (torch.cat([ang_acc, thrust], -1) @ self.mixer.T / MAX_THRUST_N).clamp(0, 1)
        return self._drive(rot, fraction)

    def _drive(self, rot: Tensor, fraction: Tensor) -> tuple[Tensor, Tensor]:
        """Move the rotors toward these shares of full thrust [N, 4]; world force and torque."""
        self.throttle += self.lag * (fraction.sqrt() - self.throttle)
        rotor_force = self.throttle.square().clamp(0, 1) * MAX_THRUST_N
        wrench = rotor_force @ self.allocation.T
        return rot[:, :, 2] * wrench[:, 3:], torch.einsum("nij,nj->ni", rot, wrench[:, :3])


class RateHummingbird(Hummingbird):
    """Tracks collective thrust and body rates. Thrust gives way when the rotors saturate, so the
    drone can still turn at zero and at full thrust."""

    gains = (25.0, 25.0, 8.0)  # 1/s
    max_yaw_share = 0.15  # of each rotor; yaw is weak and would take thrust from roll and pitch

    def __init__(self, num_envs: int, device: str, step_s: float) -> None:
        super().__init__(num_envs, device)
        self.lag = 1 - math.exp(-step_s / ROTOR_LAG_S)
        self.unmix = self.allocation.inverse() / MAX_THRUST_N
        self.inertia = torch.tensor(INERTIA, device=device)
        self.gain = torch.tensor(self.gains, device=device)

    def step(self, quat: Tensor, vel: Tensor, ang_vel: Tensor,
             command: Tensor) -> tuple[Tensor, Tensor]:
        """World-frame force and torque for command [share of full thrust, body rates in rad/s]."""
        rot = quat_to_matrix(quat)
        rate = torch.einsum("nji,nj->ni", rot, ang_vel)
        torque = self.inertia * self.gain * (command[:, 1:] - rate)
        torque = torque + torch.linalg.cross(rate, self.inertia * rate)
        yaw = (torque[:, 2:] @ self.unmix[:, 2:3].T).clamp(-self.max_yaw_share, self.max_yaw_share)
        turn = torque[:, :2] @ self.unmix[:, :2].T + yaw
        turn = turn / (turn.amax(1, True) - turn.amin(1, True)).clamp_min(1)
        thrust = command[:, :1].maximum(-turn.amin(1, True)).minimum(1 - turn.amax(1, True))
        return self._drive(rot, (thrust + turn).clamp(0, 1))
