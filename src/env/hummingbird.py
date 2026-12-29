"""Hummingbird rotors with a thrust and body-rate controller. Numbers after OmniDrones."""

import math

import torch
from torch import Tensor

from src.env.rotation import quat_to_matrix

MASS_KG = 0.716
ARM_M, ROTOR_KG = 0.17, 0.009
# base_link plus four rotor masses at the arm tips (hummingbird.usd)
INERTIA = (0.007 + 2 * ROTOR_KG * ARM_M**2, 0.007 + 2 * ROTOR_KG * ARM_M**2,
           0.012 + 4 * ROTOR_KG * ARM_M**2)
GRAVITY = 9.81
MAX_THRUST_N = 838**2 * 8.54858e-06
MAX_MOMENT_NM = 838**2 * 1.3677728816219314e-07
HOVER_FRACTION = MASS_KG * GRAVITY / (4 * MAX_THRUST_N)  # 0.29 of full thrust
ROTOR_LAG_S = -0.016 / math.log(1 - 0.43)  # OmniDrones closes 43% of the gap in each 0.016 s


class Hummingbird:
    """Tracks collective thrust and body rates. Thrust gives way when the rotors saturate, so the
    drone can still turn at zero and at full thrust."""

    gains = (25.0, 25.0, 8.0)  # 1/s
    max_yaw_share = 0.15  # of each rotor; yaw is weak and would take thrust from roll and pitch

    def __init__(self, count: int, device: str, step_s: float) -> None:
        angles = torch.tensor([0.0, math.pi / 2, math.pi, -math.pi / 2], device=device)
        spin = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=device)
        # Rows: roll, pitch, yaw torque and total thrust per unit rotor force
        self.allocation = torch.stack([angles.sin() * ARM_M, -angles.cos() * ARM_M,
                                       -spin * MAX_MOMENT_NM / MAX_THRUST_N,
                                       torch.ones(4, device=device)])
        self.unmix = self.allocation.inverse() / MAX_THRUST_N
        self.lag = 1 - math.exp(-step_s / ROTOR_LAG_S)  # share of the gap closed per step
        self.inertia = torch.tensor(INERTIA, device=device)
        self.gain = torch.tensor(self.gains, device=device)
        # Rotor speed as a share of the maximum
        self.throttle = torch.full((count, 4), math.sqrt(HOVER_FRACTION), device=device)

    def reset(self, ids: Tensor) -> None:
        self.throttle[ids] = math.sqrt(HOVER_FRACTION)

    def step(self, quat: Tensor, spin: Tensor, command: Tensor) -> tuple[Tensor, Tensor]:
        """World-frame force and torque for command [share of full thrust, body rates in rad/s]."""
        rot = quat_to_matrix(quat)
        rate = torch.einsum("nji,nj->ni", rot, spin)
        torque = self.inertia * self.gain * (command[:, 1:] - rate)
        torque = torque + torch.linalg.cross(rate, self.inertia * rate)
        yaw = (torque[:, 2:] @ self.unmix[:, 2:3].T).clamp(-self.max_yaw_share, self.max_yaw_share)
        turn = torque[:, :2] @ self.unmix[:, :2].T + yaw
        turn = turn / (turn.amax(1, True) - turn.amin(1, True)).clamp_min(1)
        thrust = command[:, :1].maximum(-turn.amin(1, True)).minimum(1 - turn.amax(1, True))
        self.throttle += self.lag * ((thrust + turn).clamp(0, 1).sqrt() - self.throttle)
        wrench = self.throttle.square().clamp(0, 1) * MAX_THRUST_N @ self.allocation.T
        return rot[:, :, 2] * wrench[:, 3:], torch.einsum("nij,nj->ni", rot, wrench[:, :3])
