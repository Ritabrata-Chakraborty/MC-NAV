"""Isaac Sim drones as free rigid bodies under a velocity or a body-rate controller."""

import os
import sys
import traceback
from collections.abc import Callable

import torch
from torch import Tensor

from config import TaskConfig
from src.env.hummingbird import INERTIA, MASS_KG, Hummingbird, RateHummingbird

DT_S = 0.05
THREADS = 2  # of PhysX; more only wait for each other and use up the container's CPU time
State = tuple[Tensor, Tensor, Tensor, Tensor]  # position, quaternion wxyz, linear, angular velocity


def heading_quat(start: Tensor, goal: Tensor) -> Tensor:
    """Level attitude [N, 4] (wxyz) facing goal."""
    yaw = torch.atan2(goal[:, 1] - start[:, 1], goal[:, 0] - start[:, 0]) / 2
    zero = torch.zeros_like(yaw)
    return torch.stack([yaw.cos(), zero, zero, yaw.sin()], -1)


class IsaacDrones:
    """Colliderless bodies; hits are found from geometry, not contacts. Starts Isaac Sim.

    PhysX runs on the CPU and is stepped directly, as World.step and RigidPrim take far longer.
    """

    def __init__(self, count: int, device: str, is_visible: bool = False) -> None:
        from isaacsim import SimulationApp
        self.app = SimulationApp({"headless": True, "width": 720, "height": 720,
                                  "limit_cpu_threads": THREADS})
        import carb
        import omni.physx
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim

        self.device, self.is_visible, self.time_s = device, is_visible, 0.0
        self.sim = World(physics_dt=DT_S, rendering_dt=DT_S, backend="torch", device="cpu")
        if not is_visible:  # writing poses back to the scene doubles the step time
            carb.settings.get_settings().set("/physics/updateToUsd", False)
            carb.settings.get_settings().set("/physics/updateVelocitiesToUsd", False)
        self._spawn(count)
        prims = RigidPrim("/World/drone_*", name="drones")
        self.sim.scene.add(prims)
        self.sim.reset()
        self.prims, self.bodies = prims, prims._physics_view
        self.physx = omni.physx.get_physx_simulation_interface()
        self.ids = torch.arange(count, dtype=torch.int32)
        self.model = Hummingbird(count, device)
        self.physics_steps, self.step_s = 1, DT_S
        self.state = self._read()

    def configure(self, task: TaskConfig) -> None:
        """Fly thrust and body rates at the task's step times, instead of D-NAV's velocities."""
        self.physics_steps, self.step_s = task.physics_steps, task.dt_s / task.physics_steps
        if self.is_visible and self.step_s != DT_S:
            raise ValueError(f"visible drones only step {DT_S} s at a time")
        # On the CPU like PhysX, which saves a transfer to the GPU and back in each physics step.
        self.model = RateHummingbird(len(self.ids), "cpu", self.step_s)

    def _spawn(self, count: int) -> None:
        import omni.usd
        from pxr import Gf, UsdGeom, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        for i in range(count):
            body = UsdGeom.Xform.Define(stage, f"/World/drone_{i}")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(MASS_KG)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*INERTIA))
            mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
            mass.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))
            if self.is_visible:
                for k, (x, y) in enumerate([(0, 0), (0.3, 0), (0, 0.3), (-0.3, 0), (0, -0.3)]):
                    ball = UsdGeom.Sphere.Define(stage, f"/World/drone_{i}/part_{k}")
                    ball.CreateRadiusAttr(0.3 if k == 0 else 0.18)
                    ball.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.15, 0.1)])
                    UsdGeom.XformCommonAPI(ball).SetTranslate(Gf.Vec3d(x, y, 0))

    def _read(self, device: str | torch.device | None = None) -> State:
        pose, vel = self.bodies.get_transforms(), self.bodies.get_velocities()
        both = torch.cat([pose, vel], 1).to(device or self.device)  # one transfer; stores xyzw
        return both[:, :3], both[:, [6, 3, 4, 5]], both[:, 7:10], both[:, 10:13]

    def _write(self, pos: Tensor, quat: Tensor, vel: Tensor, spin: Tensor, ids: Tensor) -> None:
        """Set bodies ids [M] from rows [M, ...]."""
        rows, index = torch.cat([pos, quat[:, [1, 2, 3, 0]], vel, spin], 1).cpu(), ids.cpu()
        every = torch.zeros(len(self.ids), 13)
        every[index] = rows
        self.bodies.set_transforms(every[:, :7].contiguous(), index.int())
        self.bodies.set_velocities(every[:, 7:].contiguous(), index.int())
        self.state = self._read()

    def place(self, start: Tensor, goal: Tensor, ids: Tensor) -> None:
        """Put drones ids at rest at start, facing goal."""
        zero = torch.zeros_like(start)
        self._write(start, heading_quat(start, goal), zero, zero, ids)
        self.model.reset(ids.to(self.model.throttle.device))

    def step(self, command: Tensor) -> None:
        """Advance one control step under world-frame velocities, or thrust and body rates."""
        where = self.model.throttle.device
        command = command.to(where)
        for _ in range(self.physics_steps):
            self._step_physics(self._read(where), command)
        self.state = self._read()

    def _step_physics(self, state: State, command: Tensor) -> None:
        force, torque = self.model.step(*state[1:], command)
        wrench = torch.cat([force, torque], 1).cpu()
        self.bodies.apply_forces_and_torques_at_position(
            wrench[:, :3].contiguous(), wrench[:, 3:].contiguous(), None, self.ids, True)
        if self.is_visible:
            self.sim.step(render=False)  # also moves the drawn bodies
        else:
            self.physx.simulate(self.step_s, self.time_s)
            self.physx.fetch_results()
            self.time_s += self.step_s

    def state_dict(self) -> dict[str, Tensor]:
        return {"state": torch.cat(self.state, 1), "throttle": self.model.throttle}

    def load_state_dict(self, saved: dict[str, Tensor]) -> None:
        self._write(*saved["state"].split([3, 4, 3, 3], 1), self.ids)
        self.model.throttle[:] = saved["throttle"]


def run_and_exit(main: Callable[[], None]) -> None:
    """Run a script that uses Isaac and end the process, because Isaac can hang on shutdown."""
    code = 0
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        code = 1
    sys.stdout.flush()
    os._exit(code)
