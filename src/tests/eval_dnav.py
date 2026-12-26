"""Fly D-NAV's released checkpoint in Isaac Sim 6 and report first-episode outcomes.

Drones share a map but cannot see or touch each other, so each one is a single-UAV trial.
"""

import argparse
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# (static, dynamic, rotating fraction, speed range m/s). 'medium' is D-NAV's released config.
SCENES = {
    "static": (300, 0, 0.0, (0.5, 1.0)),
    "simple": (200, 80, 0.0, (0.5, 1.0)),
    "medium": (200, 100, 0.2, (0.5, 1.0)),
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scene", choices=SCENES, default="medium")
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--maps", type=int, nargs="+", default=[0])
parser.add_argument("--routes", choices=("line", "boundary"), default="boundary",
                    help="line: D-NAV's eval lanes; boundary: random point on another side")
parser.add_argument("--elevation", type=float, nargs=2, default=(-25.0, 25.0))
parser.add_argument("--max-steps", type=int, default=1500)
parser.add_argument("--checkpoint", type=Path, default=ROOT / ".cache/checkpoint_40500.pt")
parser.add_argument("--hover-test", action="store_true", help="check velocity tracking only")
parser.add_argument("--frames", type=Path, help="save top-down PNGs of drone 0 here")
parser.add_argument("--frame-every", type=int, default=4)
parser.add_argument("--out", type=Path)
args = parser.parse_args()

import torch  # noqa: E402

from src.dnav.dnav_policy import DNavPolicy  # noqa: E402
from src.dnav.dnav_world import DNavObserver, DNavWorld  # noqa: E402
from src.env.isaac_drones import IsaacDrones, run_and_exit  # noqa: E402

DEVICE = "cuda:0"


# ── Isaac scene ──────────────────────────────────────────────────────────────
class TopDownCamera:
    """Draws the world as prims and saves top-down frames."""

    def __init__(self, world: DNavWorld, goal: torch.Tensor, out: Path) -> None:
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux
        self.rep, self.world, self.out, self.count = rep, world, out, 0
        out.mkdir(parents=True, exist_ok=True)
        stage = omni.usd.get_context().get_stage()
        UsdLux.DomeLight.Define(stage, "/World/sky").CreateIntensityAttr(900)
        ground = UsdGeom.Cube.Define(stage, "/World/floor")
        ground.CreateSizeAttr(1.0)
        ground.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.85, 0.85)])
        api = UsdGeom.XformCommonAPI(ground)
        api.SetScale(Gf.Vec3f(54, 54, 0.02))
        api.SetTranslate(Gf.Vec3d(0, 0, -0.02))
        for i, (pos, half) in enumerate(zip(world.static_pos.tolist(), world.static_half.tolist())):
            self._box(stage, f"/World/static_{i}", half, (0.35, 0.4, 0.5), pos)
        self.ops = []
        for i, half in enumerate(world.dyn_half.tolist()):
            if i < world.num_boxes:
                prim = self._box(stage, f"/World/dyn_{i}", half, (0.1, 0.7, 0.25))
            else:
                prim = UsdGeom.Cylinder.Define(stage, f"/World/dyn_{i}")
                prim.CreateRadiusAttr(half[0])
                prim.CreateHeightAttr(2 * half[2])
                prim.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.7, 0.25)])
                prim.ClearXformOpOrder()
                prim.AddTranslateOp()
                prim.AddOrientOp()
            ops = prim.GetOrderedXformOps()
            self.ops.append((ops[0], ops[1]))
        marker = UsdGeom.Cylinder.Define(stage, "/World/goal")
        marker.CreateRadiusAttr(0.6)
        marker.CreateHeightAttr(0.05)
        marker.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.8, 0.0)])
        UsdGeom.XformCommonAPI(marker).SetTranslate(Gf.Vec3d(*goal[:2].tolist(), 6.5))
        camera = rep.create.camera(position=(0, 0, 75), look_at=(0, 0.001, 0), focal_length=28)
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach([rep.create.render_product(camera, (720, 720))])

    @staticmethod
    def _box(stage, path: str, half: list, color: tuple, pos: list | None = None):
        from pxr import Gf, UsdGeom
        prim = UsdGeom.Cube.Define(stage, path)
        prim.CreateSizeAttr(2.0)
        prim.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        prim.ClearXformOpOrder()
        move, turn, scale = prim.AddTranslateOp(), prim.AddOrientOp(), prim.AddScaleOp()
        move.Set(Gf.Vec3d(*(pos or (0, 0, 0))))
        turn.Set(Gf.Quatf(1, 0, 0, 0))
        scale.Set(Gf.Vec3f(*half))
        return prim

    def save(self) -> None:
        from PIL import Image
        from pxr import Gf
        for (move, turn), pos, quat in zip(self.ops, self.world.dyn_pos.tolist(),
                                           self.world.dyn_quat.tolist()):
            move.Set(Gf.Vec3d(*pos))
            turn.Set(Gf.Quatf(*quat))
        self.rep.orchestrator.step(rt_subframes=4, pause_timeline=False, delta_time=0.0)
        rgb = self.annotator.get_data()
        if rgb is not None and rgb.size:
            Image.fromarray(rgb[..., :3]).save(self.out / f"frame_{self.count:05d}.png")
            self.count += 1


# ── Episodes ─────────────────────────────────────────────────────────────────
def sample_routes(count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Start and goal on the 24 m boundary."""
    if args.routes == "line":
        lane = torch.arange(count) / count - 0.5
        start = torch.stack([lane * 32, torch.full_like(lane, 24), torch.full_like(lane, 2)], -1)
        lane = torch.linspace(-0.5, 0.5, count)
        goal = torch.stack([lane * 32, torch.full_like(lane, -24), torch.full_like(lane, 2)], -1)
        return start, goal
    rng = torch.Generator().manual_seed(seed + 5000)
    side = torch.randint(0, 4, (count,), generator=rng)
    other = (side + torch.randint(1, 4, (count,), generator=rng)) % 4

    def on_side(s: torch.Tensor) -> torch.Tensor:
        along = torch.rand(count, generator=rng) * 48 - 24
        fixed = torch.where(s % 2 == 0, 24.0, -24.0)
        x, y = torch.where(s < 2, along, fixed), torch.where(s < 2, fixed, along)
        return torch.stack([x, y, 0.5 + 2 * torch.rand(count, generator=rng)], -1)
    return on_side(side), on_side(other)


def hover_test(drones: IsaacDrones) -> dict:
    """Track zero, then 2 m/s on x, and report the settled velocities."""
    n = args.num_envs
    start = torch.zeros(n, 3, device=DEVICE)
    start[:, 2] = 2
    drones.place(start, start + torch.tensor([1.0, 0, 0], device=DEVICE), torch.arange(n))
    report = {}
    for name, target in (("hover", (0, 0, 0)), ("forward", (2, 0, 0)), ("diagonal", (1, -1, 0.5))):
        command = torch.tensor(target, dtype=torch.float, device=DEVICE).expand(n, 3)
        for _ in range(100):
            drones.step(command)
        pos, _, vel, _ = drones.state
        report[name] = {"command": target, "velocity": [round(v, 3) for v in vel[0].tolist()],
                        "height": round(pos[0, 2].item(), 3)}
    return report


def run_map(drones: IsaacDrones, policy: DNavPolicy, seed: int) -> dict:
    n = args.num_envs
    static, dynamic, rotating, speed = SCENES[args.scene]
    world = DNavWorld(static, dynamic, rotating, speed, seed, DEVICE)
    start, goal = (x.to(DEVICE) for x in sample_routes(n, seed))
    drones.place(start, goal, torch.arange(n))
    observer = DNavObserver(n, args.elevation, DEVICE)
    camera = TopDownCamera(world, goal[0], args.frames) if args.frames else None
    outcome = torch.zeros(n, dtype=torch.long, device=DEVICE)  # 1 goal 2 collision 3 bounds
    distance, steps = torch.zeros(n, device=DEVICE), torch.zeros(n, device=DEVICE)
    is_touching = torch.zeros(n, dtype=torch.bool, device=DEVICE)
    began = time.time()
    end = torch.zeros(n, 3, device=DEVICE)  # where each trial finished
    for t in range(args.max_steps + 1):  # the last pass only scores the final step
        pos, quat, vel, _ = drones.state
        active = outcome == 0
        obs, nearest = observer.observe(world, pos, quat, vel, goal, goal - start, active)
        is_out = (pos[:, 2] < 0.2) | (pos[:, 2] > 4) | (pos[:, :2].abs() > 25).any(1)
        is_touching |= active & (world.clearance(pos) <= 0)
        result = torch.where(nearest < 0.3, 2, torch.where(
            is_out, 3, torch.where((goal - pos).norm(dim=1) < 0.5, 1, 0)))
        outcome = torch.where(active, result, outcome)
        end = torch.where(active[:, None], pos, end)
        active = outcome == 0
        if camera and t % args.frame_every == 0:
            camera.save()
        if not active.any() or t == args.max_steps:
            break
        if t % 250 == 0:
            print(f"PROGRESS map {seed} step {t} flying {int(active.sum())} "
                  f"{time.time() - began:.0f}s", flush=True)
        command = torch.einsum("nij,ni->nj", observer.frame, policy(obs))
        drones.step(command)
        world.move()
        distance += active * (drones.state[0] - pos).norm(dim=1)
        steps += active
    return {"map": seed, "outcome": outcome.tolist(), "steps": steps.tolist(),
            "path_m": [round(x, 2) for x in distance.tolist()], "touching": is_touching.tolist(),
            "end": [[round(x, 2) for x in p] for p in end.tolist()], "goal": goal.tolist(),
            "straight_m": [round(x, 2) for x in (goal - start).norm(dim=1).tolist()]}


def main() -> None:
    drones = IsaacDrones(args.num_envs, DEVICE, bool(args.frames))
    if args.hover_test:
        print("RESULT", json.dumps(hover_test(drones)), flush=True)
        return
    policy = DNavPolicy.from_checkpoint(args.checkpoint, DEVICE)
    begin = time.time()
    runs = []
    for seed in args.maps:
        runs.append(run_map(drones, policy, seed))
        report(runs, time.time() - begin)


def report(runs: list[dict], seconds: float) -> None:
    """Print and save the summary over the maps finished so far."""
    outcome = torch.tensor([r["outcome"] for r in runs])
    steps, path = (torch.tensor([r[k] for r in runs]) for k in ("steps", "path_m"))
    per_map = (outcome == 1).float().mean(1)
    summary = {
        "scene": args.scene, "routes": args.routes, "elevation": list(args.elevation),
        "maps": len(runs), "episodes": outcome.numel(),
        "success": (outcome == 1).float().mean().item(),
        "collision": (outcome == 2).float().mean().item(),
        "out_of_bounds": (outcome == 3).float().mean().item(),
        "timeout": (outcome == 0).float().mean().item(),
        "success_std_over_maps": per_map.std().item() if len(runs) > 1 else None,
        "speed_mps": (path.sum() / (steps.sum() * 0.05).clamp_min(1e-6)).item(),
        "touched_surface": torch.tensor([r["touching"] for r in runs]).float().mean().item(),
        "seconds": round(seconds, 1),
    }
    print("RESULT", json.dumps({k: round(v, 3) if isinstance(v, float) and math.isfinite(v) else v
                                for k, v in summary.items()}), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "runs": runs}))


if __name__ == "__main__":
    run_and_exit(main)
