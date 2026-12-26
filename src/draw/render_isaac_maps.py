"""Draw saved Isaac maps (isaac.usd) with Isaac Sim's own camera. Run on the lab with RENDER=1.

corner, back, side and top look in from outside; fly goes from point to point inside.
Output: OUT/NAME/VIEW.png and OUT/NAME/VIEW.gif.
"""

import argparse
import math
import os
import sys
import traceback
from pathlib import Path

from PIL import Image

from src.draw.topdown_gif import merge_frames
from src.maps.obstacle_map import ObstacleMap
from src.maps.style import MARKER_RADIUS_M
from src.maps.views import HIDDEN_WALLS, VERTICAL_FOV_DEG, Pose, camera_poses

ROOT = Path(__file__).resolve().parents[2]

MAP_ROOT = "/Map"  # as in src/maps/isaac.py, which cannot be imported before Isaac starts
CAMERA = "/PreviewCamera"
APERTURE_MM = 20.0  # vertical


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maps", nargs="+", help="folder names in --maps-dir (default: all)")
    parser.add_argument("--maps-dir", type=Path, default=ROOT / "maps")
    parser.add_argument("--views", nargs="+", choices=HIDDEN_WALLS, default=list(HIDDEN_WALLS))
    parser.add_argument("--gif-views", nargs="*", choices=HIDDEN_WALLS, default=["corner", "fly"])
    parser.add_argument("--seconds", type=float, default=10.0, help="map time shown in each GIF")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--subframes", type=int, default=8, help="render passes per image")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 720))
    parser.add_argument("--out", type=Path, default=ROOT / "results/isaac_preview")
    return parser.parse_args()


class MapCamera:
    """Isaac's camera in one saved map. Create only after SimulationApp has started."""

    def __init__(self, folder: Path, args: argparse.Namespace) -> None:
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from pxr import Gf, Usd, UsdGeom

        self.args, self.room = args, ObstacleMap.load(folder / "map.json")
        context = omni.usd.get_context()
        if not context.open_stage(str(folder / "isaac.usd")):
            raise RuntimeError(f"cannot open {folder / 'isaac.usd'}")
        self.stage = context.get_stage()
        # Changes go to the session layer, so the map file stays as it is.
        self.stage.SetEditTarget(Usd.EditTarget(self.stage.GetSessionLayer()))
        self.camera = UsdGeom.Camera.Define(self.stage, CAMERA)
        self.camera.CreateVerticalApertureAttr(APERTURE_MM)
        self.camera.CreateHorizontalApertureAttr(APERTURE_MM * args.size[0] / args.size[1])
        self.camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000))
        self.pose = self.camera.AddTransformOp()
        self.orchestrator = rep.orchestrator
        self.timeline = omni.timeline.get_timeline_interface()
        self.product = rep.create.render_product(CAMERA, tuple(args.size))
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.annotator.attach([self.product])

    def close(self) -> None:
        self.annotator.detach()
        self.product.destroy()

    def render(self, view: str) -> None:
        """Save VIEW.png, and VIEW.gif if the view is one of --gif-views."""
        args = self.args
        self._set_up(view)
        num_frames = round(args.seconds * args.fps) if view in args.gif_views else 1
        poses = camera_poses(self.room, view, num_frames, args.fps)
        out = args.out / self.room.name
        frames = out / "frames" / view
        frames.mkdir(parents=True, exist_ok=True)
        for old in frames.glob("frame_*.png"):
            old.unlink()

        for i, pose in enumerate(poses):
            # The first image of a view needs more passes to clear the previous one.
            passes = args.subframes if i else 5 * args.subframes
            image = self._take(pose, i / args.fps, passes)
            image.save(frames / f"frame_{i:05d}.png")
            if i == 0:
                image.save(out / f"{view}.png")
        if len(poses) > 1:
            merge_frames(frames, out / f"{view}.gif", fps=args.fps, width=640)
        print(f"VIEW {self.room.name} {view}: {len(poses)} frames", flush=True)

    def _set_up(self, view: str) -> None:
        """Visible walls and field of view."""
        for name in ("west", "south", "east", "north", "ceiling"):
            self._show(f"walls/{name}", name not in HIDDEN_WALLS[view])
        half_fov = math.radians(VERTICAL_FOV_DEG[view]) / 2
        self.camera.CreateFocalLengthAttr(APERTURE_MM / 2 / math.tan(half_fov))

    def _take(self, pose: Pose, time_s: float, passes: int) -> Image.Image:
        from pxr import Gf
        eye = pose[0]
        look = Gf.Matrix4d().SetLookAt(*[Gf.Vec3d(*vector) for vector in pose])
        self.pose.Set(look.GetInverse())
        for i, point in enumerate(self.room.points):  # from inside, a ball blacks out the image
            self._show(f"markers/point_{i}", math.dist(eye, point) > MARKER_RADIUS_M + 0.1)
        self.timeline.set_current_time(time_s)
        self.timeline.commit()
        self.orchestrator.step(rt_subframes=passes, pause_timeline=False, delta_time=0.0)
        return Image.fromarray(self.annotator.get_data()[..., :3])

    def _show(self, path: str, is_visible: bool) -> None:
        from pxr import UsdGeom
        prim = UsdGeom.Imageable(self.stage.GetPrimAtPath(f"{MAP_ROOT}/{path}"))
        prim.GetVisibilityAttr().Set("inherited" if is_visible else "invisible")


def main() -> None:
    args = parse_args()
    names = args.maps or sorted(p.parent.name for p in args.maps_dir.glob("*/isaac.usd"))
    if not names:
        sys.exit(f"no isaac.usd in {args.maps_dir}; "
                 "run python -m src.env.make_maps --engines isaac first")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "width": args.size[0], "height": args.size[1]})  # noqa: F841
    code = 0
    try:
        for name in names:
            camera = MapCamera(args.maps_dir / name, args)
            for view in args.views:
                camera.render(view)
            camera.close()
    except Exception:
        traceback.print_exc(file=sys.stdout)
        code = 1
    sys.stdout.flush()
    os._exit(code)  # Isaac can hang on shutdown


if __name__ == "__main__":
    main()
