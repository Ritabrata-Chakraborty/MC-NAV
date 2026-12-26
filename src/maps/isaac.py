"""Write an ObstacleMap as a USD stage for Isaac Sim. Needs pxr, so start SimulationApp first."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, Vt

from . import style
from .obstacle_map import DynamicBlocks, ObstacleMap

ROOT = "/Map"
CODES_PER_S = 60  # USD time codes per second; Isaac Sim assumes 60
CODES_PER_SAMPLE = 6  # a keyframe every 0.1 s, at most 0.05 m off at 1 m/s


def write_isaac(obstacle_map: ObstacleMap, path: Path) -> None:
    """Static blocks and walls are colliders, dynamic blocks are animated kinematic bodies.

    The animation covers one loop of loop_s seconds. Play the timeline to run it, or call
    set_time to pose the blocks at any time.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path)) if not path.exists() else _cleared(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(CODES_PER_S)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(obstacle_map.loop_s * CODES_PER_S)
    root = UsdGeom.Xform.Define(stage, ROOT)
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("map_name", obstacle_map.name)
    root.GetPrim().SetCustomDataByKey("map_seed", obstacle_map.seed)
    UsdLux.DomeLight.Define(stage, f"{ROOT}/light").CreateIntensityAttr(700)

    _add_static(stage, obstacle_map)
    _add_dynamic(stage, obstacle_map.dynamic, obstacle_map.loop_s)
    stage.GetRootLayer().Save()


def set_time(stage: Usd.Stage, blocks: DynamicBlocks, time_s: float, root: str = ROOT) -> None:
    """Pose every dynamic block at time_s, replacing its animation in the current edit target."""
    for k, center in enumerate(blocks.part_centers(time_s, *blocks.parts()).tolist()):
        prim = UsdGeom.Xformable(stage.GetPrimAtPath(f"{root}/dynamic/part_{k}"))
        move = prim.GetOrderedXformOps()[0]
        move.GetAttr().Clear()
        move.Set(Gf.Vec3d(*center))


# ── Prims ────────────────────────────────────────────────────────────────────
def _cleared(path: Path) -> Usd.Stage:
    """Reuse an existing file's layer, since USD refuses to create a layer that is open."""
    layer = Sdf.Layer.FindOrOpen(str(path))
    layer.Clear()
    return Usd.Stage.Open(layer)


def _add_static(stage: Usd.Stage, obstacle_map: ObstacleMap) -> None:
    for group in ("static", "walls", "edges", "markers"):
        UsdGeom.Xform.Define(stage, f"{ROOT}/{group}")
    center, size = obstacle_map.static_center, obstacle_map.static_size
    colors = style.static_colors(center[:, 2] - size[:, 2] / 2)
    for i, (c, s, color) in enumerate(zip(center, size, colors)):
        _add_box(stage, f"{ROOT}/static/block_{i}", c, s, color)
    for name, (c, s) in style.wall_boxes(obstacle_map.size_m).items():
        color = style.FLOOR if name == "floor" else style.WALL
        wall = _add_box(stage, f"{ROOT}/walls/{name}", c, s, color)
        # Lets the sky light in; the closed room would otherwise be black for cameras.
        shadow = UsdGeom.PrimvarsAPI(wall).CreatePrimvar("doNotCastShadows",
                                                         Sdf.ValueTypeNames.Bool)
        shadow.Set(True)
    for i, (c, s) in enumerate(style.edge_boxes(obstacle_map.size_m)):
        _add_box(stage, f"{ROOT}/edges/edge_{i}", c, s, style.EDGE, is_solid=False)
    for i, point in enumerate(obstacle_map.points):
        _add_ball(stage, f"{ROOT}/markers/point_{i}", point, style.POINT)


def _add_dynamic(stage: Usd.Stage, blocks: DynamicBlocks, loop_s: float) -> None:
    """One kinematic body per part, because PhysX ignores a scale that changes over time."""
    UsdGeom.Xform.Define(stage, f"{ROOT}/dynamic")
    owner, signs = blocks.parts()
    codes = np.arange(0, round(loop_s * CODES_PER_S) + 1, CODES_PER_SAMPLE).tolist()
    centers = np.array([blocks.part_centers(code / CODES_PER_S, owner, signs) for code in codes])
    colors = style.dynamic_colors(blocks)
    for k, i in enumerate(owner):
        box = _add_box(stage, f"{ROOT}/dynamic/part_{k}", centers[0, k], blocks.size_min[i],
                       colors[i])
        body = UsdPhysics.RigidBodyAPI.Apply(box.GetPrim())
        body.CreateKinematicEnabledAttr(True)
        move = box.GetOrderedXformOps()[0]
        for code, center in zip(codes, centers[:, k].tolist()):
            move.Set(Gf.Vec3d(*center), code)


def _add_box(stage: Usd.Stage, path: str, center: np.ndarray, size: np.ndarray, color: tuple,
             is_solid: bool = True) -> UsdGeom.Cube:
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(1.0)
    box.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)]))
    box.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    box.AddTranslateOp().Set(Gf.Vec3d(*center.tolist()))
    box.AddScaleOp().Set(Gf.Vec3f(*size.tolist()))
    if is_solid:
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    return box


def _add_ball(stage: Usd.Stage, path: str, center: np.ndarray, color: tuple) -> None:
    """A marker without collision."""
    ball = UsdGeom.Sphere.Define(stage, path)
    ball.CreateRadiusAttr(style.MARKER_RADIUS_M)
    ball.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    ball.AddTranslateOp().Set(Gf.Vec3d(*center.tolist()))
