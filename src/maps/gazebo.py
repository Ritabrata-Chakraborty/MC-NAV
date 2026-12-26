"""Write an ObstacleMap as one self-contained Gazebo world (gz sim 8, SDF 1.10)."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import style
from .obstacle_map import DynamicBlocks, ObstacleMap

STEP_S = 0.05
HIDDEN_Z_M = -100.0
# Moving blocks ignore the map and each other, but robots (default mask) collide with both.
STATIC_MASK, DYNAMIC_MASK = 0x01, 0x02
# The preview camera looks in over these walls, so they are see-through.
NEAR_WALLS, NEAR_WALL_ALPHA = ("west", "south", "ceiling"), 0.15


def write_gazebo(obstacle_map: ObstacleMap, path: Path, motion_module: str = "maps.gazebo_motion",
                 has_gui: bool = True) -> None:
    """motion_module is the import path of gazebo_motion.py, as seen from Gazebo's PYTHONPATH."""
    static = "".join(_static_shapes(obstacle_map))
    dynamic = "".join(_dynamic_models(obstacle_map.dynamic))
    blocks = json.dumps(asdict(obstacle_map.dynamic), default=lambda array: array.tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"""<?xml version="1.0"?>
<sdf version="1.10"><world name="{obstacle_map.name}">
<physics name="step" type="ignored"><max_step_size>{STEP_S}</max_step_size>\
<real_time_factor>1</real_time_factor></physics>
<plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
<plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster">\
<dynamic_pose_hertz>20</dynamic_pose_hertz></plugin>
<plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
<plugin filename="gz-sim-python-system-loader-system" \
name="gz::sim::systems::PythonSystemLoader">
<module_name>{motion_module}</module_name><blocks>{blocks}</blocks></plugin>
{_gui(obstacle_map.size_m) if has_gui else ""}
<scene><grid>false</grid><shadows>false</shadows><ambient>0.6 0.6 0.6 1</ambient>\
<background>0.8 0.85 0.9 1</background></scene>
<light type="directional" name="sun"><pose>0 0 100 0 0 0</pose><cast_shadows>false</cast_shadows>\
<diffuse>0.7 0.7 0.7 1</diffuse><direction>-0.4 0.3 -0.9</direction></light>
<model name="map"><static>true</static><link name="link">{static}</link></model>
{dynamic}
</world></sdf>
""")


# ── SDF pieces ───────────────────────────────────────────────────────────────
def _static_shapes(obstacle_map: ObstacleMap) -> list[str]:
    center, size = obstacle_map.static_center, obstacle_map.static_size
    colors = style.static_colors(center[:, 2] - size[:, 2] / 2)
    shapes = [_box(f"block_{i}", c, s, color, STATIC_MASK)
              for i, (c, s, color) in enumerate(zip(center, size, colors))]
    for name, (c, s) in style.wall_boxes(obstacle_map.size_m).items():
        color = style.FLOOR if name == "floor" else style.WALL
        alpha = NEAR_WALL_ALPHA if name in NEAR_WALLS else 1.0
        shapes.append(_box(name, c, s, color, STATIC_MASK, alpha))
    shapes += [_box(f"edge_{i}", c, s, style.EDGE)
               for i, (c, s) in enumerate(style.edge_boxes(obstacle_map.size_m))]
    ball = f"<sphere><radius>{style.MARKER_RADIUS_M}</radius></sphere>"
    shapes += [_visual(f"point_{i}", point, ball, style.POINT)
               for i, point in enumerate(obstacle_map.points)]
    return shapes


def _dynamic_models(blocks: DynamicBlocks) -> list[str]:
    """Models start out of sight; gazebo_motion.py places them from the first step."""
    owner, _ = blocks.parts()
    colors = style.dynamic_colors(blocks)
    return [f'<model name="{part_name(k)}"><pose>0 0 {HIDDEN_Z_M} 0 0 0</pose>'
            f'<link name="link"><gravity>false</gravity>'
            f'{_box("shape", np.zeros(3), blocks.size_min[i], colors[i], DYNAMIC_MASK)}'
            "</link></model>" for k, i in enumerate(owner)]


def part_name(part: int) -> str:
    return f"dynamic_{part}"


def _box(name: str, center: np.ndarray, size: np.ndarray, color: tuple, mask: int | None = None,
         alpha: float = 1.0) -> str:
    """A visual box, also solid if a collision mask is given."""
    geometry = f"<box><size>{_numbers(size)}</size></box>"
    shape = _visual(name, center, geometry, color, alpha)
    if mask is None:
        return shape
    return shape + (f'<collision name="{name}_solid"><pose>{_numbers(center)} 0 0 0</pose>'
                    f"<geometry>{geometry}</geometry><surface><contact><collide_bitmask>{mask}"
                    "</collide_bitmask></contact></surface></collision>")


def _visual(name: str, center: np.ndarray, geometry: str, color: tuple, alpha: float = 1.0) -> str:
    rgba = f"{_numbers(color)} {alpha}"
    return (f'<visual name="{name}"><pose>{_numbers(center)} 0 0 0</pose>'
            f"<geometry>{geometry}</geometry><transparency>{1 - alpha:.2f}</transparency>"
            f"<material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual>")


def _numbers(values: np.ndarray | tuple) -> str:
    return " ".join(f"{value:.4f}" for value in values)


def _gui(size_m: np.ndarray) -> str:
    """A 3-D view from the south-west corner with play controls."""
    far = float(max(size_m[:2]))
    camera = f"{-0.78 * far:.1f} {-0.98 * far:.1f} {size_m[2] / 2 + 0.78 * far:.1f} 0 0.58 0.9"
    hidden = ('<property key="visible" type="bool">false</property>'
              '<property key="resizable" type="bool">false</property>'
              '<property key="width" type="double">5</property>'
              '<property key="height" type="double">5</property>'
              '<property key="state" type="string">floating</property>')
    controls = ('<property type="bool" key="showTitleBar">false</property>'
                '<property type="double" key="height">72</property>'
                '<property type="double" key="width">180</property>'
                '<property type="string" key="state">floating</property><anchors target="3D View">'
                '<line own="left" target="left"/><line own="bottom" target="bottom"/></anchors>')
    return f"""<gui fullscreen="0">
<plugin filename="MinimalScene" name="3D View"><gz-gui><title>3D View</title>\
<property type="bool" key="showTitleBar">false</property>\
<property type="string" key="state">docked</property></gz-gui>
<engine>ogre2</engine><scene>scene</scene><ambient_light>0.6 0.6 0.6</ambient_light>\
<background_color>0.8 0.85 0.9</background_color><camera_pose>{camera}</camera_pose></plugin>
<plugin filename="GzSceneManager" name="Scene Manager"><gz-gui>{hidden}</gz-gui></plugin>
<plugin filename="InteractiveViewControl" name="View control"><gz-gui>{hidden}</gz-gui></plugin>
<plugin filename="WorldControl" name="World control"><gz-gui>{controls}</gz-gui>\
<play_pause>true</play_pause><step>true</step><start_paused>false</start_paused></plugin></gui>"""
