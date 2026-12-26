# maps

Random 3-D rooms with static, moving and resizing blocks, for any simulator. Each room has free
points (50 by default). Any two can be the start and goal of a run.

To use it in another project, copy this folder; it imports nothing else from this repository. The
examples import it as `src.maps`, so change that to its new place. It needs Python 3.10+, NumPy and
SciPy. Only `isaac.py` needs USD (Isaac Sim's Python, or `usd-core`), and only `gazebo_motion.py`
needs Gazebo's Python.

```python
from pathlib import Path

import numpy as np

from src.maps.config import MapConfig
from src.maps.generate import generate_map
from src.maps.gazebo import write_gazebo

room = generate_map(MapConfig(density=0.02), seed=7, name="room")
room.save(Path("maps/room/map.json"))
write_gazebo(room, Path("maps/room/gazebo.sdf"))

start, goal = room.sample_route(np.random.default_rng(0))  # new for each run, at least 15 m apart
centers, sizes = room.boxes(time_s=2.5)  # every block at that time, static ones first
```

| File | Purpose |
|---|---|
| `config.py` | `MapConfig`: every parameter, with units |
| `generate.py` | `generate_map(config, seed)` and its checks |
| `obstacle_map.py` | `ObstacleMap`: the data, `save`, `load`, `boxes()`, `sample_route()` |
| `gazebo.py`, `gazebo_motion.py` | Gazebo world, and the plugin that moves its blocks |
| `isaac.py` | Isaac Sim USD stage with the motion as animation |
| `views.py` | Preview cameras and the fly-through route |
| `style.py` | Colors, walls and room outline shared by both |

## What every map guarantees

- Blocks and points keep `clearance_m` between them at all times.
- Blocks may touch walls but never leave a thin gap, so there is no empty lane along a wall.
- Every point can be reached from every other without waiting for a moving block.
- The same config and seed give the same map. The motion repeats every `loop_s` seconds.
- If the density does not fit, `generate_map` raises `MapError` and says how far it got.

Origin: middle of the floor, z up, meters. The room is closed: a floor, four walls
and a ceiling, all solid. `size_m` is the inner size; the walls stand outside it.

## Gazebo (gz sim 8)

The world file is self-contained, but Gazebo must be able to import the motion plugin:

    export PYTHONPATH=<folder that contains maps/>:$PYTHONPATH
    export GZ_SIM_SYSTEM_PLUGIN_PATH=<folder with libgz-sim8-python-system-loader-system.so>
    gz sim -r maps/room/gazebo.sdf

If the folder is not called `maps`, pass its import path to `write_gazebo`:
`motion_module="NAME.gazebo_motion"`.

## Isaac Sim

Create the file after starting `SimulationApp`:

```python
from src.maps.isaac import set_time, write_isaac
write_isaac(room, Path("maps/room/isaac.usd"))
```

Open or reference `isaac.usd` and play the timeline. To move the blocks from your own step loop
instead, call `set_time(stage, room.dynamic, time_s)`.

Each dynamic block is one or more kinematic bodies of fixed size. A resizing block slides them,
because PhysX ignores a scale that changes over time.

## Another simulator

Read `map.json` with `ObstacleMap.load` and call `boxes(time_s)` each step. If the simulator cannot
rescale solid shapes, use `dynamic.parts()` and `dynamic.part_centers()` as `isaac.py` does.
