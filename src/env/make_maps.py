"""Generate the maps in config.MAPS and save each for Gazebo and Isaac.

Each map gets a folder OUT/NAME_sSEED with map.json (simulator-neutral), gazebo.sdf and
isaac.usd. The Isaac file needs Isaac Sim's Python; the other two need only NumPy and SciPy.
--split makes the maps of the training, development or test split that do not exist yet, as
map.json only, which is all that training and evaluation read.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import config as Config
from src.maps.config import MapConfig
from src.maps.gazebo import write_gazebo
from src.maps.generate import MapError, generate_map
from src.maps.obstacle_map import ObstacleMap

ROOT = Path(__file__).resolve().parents[2]

ENGINES = ("gazebo", "isaac")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--maps", nargs="+", choices=Config.MAPS, default=list(Config.MAPS))
    parser.add_argument("--seeds", type=int, nargs="+",
                        help="default: the map's position in config.MAPS, so each map has its own "
                             "layout and points")
    parser.add_argument("--density", type=float, help="override the config, e.g. 0.02 for 2%%")
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=["gazebo"])
    parser.add_argument("--split", nargs="+", choices=Config.MAP_SEEDS, default=[])
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--out", type=Path, default=ROOT / "maps")
    return parser.parse_args()


def make_map(name: str, config: MapConfig, seed: int, out: Path) -> tuple[ObstacleMap, Path]:
    """Generate one map and save its map.json."""
    begin = time.time()
    obstacle_map = generate_map(config, seed, name)
    obstacle_map.save(out / name / "map.json")
    print(f"MAP {name}: density {obstacle_map.density():.4f}, "
          f"{len(obstacle_map.static_center)} static, {len(obstacle_map.dynamic)} dynamic, "
          f"{len(obstacle_map.points)} points, {time.time() - begin:.1f} s", flush=True)
    return obstacle_map, out / name


def plan_split(args: argparse.Namespace) -> list[tuple[str, MapConfig, int]]:
    """Missing maps of the chosen splits, densest first because they take longest."""
    presets = list(Config.MAPS.values())
    names = [item for split in args.split for item in Config.map_names(split)]
    return [(name, presets[level], int(name.rsplit("_s", 1)[1]))
            for level, name in sorted(names, reverse=True)
            if not (args.out / name / "map.json").exists()]


def plan_maps(args: argparse.Namespace) -> list[tuple[str, MapConfig, int]]:
    """Name, config and seed of the maps chosen with --maps, --seeds and --density."""
    plan = []
    for name in args.maps:
        config, suffix = Config.MAPS[name], ""
        if args.density is not None:
            config, suffix = replace(config, density=args.density), f"_d{args.density:g}"
        for seed in args.seeds or [list(Config.MAPS).index(name)]:
            plan.append((f"{name}{suffix}_s{seed}", config, seed))
    return plan


def main() -> None:
    args = parse_args()
    plan = plan_split(args) if args.split else plan_maps(args)
    try:
        with ProcessPoolExecutor(args.jobs) as pool:
            made = list(pool.map(make_map, *zip(*plan), [args.out] * len(plan))) if plan else []
    except MapError as error:
        sys.exit(str(error))
    if args.split:
        return
    if "gazebo" in args.engines:
        for obstacle_map, folder in made:
            write_gazebo(obstacle_map, folder / "gazebo.sdf")
    if "isaac" in args.engines:
        save_isaac(made)


def save_isaac(made: list[tuple[ObstacleMap, Path]]) -> None:
    """Runs last, because Isaac can hang on shutdown and the process must be ended by force."""
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True})  # noqa: F841
    code = 0
    try:
        from src.maps.isaac import write_isaac
        for obstacle_map, folder in made:
            write_isaac(obstacle_map, folder / "isaac.usd")
            print(f"USD {folder / 'isaac.usd'}", flush=True)
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stdout)
        code = 1
    sys.stdout.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
