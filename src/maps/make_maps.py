"""Generate the missing maps of a split as MAPS_DIR/NAME_sSEED/map.json.

python -m src.maps.make_maps train dev
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import config as Config
from src.maps.generate import MapError, generate_map


def make_map(level: int, name: str) -> None:
    begin = time.time()
    room = generate_map(list(Config.MAPS.values())[level], int(name.rsplit("_s", 1)[1]), name)
    room.save(Config.MAPS_DIR / name / "map.json")
    print(f"MAP {name}: density {room.density():.4f}, {len(room.static_center)} static, "
          f"{len(room.dynamic)} dynamic, {time.time() - begin:.1f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("splits", nargs="+", choices=Config.MAP_SEEDS)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    names = [item for split in args.splits for item in Config.map_names(split)
             if not (Config.MAPS_DIR / item[1] / "map.json").exists()]
    if not names:
        return
    names.sort(reverse=True)  # the densest take longest
    try:
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(make_map, *zip(*names)))
    except MapError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
