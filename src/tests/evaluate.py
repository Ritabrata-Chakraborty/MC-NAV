"""Fly the kept checkpoints of training runs on held-out maps and draw chase-camera GIFs.

Every checkpoint gets the same routes, map times and maps. Writes RUN/eval/SPLIT/iter_N.json
(one row per flight) and RUN/gifs/iter_N_MAP_rROUTE.gif for one random route. Results that exist
are skipped; --watch keeps going until training has finished.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import config as Config

if TYPE_CHECKING:  # Isaac has to start before these load
    from src.draw.chase_gif import Track
    from src.env.cube_world import CubeWorld
    from src.env.isaac_drones import IsaacDrones

ROUTES_PER_MAP = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--split", choices=("dev", "test"), default="dev",
                        help="test only once the methods are final")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def random_route(update: int, count: int) -> int:
    """The route to draw: random, new at each checkpoint, the same for every method and seed."""
    import numpy as np

    from src.learn.train import KEEP_EVERY

    return int(np.random.default_rng(2).permutation(count)[update // KEEP_EVERY % count])


def evaluate(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from src.draw.chase_gif import make_chase_gif
    from src.env.cube_world import CubeWorld, load_maps
    from src.env.isaac_drones import IsaacDrones
    from src.env.nav_env import HIT, OUTCOMES

    levels, maps = load_maps(args.split)
    routes = []  # map index, start, goal, map time
    for i, room in enumerate(maps):
        rng = np.random.default_rng([1, room.seed])
        routes += [(i, *room.sample_route(rng, Config.TaskConfig.min_route_m),
                    rng.uniform(0, room.loop_s)) for _ in range(ROUTES_PER_MAP)]
    columns = [torch.tensor(np.array(c), device=args.device) for c in zip(*routes)]
    routes = [columns[0]] + [c.float() for c in columns[1:]]
    drones = IsaacDrones(len(routes[0]), args.device)
    world = CubeWorld(maps, len(routes[0]), args.device)

    while True:
        todo = [(run, path) for run in args.runs for path in sorted(run.glob("iter_*.pt"))
                if not (run / "eval" / args.split / f"{path.stem}.json").exists()]
        for run, path in sorted(todo, key=lambda item: item[1].name):
            begin = time.time()
            settings = json.loads((run / "run.json").read_text())
            update = int(path.stem[5:])
            route = random_route(update, len(routes[0]))
            flights, (track,) = fly(path, settings, world, drones, routes, levels, [route])
            flown = time.time()
            name = f"{path.stem}_{track.map_name}_r{route % ROUTES_PER_MAP}"
            track.save(run / "tracks" / f"{name}.npz")
            make_chase_gif(track, run / "gifs" / f"{name}.gif", args.device)
            rates = {name: sum(f["outcome"] == name for f in flights) / len(flights)
                     for name in OUTCOMES}
            rates["collision"] = sum(rates[name] for name in OUTCOMES[HIT:])
            result = {"method": settings["method"], "seed": settings["seed"], "split": args.split,
                      "update": update, **rates, "flights": flights}
            out = run / "eval" / args.split / f"{path.stem}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            # Last and in one step, so its presence means all is done.
            out.with_suffix(".tmp").write_text(json.dumps(result))
            out.with_suffix(".tmp").replace(out)
            print("EVAL", run.name, path.stem, {k: round(v, 3) for k, v in rates.items()},
                  f"fly {flown - begin:.0f} s, draw {time.time() - flown:.0f} s", flush=True)
            subprocess.run([sys.executable, "-m", "src.draw.plot", "--results", run.parent,
                            "--out", run.parent / "plots", "--split", args.split])
        if not args.watch or all(is_finished(run, args.split) for run in args.runs):
            break
        time.sleep(30)


def is_finished(run: Path, split: str) -> bool:
    """True once the last checkpoint of the run is there and evaluated."""
    if not (run / "run.json").exists():
        return False
    last = json.loads((run / "run.json").read_text())["ppo"]["updates"]
    return (run / f"eval/{split}/iter_{last:05d}.json").exists()


def fly(path: Path, settings: dict, world: "CubeWorld", drones: "IsaacDrones", routes: list,
        levels: list[int], shown: list[int]) -> tuple[list[dict], list["Track"]]:
    """Greedy flights from every route. Returns one row per flight and the tracks of shown."""
    import torch

    from src.dnav.dnav_paper import Encoder
    from src.draw.chase_gif import Track
    from src.env.acro import ACT_DIM
    from src.env.nav_env import FLIGHT_KEYS, OUTCOMES, TIMEOUT, NavEnv
    from src.learn.ppo import PPO

    task, device = Config.TaskConfig(**settings["task_config"]), world.device
    learner = PPO(lambda width: Encoder(task, width), ACT_DIM,
                  Config.MethodConfig(**settings["method_config"]), device=device)
    learner.load_state_dict(
        torch.load(path, map_location=device, weights_only=True)["learner"]["model"])
    env = NavEnv(world, drones, task, seed=0)
    map_id, start, goal, begin_s = routes
    env.begin(env.ids, map_id, start, goal, begin_s)
    obs = env.observe(env.ids)
    count = len(map_id)
    result = torch.zeros(count, dtype=torch.long, device=device)
    steps = torch.zeros_like(result)
    measured = {key: torch.zeros(count, device=device) for key in FLIGHT_KEYS}

    def snapshot() -> torch.Tensor:
        """Position, attitude and mean throttle [shown, 8] now."""
        throttle = drones.model.throttle.mean(1, keepdim=True).to(device)
        return torch.cat([*drones.state[:2], throttle], 1)[shown]

    recorded = [snapshot()]
    for _ in range(task.max_steps):
        is_flying = result == TIMEOUT
        action, _ = learner.act(obs, is_greedy=True)
        obs, _, outcome = env.advance(torch.where(is_flying[:, None], action, 0.5))
        recorded.append(snapshot())
        result = torch.where(is_flying, outcome, result)
        steps += is_flying
        for key, value in measured.items():
            measured[key] = torch.where(is_flying, getattr(env, key), value)
        if (result != TIMEOUT).all():
            break

    straight_m = (goal - start).norm(dim=1)
    climb_m = goal[:, 2] - start[:, 2]
    values = zip(map_id.tolist(), result.tolist(), steps.tolist(), straight_m.tolist(),
                 climb_m.tolist(), torch.stack(list(measured.values()), 1).tolist())
    flights = [{"level": levels[m], "map": world.maps[m].name, "outcome": OUTCOMES[r],
                "time_s": s * task.dt_s, "straight_m": d, "climb_m": h}
               | dict(zip(FLIGHT_KEYS, row)) for m, r, s, d, h, row in values]
    track = torch.stack(recorded).cpu().numpy()  # [T, shown, 8]
    tracks = []
    for k, i in enumerate(shown):
        rows = track[:int(steps[i]) + 1, k]
        tracks.append(Track(world.maps[int(map_id[i])].name, float(begin_s[i]), rows[:, :3],
                            rows[:, 3:7], goal[i].cpu().numpy(), rows[:, 7], int(result[i]),
                            settings["method"], int(path.stem[5:]), task.dt_s))
    return flights, tracks


if __name__ == "__main__":
    from src.env.isaac_drones import run_and_exit
    run_and_exit(lambda: evaluate(parse_args()))
