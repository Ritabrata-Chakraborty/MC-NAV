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
    import numpy as np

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
    parser.add_argument("--until", type=int, help="stop watching after this checkpoint")
    parser.add_argument("--baseline", type=Path, help="replay matched legacy checkpoints")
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
    from src.draw.agile import plot_comparison, plot_trace, trace_routes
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
                if args.until is None or int(path.stem[5:]) <= args.until
                if not (run / "eval" / args.split / f"{path.stem}.json").exists()]
        for run, path in sorted(todo, key=lambda item: item[1].name):
            begin = time.time()
            settings = json.loads((run / "run.json").read_text())
            update = int(path.stem[5:])
            route = random_route(update, len(routes[0]))
            flights, (track,), motion = fly(path, settings, world, drones, routes, levels, [route])
            flown = time.time()
            name = f"{path.stem}_{track.map_name}_r{route % ROUTES_PER_MAP}"
            track.save(run / "tracks" / f"{name}.npz")
            make_chase_gif(track, run / "gifs" / f"{name}.gif", args.device)
            plot_trace(motion, flights, trace_routes(flights, route), track.step_s,
                       run / "tracks" / f"{path.stem}_motion.png")
            rates = {name: sum(f["outcome"] == name for f in flights) / len(flights)
                     for name in OUTCOMES}
            rates["collision"] = sum(rates[name] for name in OUTCOMES[HIT:])
            result = {"method": settings["method"], "seed": settings["seed"], "split": args.split,
                      "update": update, **rates, "flights": flights}
            if args.baseline and (reference := args.baseline / path.name).is_file():
                legacy = json.loads((args.baseline / "run.json").read_text())
                baseline, _, reference_motion = fly(reference, legacy, world, drones, routes,
                                                    levels, [])
                ref_path = run / "baseline" / args.split / f"{path.stem}.json"
                write_json(ref_path, {"update": update, "flights": baseline})
                compare = run / "comparisons"
                compare.mkdir(exist_ok=True)
                plot_comparison(baseline, flights, compare / f"{path.stem}.png")
                plot_trace(reference_motion, baseline, trace_routes(flights, route), track.step_s,
                           compare / f"{path.stem}_legacy_motion.png")
            out = run / "eval" / args.split / f"{path.stem}.json"
            write_json(out, result)
            print("EVAL", run.name, path.stem, {k: round(v, 3) for k, v in rates.items()},
                  f"fly {flown - begin:.0f} s, draw {time.time() - flown:.0f} s", flush=True)
            subprocess.run([sys.executable, "-m", "src.draw.plot", "--results", run.parent,
                            "--out", run.parent / "plots", "--split", args.split])
        if not args.watch or all(is_finished(run, args.split, args.until) for run in args.runs):
            break
        time.sleep(30)


def write_json(path: Path, value: dict) -> None:
    """Publish a complete evaluation after all associated artifacts are written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, allow_nan=False))
    pending.replace(path)


def is_finished(run: Path, split: str, until: int | None = None) -> bool:
    """True once the last checkpoint of the run is there and evaluated."""
    if not (run / "run.json").exists():
        return False
    last = json.loads((run / "run.json").read_text())["ppo"]["updates"]
    if (completion := run / "completion.json").exists():
        last = json.loads(completion.read_text())["update"]
    if until is not None:
        last = min(last, until)
    return (run / f"eval/{split}/iter_{last:05d}.json").exists()


def fly(path: Path, settings: dict, world: "CubeWorld", drones: "IsaacDrones", routes: list,
        levels: list[int], shown: list[int]) -> tuple[list[dict], list["Track"], "np.ndarray"]:
    """Greedy flights from every route. Returns one row per flight and the tracks of shown."""
    import torch

    from src.dnav.dnav_paper import Encoder
    from src.dnav.dnav_world import quat_to_matrix
    from src.draw.agile import summarize_motion
    from src.draw.chase_gif import Track
    from src.env.acro import ACT_DIM, make_command
    from src.env.nav_env import FLIGHT_KEYS, GOAL, HIT, OUTCOMES, TIMEOUT, NavEnv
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
    measured = torch.zeros(count, len(FLIGHT_KEYS), device=device)
    recovery_steps = round(1.0 / task.dt_s)
    hit_after_goal = torch.zeros_like(result, dtype=torch.bool)
    diagnostic_steps = steps.clone()

    def snapshot() -> torch.Tensor:
        """Position, attitude and mean throttle [shown, 8] now."""
        throttle = drones.model.throttle.mean(1, keepdim=True).to(device)
        return torch.cat([*drones.state[:2], throttle], 1)[shown]

    recorded, motion = [snapshot()], []
    dive_column = FLIGHT_KEYS.index("powered_dive_s")
    for tick in range(task.max_steps + recovery_steps):
        is_flying = (result == TIMEOUT) & (tick < task.max_steps)
        following = ((result == GOAL) & (measured[:, dive_column] >= 0.0999)
                     & (tick - steps < recovery_steps) & ~hit_after_goal)
        active = is_flying | following
        if not active.any():
            break
        action, _ = learner.act(obs, is_greedy=True)
        action = torch.where(active[:, None], action, 0.5)
        obs, _, outcome = env.advance(action)
        recorded.append(snapshot())
        pos, quat, velocity, spin = drones.state
        rot = quat_to_matrix(quat)
        rates = (rot.mT @ spin.unsqueeze(-1)).squeeze(-1)
        command = make_command(task, action)
        throttle = drones.model.throttle.to(device)
        motion.append(torch.stack([
            (goal - pos).norm(dim=1), env.step_clearance, velocity.norm(dim=1),
            velocity[:, 2], env.acc[:, 2], rot[:, 2, 2].clamp(-1, 1).acos().rad2deg(),
            command[:, 0], throttle.square().mean(1), env.step_jerk,
            (rates - command[:, 1:]).norm(dim=1), throttle.amax(1), pos[:, 2],
        ], dim=1))
        result = torch.where(is_flying, outcome, result)
        steps += is_flying
        diagnostic_steps += active
        hit_after_goal |= following & (outcome >= HIT)
        metrics = torch.stack([getattr(env, key) for key in FLIGHT_KEYS], dim=1)
        measured = torch.where(is_flying[:, None], metrics, measured)

    straight_m = (goal - start).norm(dim=1)
    climb_m = goal[:, 2] - start[:, 2]
    values = zip(map_id.tolist(), result.tolist(), steps.tolist(), straight_m.tolist(),
                 climb_m.tolist(), measured.tolist())
    flights = [{"level": levels[m], "map": world.maps[m].name, "outcome": OUTCOMES[r],
                "time_s": s * task.dt_s, "straight_m": d, "climb_m": h}
               | dict(zip(FLIGHT_KEYS, row)) for m, r, s, d, h, row in values]
    telemetry = torch.stack(motion).cpu().numpy()
    for i, (flight, n, extended, hit) in enumerate(zip(flights, steps.tolist(),
                                                        diagnostic_steps.tolist(),
                                                        hit_after_goal.tolist())):
        flight.update(route_id=i, obstacle_phase_s=float(begin_s[i]),
                      start_m=start[i].tolist(), goal_m=goal[i].tolist(),
                      **summarize_motion(telemetry[:extended, i], n, task.dt_s, hit))
    track = torch.stack(recorded).cpu().numpy()  # [T, shown, 8]
    tracks = []
    for k, i in enumerate(shown):
        rows = track[:int(steps[i]) + 1, k]
        tracks.append(Track(world.maps[int(map_id[i])].name, float(begin_s[i]), rows[:, :3],
                            rows[:, 3:7], goal[i].cpu().numpy(), rows[:, 7], int(result[i]),
                            settings["method"], int(path.stem[5:]), task.dt_s))
    return flights, tracks, telemetry


if __name__ == "__main__":
    from src.env.isaac_drones import run_and_exit
    run_and_exit(lambda: evaluate(parse_args()))
