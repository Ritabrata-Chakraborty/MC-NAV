"""Greedy flights on held-out maps, on the same routes for every policy.

python -m src.learn.evaluate RUN [RUN...] [--gifs 2] [--split test]
Reads RUN/final.pt or the given --checkpoint. Writes RUN/SPLIT/UPDATE.json, one list per quantity
over all flights.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import config as Config
from src.env.cube_world import CubeWorld, load_maps
from src.env.nav_env import FLYING, METRICS, OUTCOMES, NavEnv, flight_table
from src.learn.ppo import PPO

SHOWN_ROUTE = 3  # of each map that is drawn


class Evaluator:
    """Routes, maps and map times are fixed by the map seeds."""

    def __init__(self, task: Config.TaskConfig, device: str, split: str = "dev") -> None:
        levels, maps = load_maps(split)
        self.levels = torch.tensor(levels, device=device)
        rows = []
        for i, room in enumerate(maps):
            rng = np.random.default_rng([1, room.seed])
            rows += [(i, *room.sample_route(rng, task.min_route_m), rng.uniform(0, room.loop_s))
                     for _ in range(Config.ROUTES_PER_MAP)]
        columns = [torch.tensor(np.array(c), device=device) for c in zip(*rows)]
        self.routes = [columns[0], *(c.float() for c in columns[1:])]
        self.env = NavEnv(CubeWorld(maps, len(rows), device), task, 0)

    @torch.no_grad()
    def fly(self, learner: PPO, shown: tuple[int, ...] = ()) -> dict[str, torch.Tensor]:
        """One column per quantity; self.track holds the shown flights [T, shown, 8]."""
        env, (map_id, start, goal, time_s) = self.env, self.routes
        env.begin(env.ids, map_id, start, goal, time_s)
        result = torch.full_like(map_id, FLYING)
        measured = torch.zeros(len(map_id), len(METRICS), device=env.device)
        obs, track = env.observe(), []

        def snapshot() -> None:
            throttle = env.drones.rotors.throttle.mean(1, keepdim=True)
            track.append(torch.cat([*env.drones.state[:2], throttle], 1)[list(shown)])
        snapshot()
        for _ in range(env.task.max_steps):
            live = result == FLYING
            if not live.any():
                break
            _, outcome = env.advance(learner.policy(obs).mean * live[:, None])
            measured = torch.where(live[:, None], torch.stack([*env.metrics.values()], 1), measured)
            result = torch.where(live, outcome, result)
            obs = env.observe()
            snapshot()
        self.track = torch.stack(track).cpu().numpy()
        ended = torch.cat([result[:, None], map_id[:, None], measured], 1)
        return {"level": self.levels[map_id]} | flight_table(ended, env.task.dt_s)


def save_flights(flights: dict[str, torch.Tensor], path: Path) -> None:
    whole = ("level", "outcome", "map", "steps")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({key: x.long().tolist() if key in whole
                                else [round(v, 4) for v in x.tolist()]
                                for key, x in flights.items()}))


def pick_flights(count: int, num_maps: int) -> tuple[int, ...]:
    """The same route on count maps from the sparsest to the densest, equal for every run."""
    maps = {round(x) for x in np.linspace(0, num_maps - 1, count)} if count else set()
    return tuple(m * Config.ROUTES_PER_MAP + SHOWN_ROUTE for m in sorted(maps))


def load_learner(run: Path, checkpoint: str, device: str) -> tuple[PPO, dict]:
    settings = json.loads((run / "run.json").read_text())
    learner = PPO(Config.TaskConfig(**settings["task"]), Config.METHODS[settings["method"]],
                  Config.PPOConfig(**settings["ppo"]), device)
    saved = torch.load(run / checkpoint, map_location=device, weights_only=True)
    learner.load_state_dict(saved["model"])
    return learner, settings | {"update": saved["update"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--checkpoint", default="final.pt", help="or e.g. iter_00300.pt")
    parser.add_argument("--split", choices=("dev", "test"), default="dev",
                        help="test only after both phases are finished")
    parser.add_argument("--gifs", type=int, default=0, help="flights to draw, spread over maps")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    for run in args.runs:
        learner, settings = load_learner(run, args.checkpoint, args.device)
        # The reward plays no role in greedy flights, but the task has to match the run's sensing.
        evaluator = Evaluator(learner.task, args.device, args.split)
        shown = pick_flights(args.gifs, len(evaluator.env.world.maps))
        flights = evaluator.fly(learner, shown)
        save_flights(flights, run / args.split / f"{settings['update']:05d}.json")
        wins = (flights["outcome"] == OUTCOMES.index("success")).float().mean().item()
        print(f"EVAL {run} {args.split}: success {wins:.1%}", flush=True)
        draw(evaluator, flights, shown, run / "gifs", settings["method"], settings["update"])


def draw(evaluator: Evaluator, flights: dict[str, torch.Tensor], shown: tuple[int, ...], out: Path,
         method: str, update: int) -> None:
    """GIFs of the shown flights of the evaluator's last fly()."""
    from src.draw.chase_gif import Track, make_chase_gif
    for k, i in enumerate(shown):
        room, outcome = evaluator.env.world.maps[int(flights["map"][i])], int(flights["outcome"][i])
        track = evaluator.track[:int(flights["steps"][i]) + 1, k]
        name = (f"{update:05d}_{room.name}_r{i % Config.ROUTES_PER_MAP}"
                f"_{OUTCOMES[outcome]}")
        item = Track(room.name, float(evaluator.routes[3][i]), track[:, :3], track[:, 3:7],
                     evaluator.routes[2][i].cpu().numpy(), track[:, 7], outcome,
                     method, update)
        make_chase_gif(item, out / f"{name}.gif", evaluator.env.device, room)
        print("GIF", out / f"{name}.gif", flush=True)


if __name__ == "__main__":
    main()
