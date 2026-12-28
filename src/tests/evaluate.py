"""Greedy flights on held-out maps with fixed routes, in torch or in Isaac PhysX.

python -m src.tests.evaluate RUN [RUN...] --physics isaac  writes RUN/eval/isaac_UPDATE.json
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import config as Config
from src.env.cube_world import CubeWorld, load_maps
from src.env.nav_env import FLYING, GOAL, HIT, METRICS, OUTCOMES, NavEnv
from src.learn.ppo import PPO

FIRST_ROUTES = 8  # per map: those flown in iterations 1 and 2


class Evaluator:
    """Flies the same routes, map times and maps for every policy."""

    def __init__(self, task: Config.TaskConfig, device: str, split: str = "dev",
                 physics: str = "torch") -> None:
        self.levels, maps = load_maps(split)
        rows = []
        for i, room in enumerate(maps):
            rng = np.random.default_rng([1, room.seed])
            rows += [(i, *room.sample_route(rng, task.min_route_m), rng.uniform(0, room.loop_s))
                     for _ in range(Config.ROUTES_PER_MAP)]
        columns = [torch.tensor(np.array(c), device=device) for c in zip(*rows)]
        self.routes = [columns[0], *(c.float() for c in columns[1:])]
        if physics == "isaac":
            from src.env.isaac_drones import IsaacDrones as Drones
        else:
            from src.env.free_drones import FreeDrones as Drones
        drones = Drones(len(rows), device)  # Isaac has to start before CubeWorld loads Warp
        self.env = NavEnv(CubeWorld(maps, len(rows), device), drones, task, 0)

    @torch.no_grad()
    def fly(self, learner: PPO, shown: tuple[int, ...] = ()) -> tuple[dict, list[dict]]:
        """Summary and one row per flight; self.track holds the shown flights [T, shown, 8]."""
        env, (map_id, start, goal, time_s) = self.env, self.routes
        env.begin(env.ids, map_id, start, goal, time_s)
        result = torch.full_like(map_id, FLYING)
        measured = torch.zeros(len(map_id), len(METRICS), device=env.device)
        obs, track = env.observe(), []

        def snapshot() -> None:
            throttle = env.drones.model.throttle.mean(1, keepdim=True).to(env.device)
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
        straight = (goal - start).norm(dim=1).tolist()
        rows = [{"map": env.world.maps[m].name, "level": self.levels[m], "outcome": OUTCOMES[r],
                 "straight_m": d, "climb_m": h} | dict(zip(METRICS, values))
                for m, r, d, h, values in zip(map_id.tolist(), result.tolist(), straight,
                                              (goal - start)[:, 2].tolist(), measured.tolist())]
        return summarize(rows, env.task.dt_s), rows


def summarize(rows: list[dict], dt_s: float) -> dict:
    """Rates over all flights and motion over the arrivals."""
    count, outcomes = len(rows), Counter(row["outcome"] for row in rows)
    won = [row for row in rows if row["outcome"] == OUTCOMES[GOAL]]
    first = [row for i, row in enumerate(rows) if i % Config.ROUTES_PER_MAP < FIRST_ROUTES]
    out = {name: outcomes[name] / count for name in OUTCOMES}
    out["collision"] = sum(out[name] for name in OUTCOMES[HIT:])
    out["success_first_routes"] = sum(r["outcome"] == OUTCOMES[GOAL] for r in first) / len(first)
    levels = [[row["outcome"] == OUTCOMES[GOAL] for row in rows if row["level"] == k]
              for k in range(len(Config.MAPS))]
    out["success_by_level"] = [round(sum(x) / len(x), 3) if x else None for x in levels]
    if won:
        steps = sum(r["steps"] for r in won)
        out |= {"time_s": steps * dt_s / len(won),
                "speed_mps": sum(r["path_m"] for r in won) / (steps * dt_s),
                "top_speed_mps": float(np.median([r["top_speed_mps"] for r in won])),
                "max_tilt_deg": float(np.median([r["max_tilt_deg"] for r in won])),
                "jerk_rms_mps3": (sum(r["jerk_sq"] for r in won) / steps) ** 0.5,
                "action_change_rms": (sum(r["change"] for r in won) / steps / 4) ** 0.5,
                "tilt_over_60_share": sum(r["tilt_over_60_s"] for r in won) / (steps * dt_s)}
    return out


def load_learner(path: Path, device: str) -> tuple[PPO, dict]:
    settings = json.loads((path.parent / "run.json").read_text())
    learner = PPO(Config.TaskConfig(**settings["task"]), Config.METHODS[settings["method"]],
                  Config.PPOConfig(**settings["ppo"]), device)
    saved = torch.load(path, map_location=device, weights_only=True)
    learner.load_state_dict(saved["learner"]["model"])
    return learner, settings | {"update": saved["update"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--checkpoint", default="last.pt")
    parser.add_argument("--split", choices=("dev", "test"), default="dev",
                        help="test only once the methods are final")
    parser.add_argument("--physics", choices=("torch", "isaac"), default="isaac")
    parser.add_argument("--gifs", type=int, default=0, help="flights to draw, spread over maps")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    evaluator = None
    for run in args.runs:
        learner, settings = load_learner(run / args.checkpoint, args.device)
        task = Config.TaskConfig(**settings["task"])
        if evaluator is None:  # Isaac can only start once
            evaluator = Evaluator(task, args.device, args.split, args.physics)
        elif evaluator.env.task != task:
            print(f"SKIP {run}: other task settings than the first run", flush=True)
            continue
        count = len(evaluator.routes[0])
        shown = tuple(range(3, count, count // args.gifs))[:args.gifs] if args.gifs else ()
        summary, rows = evaluator.fly(learner, shown)
        name = f"{args.physics}_{args.split}_{settings['update']:05d}"
        (run / "eval").mkdir(exist_ok=True)
        (run / "eval" / f"{name}.json").write_text(json.dumps(summary | {"flights": rows}))
        print("EVAL", run.name, name, json.dumps(summary), flush=True)
        draw(evaluator, rows, shown, run / "gifs", settings, args.device)


def draw(evaluator: Evaluator, rows: list[dict], shown: tuple[int, ...], out: Path,
         settings: dict, device: str) -> None:
    from src.draw.chase_gif import Track, make_chase_gif
    for k, i in enumerate(shown):
        row, track = rows[i], evaluator.track[:int(rows[i]["steps"]) + 1, k]
        name = f"{settings['update']:05d}_{row['map']}_r{i % Config.ROUTES_PER_MAP}_{row['outcome']}"
        item = Track(row["map"], float(evaluator.routes[3][i]), track[:, :3], track[:, 3:7],
                     evaluator.routes[2][i].cpu().numpy(), track[:, 7],
                     OUTCOMES.index(row["outcome"]), settings["method"], settings["update"])
        item.save(out.parent / "tracks" / f"{name}.npz")
        make_chase_gif(item, out / f"{name}.gif", device)


if __name__ == "__main__":
    from src.env.isaac_drones import run_and_exit
    run_and_exit(main)
