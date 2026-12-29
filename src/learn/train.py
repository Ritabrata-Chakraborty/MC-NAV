"""Train one method on the GPU.

python -m src.learn.train no_her/screen/normal/mc_sum_s0 --method mc_sum --setting normal --seed 0
Writes under results/: run.json, log.jsonl, and every 100 updates dev/UPDATE.json and iter_UPDATE.pt
(the networks). last.pt holds everything to resume and is replaced by final.pt at the end, when
three flights are also drawn as gifs/*.gif.
The same command resumes exactly where the last checkpoint was made.
"""

import argparse
import json
import math
import time
import traceback
from dataclasses import asdict, fields, replace
from pathlib import Path

import torch

import config as Config
from src.env.cube_world import CubeWorld, load_maps
from src.env.nav_env import GOAL, OUTCOMES, NavEnv, flight_table
from src.learn.evaluate import Evaluator, draw, pick_flights, save_flights
from src.learn.hindsight import relabel
from src.learn.ppo import PPO, collect

LOG_EVERY, EVAL_EVERY = 10, 100  # updates; checkpoints are made with the evaluations
GIFS = 3  # after the last evaluation


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="folder under results/")
    parser.add_argument("--method", choices=Config.METHODS, required=True)
    parser.add_argument("--setting", choices=Config.SETTINGS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="GROUP.KEY=VALUE",
                        help="change a task or ppo setting, e.g. ppo.gamma=0.99")
    parser.add_argument("--replay", nargs="*", default=[], metavar="RUN",
                        help="use the mean channel weights recorded in these runs on the rewards")
    parser.add_argument("--hindsight", action="store_true", help="the HER add-on, hindsight.py")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def override(group: str, default: object, changes: list[str]) -> object:
    """default with the changes that start with "group."; values are JSON."""
    known, values = {f.name for f in fields(default)}, {}
    for change in changes:
        key, value = change.split("=", 1)
        prefix, key = key.split(".", 1)
        if prefix not in ("task", "ppo"):
            raise ValueError(f"unknown group in {change}")
        if prefix == group:
            if key not in known:
                raise ValueError(f"unknown setting {change}")
            values[key] = json.loads(value)
    return replace(default, **values)


def map_odds(levels: torch.Tensor, update: int) -> torch.Tensor:
    """Equal odds for every open density, and for the maps within it."""
    return (levels < Config.open_levels(update)).float() / torch.bincount(levels)[levels]


def recorded_weights(runs: list[str]) -> list[list[float]]:
    """Mean over runs of the channel weights in each log row, one row per LOG_EVERY updates."""
    logs = [read_log(Config.RESULTS_DIR / run / "log.jsonl") for run in runs]
    return [[sum(row[f"weight/{c}"] for row in rows) / len(rows) for c in Config.CHANNELS]
            for rows in zip(*logs, strict=True)]


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(ended: torch.Tensor, levels: torch.Tensor, dt_s: float) -> dict:
    """Rates and means over training flights."""
    flights = flight_table(ended, dt_s)
    outcome, level = flights.pop("outcome"), levels[flights.pop("map").long()]
    out = {name: (outcome == k).float().mean().item() for k, name in enumerate(OUTCOMES)}
    wins = [(outcome[level == k] == GOAL).float().mean().item() for k in range(len(Config.MAPS))]
    out["success_by_level"] = [None if math.isnan(w) else round(w, 3) for w in wins]
    return out | {"flights": len(ended)} | {f"flight/{k}": x.mean().item()
                                            for k, x in flights.items()}


def write_settings(out: Path, settings: dict) -> None:
    """Refuse to continue a run whose settings differ."""
    settings = json.loads(json.dumps(settings))
    path = out / "run.json"
    if path.exists() and json.loads(path.read_text()) != settings:
        raise ValueError(f"{out} holds a run with other settings")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2))


def train(args: argparse.Namespace) -> None:
    out, device = Config.RESULTS_DIR / args.run, args.device
    task = override("task", replace(Config.TaskConfig(), **Config.SETTINGS[args.setting]), args.set)
    ppo = override("ppo", Config.PPOConfig(), args.set)
    write_settings(out, {
        "method": args.method, "setting": args.setting, "seed": args.seed, "updates": args.updates,
        "hindsight": args.hindsight, "replay": args.replay, "task": asdict(task),
        "ppo": asdict(ppo)})
    if (out / "final.pt").exists():
        print(f"{args.run} is finished", flush=True)
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    levels, maps = load_maps("train")
    levels = torch.tensor(levels, device=device)
    env = NavEnv(CubeWorld(maps, ppo.num_envs, device), task, args.seed)
    learner = PPO(task, Config.METHODS[args.method], ppo, device, args.seed)
    evaluator = Evaluator(task, device)
    weights = recorded_weights(args.replay) if args.replay else None

    log_path, begin = out / "log.jsonl", 0
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location=device, weights_only=True)
        learner.restore(saved["learner"])
        env.load_state_dict(saved["env"])
        obs, begin = saved["obs"], saved["update"]
        print(f"RESUME after update {begin}", flush=True)
    else:
        env.map_odds = map_odds(levels, 1)
        obs = env.start()
    # Rows logged after the last checkpoint are flown again.
    kept = [r for r in read_log(log_path) if r["update"] <= begin] if log_path.exists() else []
    log_path.write_text("".join(json.dumps(row) + "\n" for row in kept))

    stats, rewards, clock = [], [], time.time()
    for update in range(begin + 1, args.updates + 1):
        env.map_odds = map_odds(levels, update)
        if weights:
            row = weights[min((update - 1) // LOG_EVERY, len(weights) - 1)]
            learner.reward_weight.copy_(torch.tensor(row))
        rollout, obs = collect(env, learner, obs)
        extra = relabel(rollout, task, learner.rng["hindsight"]) if args.hindsight else None
        stats.append(learner.update(rollout, obs, extra))
        if not all(map(math.isfinite, stats[-1].values())):
            raise FloatingPointError(f"update {update}: {stats[-1]}")
        rewards.append(rollout["reward"].mean((0, 1)))
        is_last = update == args.updates
        if update % LOG_EVERY == 0 or is_last:
            row = {"update": update, "steps": update * ppo.num_envs * ppo.rollout_steps,
                   "open_levels": Config.open_levels(update)}
            if env.finished:
                row |= summarize(torch.cat(env.finished), levels, task.dt_s)
                env.finished.clear()
            row |= {key: sum(s[key] for s in stats) / len(stats) for key in stats[0]}
            row |= dict(zip((f"reward/{c}" for c in Config.CHANNELS),
                            torch.stack(rewards).mean(0).tolist()))
            row["s_per_update"] = (time.time() - clock) / len(stats)
            with log_path.open("a") as log:
                log.write(json.dumps(row) + "\n")
            keys = ("update", "open_levels", "success", "kl", "std", "explained/sum",
                    "s_per_update")
            print("TRAIN", {k: round(row[k], 4) for k in keys if k in row}, flush=True)
            stats, rewards = [], []
        if update % EVAL_EVERY == 0 or is_last:
            shown = pick_flights(GIFS, len(evaluator.env.world.maps)) if is_last else ()
            flights = evaluator.fly(learner, shown)
            save_flights(flights, out / "dev" / f"{update:05d}.json")
            wins = (flights["outcome"] == GOAL).float().mean().item()
            print(f"EVAL update {update}: success {wins:.1%}", flush=True)
            networks = out / ("final.pt" if is_last else f"iter_{update:05d}.pt")
            torch.save({"update": update, "model": learner.state_dict()}, out / "tmp.pt")
            (out / "tmp.pt").replace(networks)
            if is_last:
                (out / "last.pt").unlink(missing_ok=True)
                try:
                    draw(evaluator, flights, shown, out / "gifs", args.method, update)
                except Exception:  # the run itself is complete, so the queue can go on
                    traceback.print_exc()
            else:
                torch.save({"update": update, "learner": learner.checkpoint(),
                            "env": env.state_dict(), "obs": obs}, out / "tmp.pt")
                (out / "tmp.pt").replace(out / "last.pt")
        if update % LOG_EVERY == 0:
            clock = time.time()


if __name__ == "__main__":
    train(parse_args())
