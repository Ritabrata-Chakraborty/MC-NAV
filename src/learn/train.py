"""Train one method on the GPU. Writes RUN/run.json, log.jsonl, eval.jsonl, last.pt and iter_N.pt.

The same command resumes. Settings change with --set, e.g. --set task.hit_cost=5 ppo.gamma=0.995
"""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import torch

import config as Config
from src.env.cube_world import CubeWorld, load_maps
from src.env.free_drones import FreeDrones
from src.env.nav_env import GOAL, HIT, METRICS, OUTCOMES, NavEnv
from src.learn.ppo import PPO, collect
from src.tests.evaluate import Evaluator

LOG_EVERY, EVAL_EVERY, SAVE_EVERY = 10, 100, 100  # updates
GATE_EPISODES = 500  # on the densest open level before it is judged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="folder under results/iter-3")
    parser.add_argument("--method", choices=Config.METHODS, default="single")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--set", nargs="*", default=[], metavar="GROUP.KEY=VALUE")
    parser.add_argument("--max-level", type=int, default=len(Config.MAPS) - 1,
                        help="densest map level to train on")
    parser.add_argument("--init", type=Path, help="start from the weights of this checkpoint")
    parser.add_argument("--stop", type=int, help="end after this update")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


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


class Curriculum:
    """Opens the next density once the densest open one succeeds often enough."""

    def __init__(self, levels: list[int], max_level: int, device: str) -> None:
        self.level_of = torch.tensor(levels, device=device)
        self.per_level = torch.bincount(self.level_of)
        self.max_level, self.top = max_level, min(Config.START_LEVELS - 1, max_level)
        self.flights = self.wins = 0

    def odds(self) -> torch.Tensor:
        """The densest open level gets a double share until all are open."""
        level = torch.arange(len(self.per_level), device=self.level_of.device)
        share = (level <= self.top).float()
        if self.top < self.max_level:
            share[self.top] *= 2
        return (share / self.per_level)[self.level_of]

    def record(self, ended: torch.Tensor) -> None:
        """ended: rows of NavEnv.finished."""
        won = ended[self.level_of[ended[:, 1].long()] == self.top, 0] == GOAL
        self.flights, self.wins = self.flights + len(won), self.wins + int(won.sum())
        if self.flights >= GATE_EPISODES:
            if self.wins / self.flights >= Config.UNLOCK_SUCCESS and self.top < self.max_level:
                self.top += 1
            self.flights = self.wins = 0


def summarize(ended: torch.Tensor, level_of: torch.Tensor) -> dict:
    """Rates and means over training episodes."""
    outcome, level = ended[:, 0], level_of[ended[:, 1].long()]
    out = {name: (outcome == i).float().mean().item() for i, name in enumerate(OUTCOMES)}
    out["collision"], out["episodes"] = (outcome >= HIT).float().mean().item(), len(ended)
    out |= {f"episode_{k}": v for k, v in zip(METRICS, ended[:, 2:].mean(0).tolist())}
    wins = [(outcome[level == k] == GOAL).float().mean().item() for k in range(len(Config.MAPS))]
    out["success_by_level"] = [None if math.isnan(w) else round(w, 3) for w in wins]
    return out


def train(args: argparse.Namespace) -> None:
    out, device = Config.RESULTS_DIR / args.name, args.device
    task = override("task", Config.TaskConfig(), args.set)
    ppo = override("ppo", Config.PPOConfig(), args.set)
    settings = json.loads(json.dumps({
        "method": args.method, "seed": args.seed, "task": asdict(task), "ppo": asdict(ppo),
        "max_level": args.max_level, "init": str(args.init) if args.init else None}))
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists():
        old = json.loads((out / "run.json").read_text())
        if any(old[key] != value for key, value in settings.items()):
            raise ValueError(f"{out} holds a run with other settings; choose another name")
    (out / "run.json").write_text(json.dumps(
        settings | {"torch": torch.__version__, "python": sys.version.split()[0]}, indent=2))

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    levels, maps = load_maps("train")
    env = NavEnv(CubeWorld(maps, ppo.num_envs, device), FreeDrones(ppo.num_envs, device), task,
                 args.seed)
    learner = PPO(task, Config.METHODS[args.method], ppo, device)
    curriculum = Curriculum(levels, args.max_level, device)
    evaluator = Evaluator(task, device)

    begin = 0
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location=device, weights_only=True)
        learner.restore(saved["learner"])
        begin, curriculum.top = saved["update"], saved["top_level"]
        env.rng.manual_seed(args.seed + 1000 + begin)  # episodes restart, with new routes
        print(f"RESUME at update {begin}", flush=True)
    elif args.init:
        saved = torch.load(args.init, map_location=device, weights_only=True)
        learner.load_state_dict(saved["learner"]["model"])
        curriculum.top = min(saved["top_level"], args.max_level)
    env.map_odds = curriculum.odds()
    env.reset(env.ids)
    env.steps[:] = torch.randint(0, task.max_steps // 2, (ppo.num_envs,), device=device)
    obs = env.observe()

    def save(update: int, path: Path) -> None:
        torch.save({"update": update, "learner": learner.checkpoint(),
                    "top_level": curriculum.top}, out / "tmp.pt")
        (out / "tmp.pt").replace(path)

    ended, stats, rewards, clock = [], [], [], time.time()
    end = min(args.stop or ppo.updates, ppo.updates)
    for update in range(begin + 1, end + 1):
        rollout, obs = collect(env, learner, obs)
        stats.append(learner.update(rollout, obs))
        if not all(map(math.isfinite, stats[-1].values())):
            raise FloatingPointError(f"update {update}: {stats[-1]}")
        rewards.append(rollout["reward"].mean((0, 1)))
        if env.finished:
            ended.append(torch.cat(env.finished))
            curriculum.record(ended[-1])
            env.finished.clear()
            env.map_odds = curriculum.odds()
        if update % LOG_EVERY == 0 or update == end:
            row = {"update": update, "steps": update * ppo.num_envs * ppo.rollout_steps,
                   "top_level": curriculum.top}
            row |= summarize(torch.cat(ended), curriculum.level_of) if ended else {}
            row |= {key: sum(s[key] for s in stats) / len(stats) for key in stats[0]}
            row |= dict(zip((f"reward_{c}" for c in Config.CHANNELS),
                            torch.stack(rewards).mean(0).tolist()))
            row["s_per_update"] = (time.time() - clock) / len(stats)
            with (out / "log.jsonl").open("a") as log:
                log.write(json.dumps(row) + "\n")
            keys = ("update", "top_level", "success", "collision", "timeout", "episode_steps",
                    "kl", "lr", "std", "explained/total", "s_per_update")
            print("TRAIN", {k: round(row[k], 4) for k in keys if k in row}, flush=True)
            ended, stats, rewards = [], [], []
        if update % SAVE_EVERY == 0 or update == end:
            save(update, out / f"iter_{update:05d}.pt")
            save(update, out / "last.pt")
        if update % EVAL_EVERY == 0 or update == end:
            summary, _ = evaluator.fly(learner)
            with (out / "eval.jsonl").open("a") as log:
                log.write(json.dumps({"update": update} | summary) + "\n")
            short = {k: round(v, 3) for k, v in summary.items() if isinstance(v, float)}
            print("EVAL", update, short, summary["success_by_level"], flush=True)
        if update % LOG_EVERY == 0:
            clock = time.time()


if __name__ == "__main__":
    train(parse_args())
