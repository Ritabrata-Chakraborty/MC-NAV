"""Train every method briefly on the toy 2-D world: a code check, not a result."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

import config as Config
from src.learn.ppo import PPO, collect
from src.tests.toy_nav import FlatEncoder, ToyNav


def evaluate(learner: PPO, seed: int, num_envs: int = 256) -> dict[str, float]:
    """First-episode outcomes of the greedy policy on a fixed set of worlds."""
    env = ToyNav(num_envs, seed=seed)
    success, collision = torch.zeros(num_envs), torch.zeros(num_envs)
    active = torch.ones(num_envs, dtype=torch.bool)
    obs = env.observe()
    for _ in range(env.max_steps):
        step = env.step(learner.act(obs, is_greedy=True)[0])
        success += active & env.success
        collision += active & env.collision
        active[step.done_ids] = False
        obs = step.obs
    return {"success": success.mean().item(), "collision": collision.mean().item()}


def train(name: str, seed: int, updates: int) -> dict:
    """Train one method and return outcomes before and after."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    start = time.time()
    env = ToyNav(256, seed=seed)
    learner = PPO(lambda width: FlatEncoder(env.obs_dim, width), env.act_dim, Config.METHODS[name])
    result = {"method": name, "before": evaluate(learner, seed=10_000)}
    obs = env.observe()
    for _ in range(updates):
        rollout, obs = collect(env, learner, obs)
        ended = int(rollout["done"].sum())
        # Only collisions cost 5 in the toy world.
        crashed = int((rollout["reward"][..., Config.SAFETY_INDEX] <= -5).sum())
        stats = learner.update(rollout, crashed / ended if ended else None)
    result |= {"after": evaluate(learner, seed=10_000), "seconds": round(time.time() - start, 1),
               "cos": {k: round(v, 3) for k, v in stats.items() if k.startswith("cos")}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=list(Config.METHODS))
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=7)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = [pool.submit(train, m, args.seed, args.updates) for m in args.methods]
        results = [run.result() for run in runs]
    for r in results:
        before, after = r["before"]["success"], r["after"]["success"]
        print(f"{r['method']:14s} success {before:.2f} -> {after:.2f}  collision "
              f"{r['after']['collision']:.2f}  {r['seconds']:5.1f}s  {r['cos'] or ''}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(vars(args) | {"results": results}, indent=2, default=str))
