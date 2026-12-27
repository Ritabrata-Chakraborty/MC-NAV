"""Train one method on the cube maps, from sparse to dense, in Isaac Sim. Run on the lab.

Writes RUN/run.json, log.jsonl, last.pt (full state; the same command resumes) and iter_N.pt
(for src/tests/evaluate.py), with RUN = results/METHOD_sSEED by default.
"""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import config as Config

ROOT = Path(__file__).resolve().parents[2]

LOG_EVERY, SAVE_EVERY, KEEP_EVERY = 10, 250, 250  # updates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=Config.AGILE_METHODS, default="mc_sum")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=Config.PPOConfig.updates,
                        help="the curriculum stretches to fit")
    parser.add_argument("--stop", type=int, help="end after this update without shortening the "
                        "curriculum; the same command without it continues")
    parser.add_argument("--lr", type=float, default=Config.PPOConfig.learning_rate)
    parser.add_argument("--reward-preset", choices=("agile",), default="agile")
    parser.add_argument("--short-route-share", type=float, default=0,
                        help="fraction of training resets offered a clear short route")
    parser.add_argument("--hindsight", action="store_true", help="auxiliary achieved-goal replay")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not 0 <= args.short_route_share <= 1:
        parser.error("--short-route-share must be between 0 and 1")
    return args


def train(args: argparse.Namespace) -> None:
    import torch

    from src.dnav.dnav_paper import Encoder
    from src.env.acro import ACT_DIM
    from src.env.cube_world import CubeWorld, load_maps
    from src.env.isaac_drones import IsaacDrones
    from src.env.nav_env import EPISODE_KEYS, HIT, NavEnv
    from src.learn.ppo import PPO, collect
    from src.learn.hindsight import replay

    results = ROOT / "results"
    if args.reward_preset != "legacy":
        results /= args.reward_preset
    if args.short_route_share:
        results /= "short_routes"
    if args.hindsight:
        results /= "hindsight"
    out = args.out or results / f"{args.method}_s{args.seed}"
    task, method = Config.TASK_PRESETS[args.reward_preset], Config.METHODS[args.method]
    ppo = replace(Config.PPOConfig(), updates=args.updates, learning_rate=args.lr)
    settings = {"method": args.method, "seed": args.seed, "task_config": asdict(task),
                "method_config": asdict(method), "ppo": asdict(ppo),
                "maps": [name for _, name in Config.map_names("train")]}
    if args.short_route_share:
        settings["short_route_share"] = args.short_route_share
    if args.hindsight:
        settings["hindsight"] = True
    # Through JSON, so tuples compare equal to the lists read back from an older run.
    settings = json.loads(json.dumps(settings))
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists():
        old = json.loads((out / "run.json").read_text())
        old["task_config"] = asdict(Config.TaskConfig(**old["task_config"]))
        if any(old.get(key) != value for key, value in settings.items()) or (
                old.get("short_route_share", 0) != args.short_route_share
                or old.get("hindsight", False) != args.hindsight):
            raise ValueError(f"{out} holds a run with other settings; choose another --out")
    versions = {"torch": torch.__version__, "python": sys.version.split()[0]}
    (out / "run.json").write_text(json.dumps(settings | {"versions": versions}, indent=2))

    drones = IsaacDrones(ppo.num_envs, args.device)
    torch.manual_seed(args.seed)
    levels, maps = load_maps("train")
    level_of = torch.tensor(levels, device=args.device)
    env = NavEnv(CubeWorld(maps, ppo.num_envs, args.device), drones, task, args.seed,
                 args.short_route_share)
    learner = PPO(lambda width: Encoder(task, width), ACT_DIM, method, ppo, args.device)

    def set_level_odds(update: int) -> None:
        odds = torch.tensor(Config.level_odds(update, ppo.updates), device=args.device)
        env.map_odds = odds[level_of] / torch.bincount(level_of)[level_of]

    def save(update: int, path: Path) -> None:
        """Replace path in one step, so a crash never leaves a broken checkpoint."""
        saved = {"update": update, "learner": learner.checkpoint()}
        if path.name == "last.pt":
            saved |= {"env": env.state_dict(), "obs": obs, "rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state(args.device)}
        torch.save(saved, out / "tmp.pt")
        (out / "tmp.pt").replace(path)

    begin = 0
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location=args.device, weights_only=True)
        begin = saved["update"]
        learner.restore(saved["learner"])
        env.load_state_dict(saved["env"])
        torch.set_rng_state(saved["rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), args.device)
        print(f"RESUME at update {begin}", flush=True)
        obs = saved["obs"]
    else:
        set_level_odds(0)
        env.reset(env.ids)
        # Spread episode ages so time limits do not all fall in the same rollout.
        if not task.deadline_terminal:
            env.steps[:] = torch.randint(0, task.max_steps, (ppo.num_envs,), device=args.device)
        obs = env.observe(env.ids)
        save(0, out / f"iter_{0:05d}.pt")

    log = (out / "log.jsonl").open("a")
    rewards, stats, clock, fly_s = [], [], time.time(), 0.0
    end = min(args.stop or ppo.updates, ppo.updates)
    for update in range(begin + 1, end + 1):
        set_level_odds(update - 1)
        started, num_before = time.time(), len(env.episodes)
        rollout, obs = collect(env, learner, obs, hindsight=args.hindsight)
        fly_s += time.time() - started
        recent = env.episodes[num_before:]
        collision_rate = (torch.cat(recent)[:, 0] >= HIT).float().mean().item() if recent else None
        stats.append(learner.update(rollout, collision_rate))
        if args.hindsight:
            stats[-1].update(replay(learner, rollout, task.goal_radius_m))
        if not all(map(math.isfinite, stats[-1].values())):
            raise FloatingPointError(f"update {update}: {stats[-1]}")
        rewards.append(rollout["reward"].mean((0, 1)))
        if update % LOG_EVERY == 0 or update == end:
            ended = torch.cat(env.episodes).tolist() if env.episodes else []
            row = summarize(ended, EPISODE_KEYS, levels)
            row |= {key: sum(s[key] for s in stats) / len(stats) for key in stats[0]}
            row |= {f"reward_{name}": value for name, value in
                    zip(Config.CHANNELS, torch.stack(rewards).mean(0).tolist())}
            # Resets follow the curriculum, but long flights add more data than short ones.
            flown = torch.zeros(len(Config.MAPS), device=args.device)
            row["steps_by_level"] = flown.index_add_(0, level_of, env.map_steps).tolist()
            env.map_steps.zero_()
            if args.short_route_share:
                row["short_route_steps"] = env.short_route_steps.item()
                row["full_route_steps"] = int(sum(row["steps_by_level"])) - row["short_route_steps"]
                env.short_route_steps.zero_()
            seconds = time.time() - clock
            row |= {"update": update, "steps": update * ppo.rollout_steps * ppo.num_envs,
                    "s_per_update": seconds / len(stats), "fly_share": fly_s / seconds,
                    "gpu_gb": torch.cuda.max_memory_allocated(args.device) / 1e9}
            log.write(json.dumps(row) + "\n")
            log.flush()
            if update % SAVE_EVERY == 0 or update <= begin + 2 * LOG_EVERY:
                shown = ("update", "episodes", "success", "collision", "timeout", "kl",
                         "s_per_update")
                print("TRAIN", {k: round(row[k], 3) for k in shown if row[k] is not None},
                      flush=True)
            env.episodes, rewards, stats, clock, fly_s = [], [], [], time.time(), 0.0
        # last.pt comes second, so a run stopped in between only redoes updates. A kept file stays,
        # since it may have been evaluated already.
        kept = out / f"iter_{update:05d}.pt"
        if (update % KEEP_EVERY == 0 or update == end) and not kept.exists():
            save(update, kept)
        if update % SAVE_EVERY == 0 or update == end:
            save(update, out / "last.pt")


def summarize(rows: list[list[float]], keys: tuple[str, ...], levels: list[int]) -> dict:
    """Episode counts, outcome rates and means, overall and per density level."""
    from src.env.nav_env import GOAL, HIT, OUTCOMES
    outcome = [int(row[0]) for row in rows]
    level = [levels[int(row[1])] for row in rows]
    out = {"episodes": len(rows)}
    for code, name in enumerate(OUTCOMES):
        out[name] = outcome.count(code) / len(rows) if rows else None
        out[f"{name}_by_level"] = [sum(o == code and v == k for o, v in zip(outcome, level))
                                   for k in range(len(Config.MAPS))]
    out["collision"] = (sum(o >= HIT for o in outcome) / len(rows)) if rows else None
    short_index = keys.index("short_route")
    short_outcomes = [o for row, o in zip(rows, outcome) if row[short_index]]
    out["short_route_episodes"] = len(short_outcomes)
    out["short_route_arrivals"] = short_outcomes.count(GOAL)
    out["full_route_episodes"] = len(rows) - len(short_outcomes)
    out["full_route_arrivals"] = outcome.count(GOAL) - out["short_route_arrivals"]
    for i, key in enumerate(keys[2:], 2):
        values = [row[i] for row in rows if math.isfinite(row[i])]
        out[f"episode_{key}"] = sum(values) / len(values) if values else None
    return out


if __name__ == "__main__":
    from src.env.isaac_drones import run_and_exit
    run_and_exit(lambda: train(parse_args()))
