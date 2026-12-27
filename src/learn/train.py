"""Train one method on the cube maps in Isaac Sim. Run on the lab.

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
    parser.add_argument("--episodes", type=int, help="stop at the first complete PPO rollout "
                        "that reaches this many finished training episodes")
    density = parser.add_mutually_exclusive_group()
    density.add_argument("--mixed-densities", action="store_true",
                         help="sample all training densities equally from the first reset")
    density.add_argument("--density-ramp-episodes", type=int,
                         help="climb from sparse to dense for this many completed episodes, "
                              "then sample all densities equally")
    parser.add_argument("--lr", type=float, default=Config.PPOConfig.learning_rate)
    parser.add_argument("--reward-preset", choices=("agile",), default="agile")
    parser.add_argument("--short-route-share", type=float, default=0,
                        help="fraction of training resets offered a clear short route")
    parser.add_argument("--hindsight", action="store_true", help="auxiliary achieved-goal replay")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="initialize a new run from a compatible training checkpoint")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not 0 <= args.short_route_share <= 1:
        parser.error("--short-route-share must be between 0 and 1")
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.density_ramp_episodes is not None and (
            args.episodes is None or not 0 < args.density_ramp_episodes < args.episodes):
        parser.error("--density-ramp-episodes requires a larger --episodes budget")
    if args.init_checkpoint is not None and args.out is None:
        parser.error("--init-checkpoint needs a separate --out directory")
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
    if args.density_ramp_episodes is not None:
        results /= f"ramp_{args.density_ramp_episodes}_of_{args.episodes}"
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
    if args.episodes is not None:
        settings["episode_budget"] = args.episodes
    if args.mixed_densities:
        settings["mixed_densities"] = True
    ramp_episodes = args.density_ramp_episodes
    if ramp_episodes is not None:
        settings["density_ramp_episodes"] = ramp_episodes
    init_checkpoint = str(args.init_checkpoint) if args.init_checkpoint is not None else None
    if init_checkpoint is not None:
        settings["init_checkpoint"] = init_checkpoint
    # Through JSON, so tuples compare equal to the lists read back from an older run.
    settings = json.loads(json.dumps(settings))
    out.mkdir(parents=True, exist_ok=True)
    if (out / "run.json").exists():
        old = json.loads((out / "run.json").read_text())
        old["task_config"] = asdict(Config.TaskConfig(**old["task_config"]))
        if any(old.get(key) != value for key, value in settings.items()) or (
                old.get("short_route_share", 0) != args.short_route_share
                or old.get("hindsight", False) != args.hindsight
                or old.get("episode_budget") != args.episodes
                or old.get("density_ramp_episodes") != ramp_episodes
                or old.get("init_checkpoint") != init_checkpoint
                or old.get("mixed_densities", False) != args.mixed_densities):
            raise ValueError(f"{out} holds a run with other settings; choose another --out")
    if args.init_checkpoint is not None and not (out / "last.pt").exists():
        source = json.loads(args.init_checkpoint.with_name("run.json").read_text())
        if any(source[key] != settings[key] for key in ("method", "method_config", "task_config")):
            raise ValueError(f"{args.init_checkpoint} uses a different method or task config")
    versions = {"torch": torch.__version__, "python": sys.version.split()[0]}
    (out / "run.json").write_text(json.dumps(settings | {"versions": versions}, indent=2))

    drones = IsaacDrones(ppo.num_envs, args.device)
    torch.manual_seed(args.seed)
    levels, maps = load_maps("train")
    level_of = torch.tensor(levels, device=args.device)
    env = NavEnv(CubeWorld(maps, ppo.num_envs, args.device), drones, task, args.seed,
                 args.short_route_share)
    learner = PPO(lambda width: Encoder(task, width), ACT_DIM, method, ppo, args.device)

    maps_per_level = torch.bincount(level_of)[level_of]

    def set_level_odds(update: int) -> list[float]:
        if args.mixed_densities:
            odds = [1.0] * len(Config.MAPS)
        elif ramp_episodes is not None:
            odds = Config.level_odds(completed_episodes, ramp_episodes, climb_share=1.0)
        else:
            odds = Config.level_odds(update, ppo.updates)
        env.map_odds = torch.tensor(odds, device=args.device)[level_of] / maps_per_level
        return odds

    def save(update: int, path: Path) -> None:
        """Replace path in one step, so a crash never leaves a broken checkpoint."""
        saved = {"update": update, "learner": learner.checkpoint()}
        if path.name == "last.pt":
            saved |= {"env": env.state_dict(), "obs": obs, "rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state(args.device)}
            if args.episodes is not None:
                saved["completed_episodes"] = completed_episodes
        torch.save(saved, out / "tmp.pt")
        (out / "tmp.pt").replace(path)

    begin, completed_episodes = 0, 0
    if (out / "last.pt").exists():
        saved = torch.load(out / "last.pt", map_location=args.device, weights_only=True)
        begin = saved["update"]
        if args.episodes is not None:
            completed_episodes = saved["completed_episodes"]
        learner.restore(saved["learner"])
        env.load_state_dict(saved["env"])
        torch.set_rng_state(saved["rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), args.device)
        print(f"RESUME at update {begin}", flush=True)
        obs = saved["obs"]
    else:
        if args.init_checkpoint is not None:
            initial = torch.load(args.init_checkpoint, map_location=args.device, weights_only=True)
            learner.load_state_dict(initial["learner"]["model"])
            print(f"INITIALIZED from {args.init_checkpoint} at update {initial['update']}", flush=True)
        set_level_odds(0)
        env.reset(env.ids)
        # Spread episode ages so time limits do not all fall in the same rollout.
        if not task.deadline_terminal:
            env.steps[:] = torch.randint(0, task.max_steps, (ppo.num_envs,), device=args.device)
        obs = env.observe(env.ids)
        save(0, out / f"iter_{0:05d}.pt")

    def publish_completion(update: int) -> None:
        pending = out / "completion.tmp"
        pending.write_text(json.dumps({"update": update, "completed_episodes": completed_episodes}))
        pending.replace(out / "completion.json")

    if args.episodes is not None and completed_episodes >= args.episodes:
        publish_completion(begin)
        return

    log = (out / "log.jsonl").open("a")
    rewards, stats, clock, fly_s = [], [], time.time(), 0.0
    end = min(args.stop or ppo.updates, ppo.updates)
    for update in range(begin + 1, end + 1):
        reset_level_odds = set_level_odds(update - 1)
        started, num_before = time.time(), len(env.episodes)
        rollout, obs = collect(env, learner, obs, hindsight=args.hindsight)
        fly_s += time.time() - started
        recent = env.episodes[num_before:]
        previous_episodes = completed_episodes
        completed_episodes += sum(batch.shape[0] for batch in recent)
        reached_mix = (ramp_episodes is not None
                       and previous_episodes < ramp_episodes <= completed_episodes)
        reached_budget = args.episodes is not None and completed_episodes >= args.episodes
        final = update == end or reached_budget
        collision_rate = (torch.cat(recent)[:, 0] >= HIT).float().mean().item() if recent else None
        stats.append(learner.update(rollout, collision_rate))
        if args.hindsight:
            stats[-1].update(replay(learner, rollout, task.goal_radius_m))
        if not all(map(math.isfinite, stats[-1].values())):
            raise FloatingPointError(f"update {update}: {stats[-1]}")
        rewards.append(rollout["reward"].mean((0, 1)))
        if update % LOG_EVERY == 0 or final or reached_mix:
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
            if args.episodes is not None:
                row["completed_episodes"] = completed_episodes
            if ramp_episodes is not None:
                row["reset_level_odds"] = reset_level_odds
                row["reached_mixed_phase"] = reached_mix
            log.write(json.dumps(row) + "\n")
            log.flush()
            if update % SAVE_EVERY == 0 or update <= begin + 2 * LOG_EVERY or final or reached_mix:
                shown = ("update", "episodes", "success", "collision", "timeout", "kl",
                         "s_per_update")
                print("TRAIN", {k: round(row[k], 3) for k in shown if row[k] is not None},
                      flush=True)
            if reached_mix:
                print(f"MIXED DENSITIES after {completed_episodes} episodes", flush=True)
            env.episodes, rewards, stats, clock, fly_s = [], [], [], time.time(), 0.0
        # last.pt comes second, so a run stopped in between only redoes updates. A kept file stays,
        # since it may have been evaluated already.
        kept = out / f"iter_{update:05d}.pt"
        if (update % KEEP_EVERY == 0 or final or reached_mix) and not kept.exists():
            save(update, kept)
        if update % SAVE_EVERY == 0 or final or reached_mix:
            save(update, out / "last.pt")
        if reached_budget:
            publish_completion(update)
            break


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
