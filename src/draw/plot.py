"""Plot training logs and held-out evaluations of all runs in results/ (CPU only).

For every method, one line per seed: OUT/METHOD_performance.png, METHOD_losses.png (one panel per
critic) and METHOD_heldout.png. With several methods also OUT/compare_*.png, one line per method,
averaged over its seeds and ensemble members. Faint lines are the raw log, strong lines a running
mean.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as Config  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

# The core arms keep their color in every comparison; other methods take the free ones.
CORE = ("dnav", "single", "ensemble_mean", "mc_sum", "mc_ensemble", "single_wide", "mc_wide",
        "mc_pcgrad")
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SMOOTH_UPDATES = 200
COLUMNS = 4
PERFORMANCE = {  # log key: title
    "reward_total": "Total reward per step", "reward_goal": "Goal reward per step",
    "reward_safety": "Safety reward per step", "reward_effort": "Effort reward per step",
    "episode_total": "Total reward per episode", "success": "Success rate (at goal at the end)",
    "collision": "Crash rate", "timeout": "Timeout rate",
    "episode_closest_goal_m": "Closest distance to goal (m)",
    "episode_path_m": "Distance flown (m)", "speed_mps": "Mean speed (m/s)",
    "episode_clearance_m": "Smallest obstacle distance (m)",
    "episode_top_speed_mps": "Top speed (m/s)", "episode_max_tilt_deg": "Largest tilt (deg)",
    "episode_max_spin_rps": "Fastest rotation (rad/s)"}
LOSSES = {  # log key before "/": title; keys with one entry per critic get one panel each
    "actor_loss": "Actor loss", "critic_loss": "Critic loss",
    "explained_variance": "Explained variance", "value_mae": "Value error (reward units)",
    "value": "Mean value (reward units)", "critic_grad_norm": "Critic gradient norm",
    "actor_grad_norm": "Actor gradient norm", "entropy": "Policy entropy (nats)",
    "kl": "KL per update (nats)", "clip_fraction": "Clipped share of samples"}
HELDOUT = {"success": "Success rate (goal reached)", "collision": "Crash rate",
           "timeout": "Timeout rate", "closest_goal_m": "Median closest distance to goal (m)"}
Curve = dict[float, float]  # x: y
Line = tuple[str, str, list[dict]]  # label, color, runs


# ── Loading ──────────────────────────────────────────────────────────────────
def load_runs(folder: Path, split: str) -> dict[str, dict[int, dict]]:
    """Log rows and evaluations by method and seed."""
    runs: dict[str, dict[int, dict]] = defaultdict(dict)
    for path in sorted(folder.glob("*/run.json")):
        settings, run, log = json.loads(path.read_text()), path.parent, path.parent / "log.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        if not rows:
            continue  # just started, nothing to draw yet
        by_update = {row["update"]: row for row in rows}  # a resumed run repeats some rows
        for row in by_update.values():
            add_totals(row, settings["task_config"]["dt_s"])
        evals = [json.loads(p.read_text()) for p in sorted(run.glob(f"eval/{split}/*.json"))]
        name = settings["method"]
        if settings["seed"] in runs[name]:
            raise ValueError(f"two runs of {name} seed {settings['seed']} in {folder}")
        runs[name][settings["seed"]] = {"eval": evals, "budget": settings["ppo"]["updates"],
                                        "log": [by_update[u] for u in sorted(by_update)]}
    return dict(runs)


def add_totals(row: dict, dt_s: float) -> None:
    row["reward_total"] = row["reward_goal"] + row["reward_safety"] + row["reward_effort"]
    if row["episodes"]:
        row["episode_total"] = sum(row[f"episode_{k}"] for k in ("goal", "safety", "effort"))
        row["speed_mps"] = row["episode_path_m"] / (row["episode_steps"] * dt_s)


def merge_members(run: dict) -> dict:
    """The run with "loss/goal_1", "loss/goal_2", ... averaged into "loss/goal"."""
    log = []
    for row in run["log"]:
        members = defaultdict(list)
        for key, value in row.items():
            members[re.sub(r"(/.+)_\d+$", r"\1", key)].append(value)
        log.append({k: v[0] if len(v) == 1 else sum(v) / len(v) for k, v in members.items()})
    return run | {"log": log}


def is_outcome(flight: dict, key: str) -> bool:
    return flight["outcome"].startswith("hit_" if key == "collision" else key)


def score(flights: list[dict], key: str) -> float:
    if key == "closest_goal_m":
        return float(np.median([f[key] for f in flights]))
    return sum(is_outcome(f, key) for f in flights) / len(flights)


# ── Drawing ──────────────────────────────────────────────────────────────────
def smooth(curve: Curve, span: float) -> Curve:
    """Mean over the last span on the x axis."""
    x, y = np.array(list(curve)), np.array(list(curve.values()))
    return {b: float(y[(x > b - span) & (x <= b)].mean()) for b in x.tolist()}


def draw(ax: plt.Axes, label: str, color: str, curves: list[Curve], span: float = 0,
         marker: str = "") -> None:
    """One run as raw and smoothed line, or the mean of several runs with their range."""
    curves = [c for c in curves if c]
    if not curves:
        return
    strong = [smooth(c, span) if span else c for c in curves]
    if len(curves) == 1:
        if span:
            ax.plot(*zip(*curves[0].items()), color=color, lw=0.7, alpha=0.3)
        line = strong[0]
    else:
        shared = sorted(set.intersection(*map(set, strong)))
        if not shared:
            return
        values = np.array([[c[x] for x in shared] for c in strong])
        ax.fill_between(shared, values.min(0), values.max(0), color=color, alpha=0.18, lw=0)
        line = dict(zip(shared, values.mean(0)))
    ax.plot(*zip(*line.items()), color=color, lw=2, label=label, marker=marker, ms=4)


def make_figure(title: str, panels: list[tuple[str, str]]) -> tuple[plt.Figure, list[plt.Axes]]:
    """A grid with one bordered axes per (title, x label)."""
    rows = -(-len(panels) // COLUMNS)
    fig, axes = plt.subplots(rows, COLUMNS, figsize=(5 * COLUMNS, 3.6 * rows + 1), squeeze=False)
    for ax, (name, xlabel) in zip(axes.flat, panels):
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.tick_params(labelsize=9)
        ax.grid(color="#dddddd", lw=0.8, ls="--")
        ax.set_axisbelow(True)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(title, y=1 - 0.12 / fig.get_figheight(), fontsize=16, fontweight="bold")
    return fig, list(axes.flat[:len(panels)])


def save(fig: plt.Figure, axes: list[plt.Axes], path: Path) -> None:
    entries: dict = {}
    for ax in axes:
        entries |= {label: handle for handle, label in zip(*ax.get_legend_handles_labels())}
    height = fig.get_figheight()
    fig.tight_layout(rect=(0, 0.5 / height, 1, 1 - 0.45 / height))
    if entries:
        fig.legend(entries.values(), entries, loc="lower center", ncols=len(entries), fontsize=12)
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    print(path)


def mark_densities(ax: plt.Axes, budget: int) -> None:
    """Thin lines where training moves to denser maps, up to the newest update."""
    newest = ax.dataLim.x1
    for k in range(1, len(Config.MAPS) + 1):
        update = Config.CLIMB_SHARE * budget * k / len(Config.MAPS)
        if update < newest:
            ax.axvline(update, color="#999999", lw=0.8, ls=":")


# ── Figures ──────────────────────────────────────────────────────────────────
def log_curve(run: dict, key: str) -> Curve:
    return {row["update"]: row[key] for row in run["log"] if row.get(key) is not None}


def plot_log(title: str, lines: list[Line], panels: dict[str, str], path: Path) -> None:
    fig, axes = make_figure(title, [(name, "Update") for name in panels.values()])
    budgets = {run["budget"] for _, _, runs in lines for run in runs}
    for ax, key in zip(axes, panels):
        for label, color, runs in lines:
            draw(ax, label, color, [log_curve(run, key) for run in runs], SMOOTH_UPDATES)
        if len(budgets) == 1:
            mark_densities(ax, next(iter(budgets)))
    save(fig, axes, path)


def loss_panels(lines: list[Line]) -> dict[str, str]:
    """LOSSES with one panel per critic that any run has."""
    found = dict.fromkeys(key for _, _, runs in lines for run in runs for key in
                          (run["log"][-1] if run["log"] else ()))
    panels = {}
    for prefix, title in LOSSES.items():
        parts = [key for key in found if key.startswith(f"{prefix}/")]
        if prefix in found and len(parts) != 1:  # a single part equals the total
            panels[prefix] = f"{title}, all critics" if parts and "critic" in prefix else title
        for key in parts:
            critic = key.split("/")[1].replace("_", " ")
            is_only = len(parts) == 1 and critic in ("total", "shared")
            panels[key] = title if is_only else f"{title}: {critic}"
    return panels


def plot_heldout(title: str, lines: list[Line], path: Path) -> None:
    """Top row: all densities over training. Bottom row: newest checkpoint by density."""
    panels = [(name, "Update") for name in HELDOUT.values()]
    panels += [(f"{name.split(' (')[0]}, newest checkpoint", "Obstacle density (% of the room)")
               for name in HELDOUT.values()]
    fig, axes = make_figure(title, panels)
    for label, color, runs in lines:
        shared = set.intersection(*[{e["update"] for e in run["eval"]} for run in runs])
        for ax, key in zip(axes, HELDOUT):
            draw(ax, label, color, [{e["update"]: score(e["flights"], key) for e in run["eval"]}
                                    for run in runs], marker="o")
        if not shared:
            continue
        for ax, key in zip(axes[len(HELDOUT):], HELDOUT):
            curves = []
            for run in runs:
                newest = next(e for e in run["eval"] if e["update"] == max(shared))
                groups = defaultdict(list)
                for flight in newest["flights"]:
                    groups[int(flight["map"].split("_")[1]) / 10].append(flight)
                curves.append({x: score(groups[x], key) for x in sorted(groups)})
            draw(ax, label, color, curves, marker="o")
    save(fig, axes, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--methods", nargs="+", help="default: all, up to eight")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--out", type=Path, default=ROOT / "results/plots")
    args = parser.parse_args()
    runs = load_runs(args.results, args.split)
    if args.methods:
        runs = {name: runs[name] for name in args.methods}
    if not runs:
        parser.error(f"no runs in {args.results}")
    args.out.mkdir(parents=True, exist_ok=True)

    groups = {name: [(f"seed {seed}", COLORS[seed % len(COLORS)], [run])
                     for seed, run in sorted(seeds.items())] for name, seeds in runs.items()}
    if 1 < len(runs) <= len(COLORS):
        colors = {name: color for name, color in zip(CORE, COLORS) if name in runs}
        free = [color for color in COLORS if color not in colors.values()]
        colors |= dict(zip((name for name in runs if name not in CORE), free))
        groups["compare"] = [(name, colors[name], [merge_members(run) for run in seeds.values()])
                             for name, seeds in runs.items()]
    elif len(runs) > len(COLORS):
        print(f"no comparison: {len(runs)} methods, choose up to {len(COLORS)} with --methods")
    for name, lines in groups.items():
        plot_log(f"Training performance: {name}", lines, PERFORMANCE,
                 args.out / f"{name}_performance.png")
        plot_log(f"Training losses: {name}", lines, loss_panels(lines),
                 args.out / f"{name}_losses.png")
        plot_heldout(f"Held-out maps: {name}", lines, args.out / f"{name}_heldout.png")


if __name__ == "__main__":
    main()
