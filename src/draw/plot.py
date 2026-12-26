"""Plot training logs and held-out evaluations of all runs in results/ (CPU only).

For every method, one line per seed in the performance, loss and flight plots. Comparison
plots aggregate seeds and ensemble members, with dashed lines past the first eight colors.
Faint lines show the raw log and strong lines show a running mean.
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
# Past the first eight methods: further colors, drawn dashed.
EXTRA_COLORS = ("#8c564b", "#17becf", "#9a9a00", "#000000", "#b0179b", "#003f7f", "#ff9e8a",
                "#7f7f7f", "#7ab800", "#b39ddb")
SMOOTH_UPDATES = 200
COLUMNS = 4
PERFORMANCE = {  # log key: title
    "reward_total": "Total Reward per Step", "reward_goal": "Goal Reward per Step",
    "reward_safety": "Safety Reward per Step", "reward_effort": "Effort Reward per Step",
    "episode_total": "Total Reward per Episode", "success": "Success Rate",
    "collision": "Collision Rate", "timeout": "Timeout Rate",
    "episode_closest_goal_m": "Closest Distance to Goal (m)",
    "episode_path_m": "Distance Flown (m)", "speed_mps": "Mean Speed (m/s)",
    "episode_clearance_m": "Minimum Surface Clearance (m)",
    "episode_top_speed_mps": "Top Speed (m/s)", "episode_max_tilt_deg": "Maximum Tilt (deg)",
    "episode_max_spin_rps": "Maximum Rotation Rate (rad/s)"}
LOSSES = {  # log key before "/": title; keys with one entry per critic get one panel each
    "actor_loss": "Actor Loss", "critic_loss": "Critic Loss",
    "explained_variance": "Explained Variance", "value_mae": "Value Error (Reward Units)",
    "value": "Mean Value (Reward Units)", "critic_grad_norm": "Critic Gradient Norm",
    "actor_grad_norm": "Actor Gradient Norm", "entropy": "Policy Entropy (nats)",
    "kl": "KL per Update (nats)", "clip_fraction": "Clipped Sample Share"}
HELDOUT = {"success": "Success Rate", "collision": "Collision Rate",
           "timeout": "Timeout Rate", "closest_goal_m": "Median Closest Distance to Goal (m)"}
TRAIN_MOTION = {
    "episode_jerk_rms_mps3": "Mean Flight RMS Jerk (m/s³)",
    "episode_jerk_peak_mps3": "Mean Flight Peak Jerk (m/s³)",
    "episode_near_surface_s": "Near-Surface Time (s)",
    "episode_open_low_speed_s": "Low-Speed Time in Open Space (s)",
    "episode_inverted_s": "Near-180° Inversion Time (s)",
    "episode_powered_dive_s": "Powered Inverted Descent Time (s)",
    "episode_peak_descent_mps": "Peak Descent Speed (m/s)",
    "hit_static": "Static Obstacle Collision Rate", "hit_moving": "Moving Obstacle Collision Rate",
    "hit_room": "Room Boundary Collision Rate"}
HELDOUT_MOTION = {
    "arrival_jerk_rms_mps3": "Median RMS Jerk on Arrivals (m/s³)",
    "arrival_jerk_peak_mps3": "Median Peak Jerk on Arrivals (m/s³)",
    "arrival_time_s": "Median Arrival Time (s)", "early_collision": "Early Collision Rate (≤ 2 s)",
    "quick_arrival": "Arrival Rate Within 10 s",
    "timeout_progress_m": "Median Progress on Timeouts (m)",
    "open_low_speed_s": "Median Low-Speed Time in Open Space (s)",
    "arrival_clearance_m": "Median Minimum Clearance on Arrivals (m)",
    "arrival_near_surface_s": "Median Near-Surface Time on Arrivals (s)",
    "descent_inverted_s": "Median Inversion Time on Descending Arrivals (s)",
    "descent_powered_dive_s": "Median Powered Dive Time on Descending Arrivals (s)",
    "descent_powered_dive_share": "Powered Dive Share of Descending Arrivals",
    "descent_peak_descent_mps": "Median Peak Speed on Descending Arrivals (m/s)"}
TITLE_WORDS = {"dnav": "D-NAV", "mc": "MC", "pcgrad": "PCGrad", "cagrad": "CAGrad",
               "mgda": "MGDA", "upgrad": "UPGrad", "config": "ConFIG"}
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


def score(flights: list[dict], key: str) -> float | None:
    if key in ("success", "collision", "timeout"):
        return sum(is_outcome(f, key) for f in flights) / len(flights)
    if key == "early_collision":
        return sum(is_outcome(f, "collision") and f["time_s"] <= 2 for f in flights) / len(flights)
    if key == "quick_arrival":
        return sum(is_outcome(f, "success") and f["time_s"] <= 10 for f in flights) / len(flights)
    if key == "timeout_progress_m":
        values = [max(0, f["straight_m"] - f["closest_goal_m"])
                  for f in flights if is_outcome(f, "timeout")]
    else:
        if key.startswith("arrival_"):
            key = key.removeprefix("arrival_")
            flights = [f for f in flights if is_outcome(f, "success")]
        elif key.startswith("descent_"):
            key = key.removeprefix("descent_")
            flights = [f for f in flights if is_outcome(f, "success") and f["climb_m"] <= -5]
        if key == "powered_dive_share":
            measured = [f["powered_dive_s"] for f in flights if f.get("powered_dive_s") is not None]
            return sum(seconds >= 0.1 for seconds in measured) / len(measured) if measured else None
        values = [f[key] for f in flights if f.get(key) is not None]
    return float(np.median(values)) if values else None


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
    marker = marker or ("o" if len(line) == 1 else "")
    ax.plot(*zip(*line.items()), color=color, lw=2, label=label, marker=marker, ms=4,
            ls="--" if color in EXTRA_COLORS else "-")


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
    columns = min(len(entries), 9) or 1
    legend_in = 0.3 + 0.25 * -(-len(entries) // columns)
    fig.tight_layout(rect=(0, legend_in / height, 1, 1 - 0.45 / height))
    if entries:
        fig.legend(entries.values(), entries, loc="lower center", ncols=columns, fontsize=12,
                   handlelength=3)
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
            panels[prefix] = f"{title}, All Critics" if parts and "critic" in prefix else title
        for key in parts:
            critic = key.split("/")[1].replace("_", " ")
            is_only = len(parts) == 1 and critic in ("total", "shared")
            panels[key] = title if is_only else f"{title} — {critic.title()}"
    return panels


def plot_heldout(title: str, lines: list[Line], path: Path,
                 metrics: dict[str, str] = HELDOUT, *, by_density: bool = True) -> None:
    """Development metrics over time and optionally the newest checkpoint by density."""
    available = {key: name for key, name in metrics.items() if by_density or
                 any(score(e["flights"], key) is not None for _, _, runs in lines for run in runs
                     for e in run["eval"])}
    if not available:
        return
    panels = [(name, "Update") for name in available.values()]
    if by_density:
        panels += [(f"{name.split(' (')[0]}, Newest Checkpoint", "Obstacle Density (% of Room)")
                   for name in available.values()]
    fig, axes = make_figure(title, panels)
    for label, color, runs in lines:
        shared = set.intersection(*[{e["update"] for e in run["eval"]} for run in runs])
        for ax, key in zip(axes, available):
            curves = [{e["update"]: value for e in run["eval"]
                       if (value := score(e["flights"], key)) is not None} for run in runs]
            draw(ax, label, color, curves, marker="o")
        if not by_density or not shared:
            continue
        for ax, key in zip(axes[len(available):], available):
            curves = []
            for run in runs:
                newest = next(e for e in run["eval"] if e["update"] == max(shared))
                groups = defaultdict(list)
                for flight in newest["flights"]:
                    groups[int(flight["map"].split("_")[1]) / 10].append(flight)
                curves.append({x: value for x in sorted(groups)
                               if (value := score(groups[x], key)) is not None})
            draw(ax, label, color, curves, marker="o")
    save(fig, axes, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--methods", nargs="+", help="default: all")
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
    palette = COLORS + EXTRA_COLORS
    if 1 < len(runs) <= len(palette):
        colors = {name: color for name, color in zip(CORE, COLORS) if name in runs}
        free = [color for color in palette if color not in colors.values()]
        colors |= dict(zip((name for name in runs if name not in CORE), free))
        groups["compare"] = [(name, colors[name], [merge_members(run) for run in seeds.values()])
                             for name, seeds in runs.items()]
    elif len(runs) > len(palette):
        print(f"no comparison: {len(runs)} methods, choose up to {len(palette)} with --methods")
    for name, lines in groups.items():
        label = " ".join(TITLE_WORDS.get(part, part.title()) for part in name.split("_"))
        plot_log(f"Training Performance — {label}", lines, PERFORMANCE,
                 args.out / f"{name}_performance.png")
        plot_log(f"Training Losses — {label}", lines, loss_panels(lines),
                 args.out / f"{name}_losses.png")
        plot_heldout(f"Held-Out Maps — {label}", lines, args.out / f"{name}_heldout.png")
        plot_heldout(f"Held-Out Flight Motion — {label}", lines,
                     args.out / f"{name}_heldout_motion.png", HELDOUT_MOTION, by_density=False)
        motion = {key: title for key, title in TRAIN_MOTION.items()
                  if any(log_curve(run, key) for _, _, runs in lines for run in runs)}
        if motion:
            plot_log(f"Training Flight Motion — {label}", lines, motion,
                     args.out / f"{name}_motion.png")


if __name__ == "__main__":
    main()
