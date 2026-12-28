"""Comparison plots of iteration 3 (CPU only). Writes results/iter-3/plots/.

learning.png  success, speed and jerk of the running arms over training
density.png   success by density for the three speed rewards at the same update
arms.png      every arm at the first evaluation
old_new.png   best checkpoints of iteration 2 against iteration 3, in Isaac on the same 160 routes
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as Config  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ARMS = {  # folder: label, color, line style; the second seed shares its arm's color
    "cap6": ("No extra pay above 6 m/s", BLUE, "-"),
    "cap6_s1": ("Same, seed 1", BLUE, "--"),
    "cap6_smooth": ("Same, stronger smoothness cost", YELLOW, "-"),
    "brake": ("Late-braking penalty", AQUA, "-"),
    "g995": ("No speed limit", ORANGE, "-")}
FIRST_EVAL = {**{name: label for name, (label, _, _) in ARMS.items()},
              "g99": "No speed limit, discount 0.99", "g998": "No speed limit, discount 0.998"}
OLD = {"Old single (peak)": "warm_start/single_warm_her/single_s0/eval/dev/iter_00000.json",
       "Old mc_sum (peak)": "warm_start/mc_sum_warm_her/mc_sum_s0/eval/dev/iter_00000.json"}
FIRST_ROUTES = 8
DENSITY = [config.density * 100 for config in Config.MAPS.values()]

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False, "savefig.dpi": 150})


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def steps_m(run: Path, update: int) -> float:
    ppo = json.loads((run / "run.json").read_text())["ppo"]
    return update * ppo["num_envs"] * ppo["rollout_steps"] / 1e6


def save(figure: plt.Figure, title: str, note: str, path: Path) -> None:
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    figure.supxlabel(note, x=0.01, ha="left", fontsize=8.5, color=MUTED)
    figure.savefig(path)
    plt.close(figure)
    print("PLOT", path)


def mark_target(axis: plt.Axes) -> None:
    axis.axhline(80, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=1)
    axis.annotate("Target 80%", (1, 80), xycoords=("axes fraction", "data"), xytext=(0, 3),
                  textcoords="offset points", ha="right", color=MUTED, fontsize=8.5)


# ── Figures ──────────────────────────────────────────────────────────────────
def plot_learning(root: Path, out: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained")
    panels = [("success", 100, "Development Success (%)"), ("train", 100, "Training Success (%)"),
              ("speed_mps", 1, "Mean Speed on Arrivals (m/s)"),
              ("jerk_rms_mps3", 1, "RMS Jerk on Arrivals (m/s³)")]
    for axis, (key, scale, title) in zip(axes.flat, panels):
        for name, (label, color, style) in ARMS.items():
            run = root / name
            rows = read_lines(run / ("log.jsonl" if key == "train" else "eval.jsonl"))
            field, marker = ("success", None) if key == "train" else (key, "o")
            axis.plot([steps_m(run, r["update"]) for r in rows], [scale * r[field] for r in rows],
                      style, color=color, marker=marker, label=label, markeredgecolor="white")
        axis.set(title=title, xlabel="Environment Steps (Millions)", xlim=(0, None))
        axis.set_ylim((0, 100) if scale == 100 else (0, None))
    mark_target(axes[0, 0])
    axes[1, 0].legend(loc="lower right", fontsize=9)
    save(figure, "Limiting Paid Speed Raises Success",
         "single, all ten densities, 640 development flights per point, fast simulator. Training "
         "success is on the densities open so far.", out / "learning.png")


def plot_density(root: Path, out: Path, update: int = 200) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for name in ("cap6", "brake", "g995"):
        label, color, _ = ARMS[name]
        row = next(r for r in read_lines(root / name / "eval.jsonl") if r["update"] == update)
        axis.plot(DENSITY, [100 * s for s in row["success_by_level"]], "-o", color=color,
                  label=f"{label} ({row['success']:.0%} overall)", markeredgecolor="white")
    mark_target(axis)
    axis.set(xlabel="Obstacle Density (% of Room Volume)", ylabel="Development Success (%)",
             ylim=(0, 100), xticks=DENSITY, xlim=(0.8, 4.0))
    axis.legend(loc="lower left")
    save(figure, "Success by Density for the Three Speed Rewards",
         f"single, seed 0, update {update}, 64 flights per point, fast simulator.",
         out / "density.png")


def plot_arms(root: Path, out: Path) -> None:
    rows = {label: read_lines(root / name / "eval.jsonl")[0] for name, label in FIRST_EVAL.items()}
    assert {row["update"] for row in rows.values()} == {100}
    order = sorted(rows, key=lambda label: rows[label]["success"])
    figure, axis = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    values = [100 * rows[label]["success"] for label in order]
    bars = axis.barh(order, values, height=0.55, color=BLUE)
    axis.bar_label(bars, fmt="%.0f%%", padding=4, color=INK)
    axis.set(xlabel="Development Success (%)", xlim=(0, 100))
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    save(figure, "Every Arm at Update 100 (9.8 Million Steps)",
         "single, all ten densities, 640 development flights per bar, fast simulator.",
         out / "arms.png")


def flight_groups(root: Path, checkpoint: str) -> dict[str, list[dict]]:
    """The same 160 Isaac routes for the old checkpoints and the new one."""
    groups = {label: json.loads((root.parent / "agile" / path).read_text())["flights"]
              for label, path in OLD.items()}
    new = json.loads((root / "cap6" / "eval" / f"{checkpoint}.json").read_text())["flights"]
    new = [f for i, f in enumerate(new) if i % Config.ROUTES_PER_MAP < FIRST_ROUTES]
    for flights in groups.values():
        for a, b in zip(flights, new, strict=True):
            if a["map"] != b["map"] or abs(a["straight_m"] - b["straight_m"]) > 1e-3:
                raise ValueError("the routes differ")
    return groups | {"New single (update 300)": new}


def motion(flights: list[dict]) -> tuple[float, float]:
    """Mean speed and RMS jerk over the flying time of all arrivals."""
    won = [f for f in flights if f["outcome"] == "success"]
    dt_s = Config.TaskConfig.dt_s
    time_s = [f["time_s"] if "time_s" in f else f["steps"] * dt_s for f in won]
    jerk_sq = [f["jerk_rms_mps3"]**2 * t if "time_s" in f else f["jerk_sq"] * dt_s
               for f, t in zip(won, time_s)]
    return sum(f["path_m"] for f in won) / sum(time_s), (sum(jerk_sq) / sum(time_s)) ** 0.5


def plot_old_new(root: Path, out: Path) -> None:
    groups = flight_groups(root, "isaac_dev_00300")
    colors = dict(zip(groups, (ORANGE, AQUA, BLUE)))
    figure = plt.figure(figsize=(11, 7.6), layout="constrained")
    grid = figure.add_gridspec(2, 3, height_ratios=(1.35, 1))
    axis = figure.add_subplot(grid[0, :])
    for label, flights in groups.items():
        won = np.array([f["outcome"] == "success" for f in flights])
        level = np.array([f["level"] for f in flights])
        axis.plot(DENSITY, [100 * won[level == k].mean() for k in range(len(DENSITY))], "-o",
                  color=colors[label], label=label, markeredgecolor="white")
    mark_target(axis)
    axis.set(title="Success by Density (%)", xlabel="Obstacle Density (% of Room Volume)",
             ylim=(0, 104), xticks=DENSITY, xlim=(0.8, 4.0))
    axis.legend(loc="lower left")
    success = [100 * np.mean([f["outcome"] == "success" for f in g]) for g in groups.values()]
    speed, jerk = zip(*(motion(g) for g in groups.values()))
    panels = [("Success on All 160 Routes (%)", success, "%.0f%%"),
              ("Mean Speed on Arrivals (m/s)", speed, "%.1f"),
              ("RMS Jerk on Arrivals (m/s³)", jerk, "%.0f")]
    for k, (title, values, form) in enumerate(panels):
        axis = figure.add_subplot(grid[1, k])
        names = [label.replace(" (", "\n(") for label in groups]
        bars = axis.bar(names, values, width=0.45, color=list(colors.values()))
        axis.bar_label(bars, fmt=form, padding=3, color=INK)
        axis.set(title=title, ylim=(0, 100 if k == 0 else 1.2 * max(values)))
        axis.grid(axis="x", visible=False)
        axis.tick_params(axis="x", length=0, labelsize=8.5)
    save(figure, "New single Against the Best Old Checkpoints",
         "Isaac PhysX, the same 160 development routes, seed 0, 16 flights per density point. Old "
         "checkpoints are hand-picked peaks.", out / "old_new.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Config.RESULTS_DIR)
    root = parser.parse_args().results
    (root / "plots").mkdir(exist_ok=True)
    for draw in (plot_learning, plot_density, plot_arms, plot_old_new):
        draw(root, root / "plots")
