"""Draw the study so far (CPU only): python -m src.draw.plot

Writes results/PHASE/plots/all_seeds/ and one folder per seed (seed_0/, ...), for the screen and the
confirmation, one file per setting:
STAGE_SETTING_{outcome,motion,critics,training}.png  lines over training, mean and range of seeds
STAGE_SETTING_final.png     difference from single for each seed at the last update
STAGE_SETTING_tradeoff.png  success against jerk and speed, with every tuned single critic
results/her/plots/speed_SETTING.png compares each method with and without HER.
"""

import copy
import json
from collections.abc import Callable
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as Config  # noqa: E402
from src.study import compare  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ARMS = {  # arm: label, color; the color belongs to the arm in every figure
    "single": ("Single critic", "#257de0"),
    "mc_sum": ("Multi-critic, sum", "#f47230"),
    "mc_gamma": ("Multi-critic, own discounts", "#00b894"),
    "mc_norm": ("Multi-critic, adaptive weights", "#f2a600"),
    "mc_pcgrad": ("Multi-critic, PCGrad", "#ee7fac"),
    "total_3": ("Three critics on the total", "#008a17"),
    "single_tuned": ("Single critic, tuned", "#6a4ce2"),
    "single_effort_3": ("Single critic, tuned, effort x3", "#6a4ce2"),
    "single_effort_4": ("Single critic, tuned, effort x4", "#6a4ce2"),
    "mc_gamma_effort_3": ("Own discounts, effort x3", "#00b894"),
    "mc_gamma_effort_4": ("Own discounts, effort x4", "#00b894")}
STYLES = {arm: {"3": "--", "4": ":"}.get(arm.rpartition("_effort_")[2], "-") for arm in ARMS}
MEASURES = {"success": "Success (%)", "smooth": "Smooth Success (%)", "fast": "Fast Success (%)"}
DENSITY = [config.density * 100 for config in Config.MAPS.values()]
HIT_NAMES = {2: "Static Blocks", 3: "Moving Blocks", 4: "Room"}  # outcome codes of nav_env.py
STEPS_M = Config.PPOConfig.num_envs * Config.PPOConfig.rollout_steps / 1e6  # millions per update

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 130})

Curve = dict[int, float]  # value by update
Getter = Callable[["Group", str, int], Curve]


class Group:
    """The runs of one stage and setting, read once."""

    def __init__(self, folder: Path, limits: dict[str, float] | None) -> None:
        found = compare.list_runs(folder)
        self.limits = limits
        self.runs = {arm: found[arm] for arm in ARMS if arm in found}
        self.seeds = sorted(set().union(*self.runs.values()))
        self.flights = {(arm, seed): {int(p.stem): compare.read_flights(p)
                                      for p in sorted((run / "dev").glob("*.json"))}
                        for arm, runs in self.runs.items() for seed, run in runs.items()}
        self.logs = {(arm, seed): read_log(run / "log.jsonl")
                     for arm, runs in self.runs.items() for seed, run in runs.items()}

    def only(self, seed: int) -> "Group":
        """The same group with the runs of one seed."""
        part = copy.copy(self)
        part.runs = {arm: {seed: runs[seed]} for arm, runs in self.runs.items() if seed in runs}
        part.seeds = [seed]
        return part

    def shared(self, seed: int, update: int) -> np.ndarray | None:
        """Routes that every arm finishes with this seed at this update."""
        all_flights = [self.flights[arm, seed].get(update) if seed in runs else None
                       for arm, runs in self.runs.items()]
        if any(f is None for f in all_flights):
            return None
        return np.all([f["outcome"] == compare.SUCCESS for f in all_flights], axis=0)


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # the last line may still be on its way from the lab
            break
    return rows


# ── Curves ───────────────────────────────────────────────────────────────────
def logged(key: str, scale: float = 1.0) -> Getter:
    return lambda group, arm, seed: {row["update"]: scale * row[key]
                                     for row in group.logs[arm, seed] if key in row}


def reward_total(group: Group, arm: str, seed: int) -> Curve:
    return {row["update"]: sum(row[f"reward/{c}"] for c in Config.CHANNELS)
            for row in group.logs[arm, seed]}


def critic_loss(group: Group, arm: str, seed: int) -> Curve:
    """Mean over the critics of a method."""
    return {row["update"]: float(np.mean([x for key, x in row.items()
                                          if key.startswith("critic_loss/")]))
            for row in group.logs[arm, seed]}


def flown(value: Callable[[dict], float]) -> Getter:
    return lambda group, arm, seed: {u: value(f) for u, f in group.flights[arm, seed].items()}


def measured(key: str) -> Getter:
    return flown_with_limits(lambda flights, limits: compare.score(flights, limits)[key])


def flown_with_limits(value: Callable[[dict, dict], float]) -> Getter:
    return lambda group, arm, seed: {} if group.limits is None else {
        u: value(f, group.limits) for u, f in group.flights[arm, seed].items()}


def on_arrivals(key: str) -> Getter:
    return flown(lambda f: average(f[key], f["outcome"] == compare.SUCCESS))


def on_all(key: str) -> Getter:
    return flown(lambda f: float(f[key].mean()))


def on_shared(key: str) -> Getter:
    def curve(group: Group, arm: str, seed: int) -> Curve:
        rows = {u: (f, group.shared(seed, u)) for u, f in group.flights[arm, seed].items()}
        return {u: average(f[key], shared) for u, (f, shared) in rows.items() if shared is not None}
    return curve


def average(values: np.ndarray, mask: np.ndarray) -> float:
    return float(values[mask].mean()) if mask.any() else np.nan


def share_of(outcome: int) -> Getter:
    return flown(lambda f: 100 * float((f["outcome"] == outcome).mean()))


def success(flights: dict) -> float:
    return 100 * float((flights["outcome"] == compare.SUCCESS).mean())


# ── Figures: title of each panel and its curve ───────────────────────────────
OUTCOME = {
    "Success (%)": flown(success), "Smooth Success (%)": measured("smooth"),
    "Fast Success (%)": measured("fast"),
    **{f"Collisions with {name} (%)": share_of(code) for code, name in HIT_NAMES.items()},
    "Timeouts (%)": share_of(0), "Closest Distance to the Goal, All Flights (m)":
        on_all("closest_goal_m")}  # success by density fills the ninth panel
MOTION = {
    "RMS Jerk on Arrivals (m/s³)": on_arrivals("jerk_rms_mps3"),
    "RMS Jerk on All Flights (m/s³)": on_all("jerk_rms_mps3"),
    "RMS Jerk on Shared Routes (m/s³)": on_shared("jerk_rms_mps3"),
    "Acceleration on Arrivals (m/s²)": on_arrivals("acc_mps2"),
    "Acceleration on All Flights (m/s²)": on_all("acc_mps2"),
    "Mean Throttle (% of Maximum Rotor Speed)": flown(lambda f: 100 * float(f["throttle"].mean())),
    "Maximum Tilt in Any Direction (°)": on_arrivals("max_tilt_deg"),
    "Maximum Roll (°)": on_arrivals("max_roll_deg"),
    "Maximum Pitch (°)": on_arrivals("max_pitch_deg"),
    "Flight Speed on Arrivals (m/s)": on_arrivals("speed_mps"),
    "Route Speed on Arrivals (m/s)": on_arrivals("route_speed_mps"),
    "RMS Command Change on Arrivals": on_arrivals("change_rms")}
CRITICS = {
    "Value, Sum of Critics": logged("value/sum"),
    "Value Error, Sum": logged("value_error/sum"),
    "Explained Variance, Sum": logged("explained/sum"), "Mean Critic Loss": critic_loss} | {
    f"{title}, {name.title()} Critic": logged(f"{key}/{name}") for name in Config.CHANNELS
    for title, key in (("Value", "value"), ("Value Error", "value_error"),
                       ("Explained Variance", "explained"), ("Loss", "critic_loss"))}
TRAINING = {
    "Total Reward per Step": reward_total,
    **{f"{name.title()} Reward per Step": logged(f"reward/{name}") for name in Config.CHANNELS},
    "Training Success, Open Densities (%)": logged("success", 100),
    "Open Densities": logged("open_levels"), "Actor Loss": logged("actor_loss"),
    "KL per Update": logged("kl"), "Exploration (Standard Deviation)": logged("std"),
    "Actor Learning Rate": logged("actor_lr"), "Actor Epochs": logged("actor_epochs"),
    "Conflicting Gradient Pairs (Share)": logged("conflicts"),
    **{f"Weight of the {name.title()} Channel": logged(f"weight/{name}")
       for name in Config.CHANNELS},
    "Hindsight Samples per Update": logged("hindsight_samples")}


def draw_curves(axis: plt.Axes, group: Group, getter: Getter) -> bool:
    """Mean line and range over the seeds that have reached each update."""
    is_drawn = False
    for arm, runs in group.runs.items():
        curves = [curve for seed in runs if (curve := getter(group, arm, seed))]
        updates = sorted(set().union(*curves))
        rows = [[c[u] for c in curves if u in c and np.isfinite(c[u])] for u in updates]
        points = [(u * STEPS_M, np.mean(r), min(r), max(r)) for u, r in zip(updates, rows) if r]
        if not points:
            continue
        x, mean, low, high = zip(*points)
        label, color = ARMS[arm]
        axis.plot(x, mean, STYLES[arm], color=color, label=label,
                  marker="o" if len(x) < 10 else None, markersize=5, markeredgecolor="white")
        axis.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
        is_drawn = True
    return is_drawn


def plot_panels(group: Group, panels: dict[str, Getter], columns: int, title: str, path: Path,
                last: Callable[[plt.Axes, Group], None] | None = None) -> None:
    count = len(panels) + (last is not None)
    rows = -(-count // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.1 * columns, 2.7 * rows + 1),
                                squeeze=False)
    for axis, (name, getter) in zip(axes.flat, panels.items()):
        if not draw_curves(axis, group, getter):
            axis.text(0.5, 0.5, "No data yet", transform=axis.transAxes, ha="center", color=MUTED)
        axis.set_title(name)
        if name.endswith("(%)") and not name.startswith(("Collisions", "Timeouts")):
            axis.set_ylim(0, 100)
    if last:
        last(axes.flat[count - 1], group)
    for axis in axes.flat[count:]:
        axis.set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("Environment Steps (Millions)")
    finish(figure, group, title, path)
    plt.close(figure)


def finish(figure: plt.Figure, group: Group, title: str, path: Path) -> None:
    """Title, one legend for all panels, and the file."""
    height = figure.get_figheight()
    handles = []
    for arm, runs in group.runs.items():
        label, color = ARMS[arm]
        if len(group.seeds) > 1:
            label += f" (seeds {', '.join(map(str, sorted(runs)))})"
        handles.append(plt.Line2D([], [], color=color, linestyle=STYLES[arm], label=label))
    figure.suptitle(title, x=0.01, y=1 - 0.08 / height, ha="left", va="top", fontsize=13,
                    fontweight="bold")
    columns = 4 if figure.get_figwidth() > 13 else 3
    rows = max(2, -(-len(handles) // columns))
    figure.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1 - 0.32 / height),
                  ncol=columns, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 1 - (0.47 + 0.19 * rows) / height))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    print("PLOT", path)


def draw_density(axis: plt.Axes, group: Group) -> None:
    """Success by density at the last evaluation of every seed."""
    for arm, runs in group.runs.items():
        rows = []
        for seed in runs:
            if flights := group.flights[arm, seed]:
                last = flights[max(flights)]
                won = last["outcome"] == compare.SUCCESS
                rows.append([100 * won[last["level"] == k].mean() for k in range(len(DENSITY))])
        if rows:
            axis.plot(DENSITY, np.mean(rows, 0), STYLES[arm], marker="o", color=ARMS[arm][1],
                      markersize=5, markeredgecolor="white")
    axis.set(title="Success by Density, Last Evaluation (%)", ylim=(0, 100))
    axis.annotate("Density (% of volume)", (1, 0.03), xycoords="axes fraction", ha="right",
                  color=MUTED, fontsize=8.5)


# ── Final comparison ─────────────────────────────────────────────────────────
def finished(runs: dict[int, Path]) -> dict[int, Path]:
    out = {}
    for seed, run in runs.items():
        updates = json.loads((run / "run.json").read_text())["updates"]
        if (run / "dev" / f"{updates:05d}.json").exists():
            out[seed] = run
    return out


def plot_final(group: Group, title: str, path: Path) -> None:
    """One dot per seed; the diamond is their mean and the bar their range."""
    base = finished(group.runs.get("single", {}))
    arms = {arm: finished(runs) for arm, runs in group.runs.items() if arm != "single"}
    arms = {arm: runs for arm, runs in arms.items() if runs.keys() & base.keys()}
    if group.limits is None or not arms:
        return
    figure, axes = plt.subplots(1, 3, figsize=(12.3, 0.62 * len(arms) + 2.3), sharey=True)
    for axis, (key, name) in zip(axes, MEASURES.items()):
        for y, (arm, runs) in enumerate(arms.items()):
            color = ARMS[arm][1]
            gap = compare.seed_gaps(runs, base, group.limits)[key]
            for seed, value in gap.items():
                axis.plot(value, y + 0.25, "o", color=color, alpha=0.6, markersize=5)
                axis.annotate(str(seed), (value, y + 0.25), (0, -11), ha="center", fontsize=7,
                              textcoords="offset points", color=MUTED)
            axis.plot([min(gap.values()), max(gap.values())], [y, y], color=color)
            axis.plot(compare.mean(gap), y, "D", color=color, markeredgecolor="white", markersize=8)
        axis.axvline(0, color=MUTED, linewidth=1)
        axis.axvline(compare.MARGINS[key], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        axis.set(title=name.replace(" (%)", ""), xlabel="Points Above the Single Critic",
                 ylim=(len(arms) - 0.4, -0.6))
        axis.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(arms)), [ARMS[arm][0] for arm in arms], color=INK)
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    figure.text(0.01, 0.01, "Dots are seeds (numbered), diamonds their mean, bars their range. "
                "Dashed: smallest gain that matters.", color=MUTED, fontsize=8.5)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path)
    plt.close(figure)
    print("PLOT", path)


def plot_tradeoff(group: Group, singles: dict[str, dict[int, Path]], title: str,
                  path: Path) -> None:
    """Mean of each arm over its finished seeds. singles are the tuning attempts."""
    arms, tries = ({arm: list(done.values()) for arm, runs in some.items()
                    if (done := finished(runs))} for some in (group.runs, singles))
    if not arms:
        return
    figure, axes = plt.subplots(1, 2, figsize=(12.3, 5.2), sharey=True)
    panels = (("jerk_rms_mps3", "RMS Jerk on Arrivals (m/s³), Lower Is Smoother"),
              ("route_speed_mps", "Route Speed on Arrivals (m/s)"))
    for axis, (key, name) in zip(axes, panels):
        for arm, runs in (tries | arms).items():
            flights = [compare.last_flights(run) for run in runs]
            x = np.mean([average(f[key], f["outcome"] == compare.SUCCESS) for f in flights])
            y = np.mean([success(f) for f in flights])
            is_try = arm in tries
            label, color = (arm.removeprefix("single_"), ARMS["single"][1]) if is_try else ARMS[arm]
            axis.plot(x, y, "o", color="white" if is_try else color, markeredgecolor=color,
                      markersize=8, markeredgewidth=1.5)
            below = arm.endswith("_effort_4")  # its label may meet that of effort x3
            axis.annotate(label, (x, y), (7, -11 if below else 4), textcoords="offset points",
                          fontsize=8.5, color=MUTED if is_try else INK)
        axis.set_xlabel(name)
        axis.margins(0.15)
    axes[0].set_ylabel("Success (%)")
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    note = " Open circles are attempts to tune the single critic." if tries else ""
    figure.text(0.01, 0.01, f"At the last update, averaged over the seeds.{note}", color=MUTED,
                fontsize=8.5)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path)
    plt.close(figure)
    print("PLOT", path)


def draw_group(group: Group, singles: dict[str, dict[int, Path]], title: str, out: Path,
               name: str) -> None:
    """Every figure of one stage and setting. title has a place for the figure's subject."""
    plot_panels(group, OUTCOME, 3, title.format("Outcome"), out / f"{name}_outcome.png",
                draw_density)
    for key, panels, columns in (("motion", MOTION, 3), ("critics", CRITICS, 4),
                                 ("training", TRAINING, 4)):
        plot_panels(group, panels, columns, title.format(key.title()), out / f"{name}_{key}.png")
    plot_final(group, title.format("Difference From the Single Critic"), out / f"{name}_final.png")
    plot_tradeoff(group, singles, title.format("Success, Smoothness and Speed"),
                  out / f"{name}_tradeoff.png")


def plot_speed(setting: str, limits: dict[str, float], path: Path) -> None:
    """Each method with HER (solid) and without (dashed), on the seeds that have both."""
    plain, hindsight = (compare.list_runs(Config.RESULTS_DIR / phase / "confirm" / setting)
                        for phase in ("no_her", "her"))
    figure, axes = plt.subplots(1, 3, figsize=(12.3, 4.4))
    for axis, (key, name) in zip(axes, MEASURES.items()):
        for arm in (arm for arm in ARMS if arm in hindsight and arm in plain):
            seeds = hindsight[arm].keys() & plain[arm].keys()
            for runs, style, label in ((hindsight, "-", "with HER"), (plain, "--", "without")):
                rows: dict[int, list[float]] = {}
                for seed in seeds:
                    for p in (runs[arm][seed] / "dev").glob("*.json"):
                        rows.setdefault(int(p.stem), []).append(
                            compare.score(compare.read_flights(p), limits)[key])
                x = sorted(update for update, row in rows.items() if len(row) == len(seeds))
                axis.plot([u * STEPS_M for u in x], [np.mean(rows[u]) for u in x], style,
                          color=ARMS[arm][1], marker="o", markersize=4, markeredgecolor="white",
                          label=f"{ARMS[arm][0]}, {label}")
        axis.set(title=name, ylim=(0, 100), xlabel="Environment Steps (Millions)")
    figure.suptitle(f"Learning With and Without HER: {setting.title()} Setting, Mean of Shared "
                    "Seeds", x=0.01, ha="left", fontsize=13, fontweight="bold")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower left", ncol=4, fontsize=8.5)
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    print("PLOT", path)


def is_current(drawing: Path, folders: list[Path], choice: Path) -> bool:
    """Whether a drawing is newer than all the data behind it."""
    if not drawing.exists():
        return False
    data = [path for folder in folders for path in (*folder.glob("*/log.jsonl"),
                                                    *folder.glob("*/dev/*.json"))]
    data += [choice] * choice.exists()
    return all(path.stat().st_ctime < drawing.stat().st_mtime for path in data)


def main() -> None:
    choice_path = Config.RESULTS_DIR / "no_her" / "choice.json"
    limits = json.loads(choice_path.read_text())["limits"] if choice_path.exists() else None
    for phase, label in (("no_her", "Without HER"), ("her", "With HER")):
        root = Config.RESULTS_DIR / phase
        for stage in ("screen", "confirm"):
            for setting in Config.SETTINGS:
                tries = root / ("challenge" if stage == "screen" else "none") / setting
                name, out = f"{stage}_{setting}", root / "plots"
                if is_current(out / f"all_seeds/{name}_outcome.png",
                              [root / stage / setting, tries], choice_path):
                    continue
                group = Group(root / stage / setting, limits)
                if not group.runs:
                    continue
                singles = compare.list_runs(tries)
                title = f"{{}}: {stage.title()}, {setting.title()} Setting, {label}"
                for seed in group.seeds:
                    alone = {arm: {seed: runs[seed]} for arm, runs in singles.items()
                             if seed in runs}
                    draw_group(group.only(seed), alone, f"{title}, Seed {seed}",
                               out / f"seed_{seed}", name)
                draw_group(group, singles, title, out / "all_seeds", name)  # last, see is_current
    for setting in Config.SETTINGS:
        folder = Config.RESULTS_DIR / "her/confirm" / setting
        path = Config.RESULTS_DIR / "her/plots" / f"speed_{setting}.png"
        if limits and folder.exists() and not is_current(path, [folder], choice_path):
            plot_speed(setting, limits, path)


if __name__ == "__main__":
    main()
