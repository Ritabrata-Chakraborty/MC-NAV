"""Build MC-NAV manuscript figures and tables from synced development results."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
METHODS = (
    "single", "dnav", "single_wide", "ensemble_mean", "mc_sum", "mc_ensemble",
    "mc_wide", "mc_norm", "mc_loss_sum", "mc_pcgrad", "mc_gamma", "mc_norm_gamma",
    "mc_lagrange",
)
OUTCOMES = ("success", "hit_static", "hit_moving", "hit_room", "timeout")
FLIGHT_FIELDS = (
    "time_s", "straight_m", "climb_m", "clearance_m", "closest_goal_m", "path_m",
    "top_speed_mps", "max_tilt_deg", "max_spin_rps",
)
COLORS = {
    "single": "#1C4C79", "ensemble_mean": "#007866", "mc_sum": "#B34117",
    "mc_ensemble": "#75509A", "mc_wide": "#666568", "single_wide": "#4E638E",
    "mc_norm": "#A34A1D", "mc_loss_sum": "#8D3270", "mc_pcgrad": "#236C66",
}
STYLES = ("-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)))


def load_runs(results: Path) -> dict:
    runs = {}
    reference = None
    routes = None
    for method in METHODS:
        directory = results / f"{method}_s0"
        settings = json.loads((directory / "run.json").read_text())
        common = {key: settings[key] for key in ("task_config", "ppo", "maps", "versions")}
        reference = common if reference is None else reference
        if common != reference or settings["seed"] != 0 or settings["method"] != method:
            raise ValueError(f"Unexpected run configuration in {directory}")

        evaluations = []
        for path in sorted((directory / "eval/dev").glob("iter_*.json")):
            record = json.loads(path.read_text())
            flights = record["flights"]
            route_key = [(f["level"], f["map"], f["straight_m"], f["climb_m"]) for f in flights]
            routes = route_key if routes is None else routes
            counts = Counter(f["outcome"] for f in flights)
            if (routes != route_key or len(flights) != 160 or set(counts) - set(OUTCOMES)
                or record["method"] != method or record["seed"] != 0 or record["split"] != "dev"
                or path.stem != f"iter_{record['update']:05d}"):
                raise ValueError(f"Unexpected development records in {path}")
            for outcome in OUTCOMES:
                if not math.isclose(record[outcome], counts[outcome] / len(flights)):
                    raise ValueError(f"Flight outcomes disagree with saved rates in {path}")
            if not math.isclose(record["collision"], 1 - record["success"] - record["timeout"],
                                abs_tol=1e-12):
                raise ValueError(f"Invalid collision rate in {path}")
            evaluations.append(record)

        # A live run can be writing the next log line at the moment the file is synced.
        raw_log = (directory / "log.jsonl").read_bytes()
        train = [json.loads(line) for line in raw_log.splitlines(keepends=True)
                 if line.endswith(b"\n")]
        expected = list(range(0, evaluations[-1]["update"] + 1, 250))
        if [q["update"] for q in evaluations] != expected or not train:
            raise ValueError(f"Missing checkpoint or training log in {directory}")
        runs[method] = {"eval": evaluations, "train": train}
    return runs


def method_tex(method: str) -> str:
    return r"\texttt{" + method.replace("_", r"\_") + "}"


def fraction(record: dict, levels: range) -> float:
    flights = [f for f in record["flights"] if f["level"] in levels]
    return sum(f["outcome"] == "success" for f in flights) / len(flights)


def write_tables(runs: dict, output: Path, snapshot: str) -> None:
    complete = {m: r for m, r in runs.items() if r["eval"][-1]["update"] == 5000}
    partial = {m: r for m, r in runs.items() if m not in complete}
    headline, physical, interim, training_summary = [], [], [], []
    for method, run in complete.items():
        checkpoints = run["eval"]
        final = checkpoints[-1]
        counts = Counter(f["outcome"] for f in final["flights"])
        late = [r for r in checkpoints if r["update"] >= 4000]
        arrivals = sum(f["outcome"] == "success" for r in late for f in r["flights"])
        tail = Decimal(100 * arrivals) / (160 * len(late))
        peak = Decimal(100 * max(round(r["success"] * 160) for r in checkpoints)) / 160
        duration = statistics.median(f["time_s"] for f in final["flights"])
        headline.append(" & ".join((method_tex(method), *(str(counts[k]) for k in OUTCOMES),
                                    f"{duration:.2f}", f"{tail:.2f}",
                                    str(peak.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)))))
        success = [f for f in final["flights"] if f["outcome"] == "success"]
        if success:
            medians = [f"{statistics.median(f[k] for f in success):.2f}"
                       for k in ("time_s", "top_speed_mps", "max_tilt_deg",
                                 "max_spin_rps", "clearance_m")]
            physical.append(" & ".join((method_tex(method), str(len(success)), *medians,
                                        str(sum(f["max_tilt_deg"] > 90 for f in success)))))
    for method, run in partial.items():
        train, final = run["train"][-1], run["eval"][-1]
        outcomes = Counter(f["outcome"] for f in final["flights"])
        hits = sum(outcomes[k] for k in ("hit_static", "hit_moving", "hit_room"))
        interim.append(" & ".join((method_tex(method), str(train["update"]), str(final["update"]),
                                   str(outcomes["success"]), str(hits), str(outcomes["timeout"]))))
        label = method_tex(method)
        hit = 100 * train["collision"]
        duration = 0.02 * train["episode_steps"]
        training_summary.append(fr"{label} ({hit:.1f}\% and {duration:.2f}\,s)")

    def table(name: str, rows: list[str]) -> str:
        return f"\\newcommand{{\\{name}}}{{%\n" + "".join(
            row + " \\\\\n" for row in rows) + "}\n"

    text = (
        "% Generated by src/draw/paper.py from development artifacts.\n"
        f"\\newcommand{{\\SnapshotDate}}{{{snapshot}}}\n"
        f"\\newcommand{{\\CompleteRuns}}{{{len(complete)}}}\n"
        f"\\newcommand{{\\PartialRuns}}{{{len(partial)}}}\n"
        f"\\newcommand{{\\CheckpointCount}}{{{sum(len(r['eval']) for r in runs.values())}}}\n"
        + table("OutcomeRows", headline) + table("FlightRows", physical)
        + table("InterimRows", interim)
    )
    if training_summary:
        rows = ", ".join(training_summary[:-1]) + ", and " + training_summary[-1]
        text += (r"\newcommand{\InterimTrainingSummary}{The latest ten-update training windows "
                 r"recorded the following collision rates and mean durations for "
                 + rows + ".}\n")
    else:
        text += "\\newcommand{\\InterimTrainingSummary}{}\n"
    (output / "results_tables.tex").write_text(text)


def write_csv(runs: dict, output: Path) -> None:
    with (output / "development_flights.csv").open("w", newline="") as stream:
        fields = ["method", "seed", "update", "route_index", "map", "density_target_pct", "outcome",
                  *FLIGHT_FIELDS]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method, run in runs.items():
            for record in run["eval"]:
                for route, flight in enumerate(record["flights"]):
                    fields = {key: flight[key] for key in ("map", "outcome", *FLIGHT_FIELDS)}
                    writer.writerow({"method": method, "seed": 0, "update": record["update"],
                                     "route_index": route,
                                     "density_target_pct": f"{0.9 + 0.3 * flight['level']:.1f}",
                                     **fields})


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0, "axes.labelsize": 8.0,
        "axes.titlesize": 8.5, "legend.fontsize": 7.0, "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3, "pdf.fonttype": 42, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "grid.color": "#dddddd",
        "grid.linewidth": 0.55, "axes.linewidth": 0.7,
    })


def save_scenes(results: Path, figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(3.49, 1.50), layout="constrained")
    for ax, (folder, label) in zip(axes, (("mixed_09_s0", "(a) 0.9% Target Density"),
                                         ("mixed_36_s9", "(b) 3.6% Target Density"))):
        path = results / "isaac_preview" / folder / "corner.png"
        ax.imshow(plt.imread(path))
        ax.set_title(label, pad=2)
        ax.set_axis_off()
    fig.savefig(figures / "rooms.pdf", dpi=300)
    plt.close(fig)


def save_actor_objectives(figures: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.12, 1.66), layout="constrained")
    ax.set(xlim=(0, 7.12), ylim=(0, 1.66))
    ax.set_axis_off()
    ax.text(0.02, 1.56, "Goal, Safety, and Effort Advantages from Separate Critics",
            fontsize=8.4, weight="semibold", va="center")
    rows = (
        ("Joint normalization", "Sum channels", "Normalize once", "Clip one surrogate"),
        ("Per-channel normalization", "Normalize channels", "Sum and normalize",
         "Clip one surrogate"),
        ("Separate objectives", "Normalize channels", "Clip a surrogate per channel",
         "Sum gradients or use PCGrad"),
    )
    columns = (1.83, 3.40, 5.25, 7.08)
    for y, row, color in zip((1.13, 0.68, 0.23), rows, ("#B34117", "#1C4C79", "#75509A")):
        ax.text(0.02, y, row[0], color=color, fontsize=8, va="center")
        for i, label in enumerate(row[1:]):
            left, right = columns[i] + 0.09, columns[i + 1] - 0.09
            ax.add_patch(plt.Rectangle((left, y - 0.14), right - left, 0.28,
                                       facecolor="#f7f7f7", edgecolor=color, linewidth=0.65))
            ax.text((right + left) / 2, y, label, ha="center", va="center", fontsize=7.3)
            if i < 2:
                ax.annotate("", xy=(right + 0.15, y), xytext=(right + 0.025, y),
                            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.75,
                                        "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8})
    fig.savefig(figures / "actor_objectives.pdf")
    plt.close(fig)


def save_evaluation_figures(runs: dict, figures: Path) -> None:
    visible = ("single", "ensemble_mean", "mc_sum", "mc_ensemble", "mc_wide")
    fig, (learning, density) = plt.subplots(1, 2, figsize=(7.12, 2.65))
    fig.subplots_adjust(left=0.078, right=0.988, bottom=0.29, top=0.87, wspace=0.27)
    for index, method in enumerate(visible):
        evaluations = runs[method]["eval"]
        late = [r for r in evaluations if r["update"] >= 4000]
        style = {"color": COLORS[method], "ls": STYLES[index], "lw": 1.5}
        learning.plot([r["update"] for r in evaluations],
                      [100 * r["success"] for r in evaluations], label=method, **style)
        level_rates = [100 * statistics.mean(fraction(r, range(k, k + 1)) for r in late)
                       for k in range(10)]
        density.plot(range(10), level_rates, marker=("o", "s", "^", "D", "v")[index],
                     ms=3.0, **style)

    learning.axvline(3750, color="#737373", ls="--", lw=0.75, zorder=0)
    learning.set(xticks=[0, 1250, 2500, 3750, 5000], ylim=(-2, 84),
                 title="(a) Development Learning Curves", xlabel="PPO update",
                 ylabel="Arrival rate (%)")
    density.set(xticks=range(10), xticklabels=[f"{0.9 + 0.3*k:.1f}" for k in range(10)],
                ylim=(-2, 100), title="(b) Late Checkpoint Mean by Density",
                xlabel="Target occupancy (%)", ylabel="Arrival rate (%)")
    for ax in (learning, density):
        ax.grid(axis="y")
    handles, labels = learning.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.025), columnspacing=1.45)
    fig.savefig(figures / "development.pdf")
    plt.close(fig)


def save_training_figure(runs: dict, figures: Path) -> None:
    fig, (duration, collision) = plt.subplots(1, 2, figsize=(7.12, 2.5))
    fig.subplots_adjust(left=0.078, right=0.988, bottom=0.29, top=0.87, wspace=0.27)
    # The ten-update logs average completed episodes. Plot every tenth logged value.
    series = {method: [row for row in run["train"] if row["update"] % 100 == 0]
              for method, run in runs.items()}
    for index, method in enumerate(("mc_sum", "single_wide")):
        rows = series[method]
        style = {"color": COLORS[method], "ls": STYLES[index], "lw": 1.3}
        x = [row["update"] for row in rows]
        duration.plot(x, [row["episode_steps"] * 0.02 for row in rows], label=method, **style)
        collision.plot(x, [100 * row["collision"] for row in rows], **style)
    failed = ("mc_norm", "mc_loss_sum", "mc_pcgrad")
    x = [row["update"] for row in series[failed[0]]]
    for ax, metric, scale in ((duration, "episode_steps", 0.02), (collision, "collision", 100)):
        values = [[scale * row[metric] for row in series[method]] for method in failed]
        points = list(zip(*values))
        color = "#75509A"
        ax.fill_between(x, [min(y) for y in points], [max(y) for y in points],
                        color=color, alpha=0.19, linewidth=0)
        ax.plot(x, [statistics.mean(y) for y in points], color=color, ls=":",
                lw=1.65, label="Per-channel normalized arms")
    duration.set(title="(a) Training Episode Duration", ylabel="Mean duration (s)", ylim=(0, 21))
    collision.set(title="(b) Training Collision Rate", ylabel="Collision rate (%)", ylim=(-2, 104))
    for ax in (duration, collision):
        ax.set(xlabel="PPO update", xticks=[0, 1250, 2500, 3750, 5000])
        ax.grid(axis="y")
    handles, labels = duration.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.025), columnspacing=1.35)
    fig.savefig(figures / "training.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/paper")
    parser.add_argument("--snapshot", required=True, help="Local timestamp of the result sync")
    args = parser.parse_args()
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.results)
    write_tables(runs, args.output, args.snapshot)
    write_csv(runs, args.output)
    set_style()
    save_scenes(args.results, figures)
    save_actor_objectives(figures)
    save_evaluation_figures(runs, figures)
    save_training_figure(runs, figures)


if __name__ == "__main__":
    main()
