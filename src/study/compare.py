"""Decision rules of the study, applied to the last evaluation of every run (NumPy only).

python -m src.study.compare        prints the state of the study in results/no_her and results/her
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

import config as Config

SUCCESS = 1  # outcome code in src/env/nav_env.py
MARGINS = {"success": 2.0, "smooth": 3.0, "fast": 3.0}  # points; smaller gains do not matter
EARLY_UPDATES, FINAL_UPDATE = (100, 200, 300, 400), 800  # evaluations that test HER
EARLY_GAIN = 3.0  # points of mean success over the early evaluations
FIRST_CHECK = 85.0  # % success that Normal single has to reach in the screen
Flights = dict[str, np.ndarray]
Scores = dict[str, float]


# ── Reading runs: STAGE/SETTING/ARM_sSEED ────────────────────────────────────
def list_runs(folder: Path) -> dict[str, dict[int, Path]]:
    """Run folders by arm and seed."""
    arms: dict[str, dict[int, Path]] = {}
    for path in sorted(folder.glob("*_s*")):
        match = re.fullmatch(r"(.+)_s(\d+)", path.name)
        if match and (path / "run.json").exists():
            arms.setdefault(match[1], {})[int(match[2])] = path
    return arms


def read_flights(path: Path) -> Flights:
    return {key: np.array(x) for key, x in json.loads(path.read_text()).items()}


def last_flights(run: Path) -> Flights:
    """The final evaluation; fails if the run is not finished."""
    updates = json.loads((run / "run.json").read_text())["updates"]
    return read_flights(run / "dev" / f"{updates:05d}.json")


# ── Measures ─────────────────────────────────────────────────────────────────
def find_limits(runs: list[Path]) -> dict[str, float]:
    """Median jerk and route speed over the arrivals of these runs."""
    flights = [last_flights(run) for run in runs]
    jerk, speed = (np.concatenate([f[key][f["outcome"] == SUCCESS] for f in flights])
                   for key in ("jerk_rms_mps3", "route_speed_mps"))
    return {"jerk_rms_mps3": float(np.median(jerk)), "route_speed_mps": float(np.median(speed))}


def score(flights: Flights, limits: dict[str, float]) -> Scores:
    """Share of all flights, in %, that count for each measure."""
    won = flights["outcome"] == SUCCESS
    return {"success": 100 * won.mean(),
            "smooth": 100 * (won & (flights["jerk_rms_mps3"] < limits["jerk_rms_mps3"])).mean(),
            "fast": 100 * (won & (flights["route_speed_mps"] > limits["route_speed_mps"])).mean()}


def mean_scores(runs: dict[int, Path], limits: dict[str, float]) -> Scores:
    rows = [score(last_flights(run), limits) for run in runs.values()]
    return {key: float(np.mean([row[key] for row in rows])) for key in MARGINS}


# ── Stage 1: the most promising method and setting ───────────────────────────
def best_gain(scores: Scores, base: Scores) -> tuple[float, str]:
    """Largest gain in units of its margin. Motion counts only if success has not dropped."""
    gains = {key: (scores[key] - base[key]) / margin for key, margin in MARGINS.items()}
    if scores["success"] - base["success"] < -MARGINS["success"]:
        gains = {"success": gains["success"]}
    measure = max(gains, key=gains.get)
    return gains[measure], measure


def pick_method(screen: Path, limits: dict[str, float]) -> dict:
    """The multi-critic arm and setting with the largest gain over single in the same setting."""
    options = []
    for setting in Config.SETTINGS:
        arms = list_runs(screen / setting)
        base = mean_scores(arms["single"], limits)
        for arm, runs in arms.items():
            if Config.METHODS[arm].is_split:
                gain, measure = best_gain(mean_scores(runs, limits), base)
                options.append({"method": arm, "setting": setting, "measure": measure,
                                "gain": gain})
    return max(options, key=lambda option: option["gain"])


# ── Stage 2: the single critic closest to that method ────────────────────────
def shortfall(scores: Scores, target: Scores) -> float:
    """How far the worst measure lies below the target's, in units of its margin."""
    return max((target[key] - scores[key]) / margin for key, margin in MARGINS.items())


def rank_singles(arms: dict[str, dict[int, Path]], target: Scores,
                 limits: dict[str, float]) -> list[str]:
    """Arms, the closest to the target or the farthest beyond it first."""
    return sorted(arms, key=lambda arm: shortfall(mean_scores(arms[arm], limits), target))


# ── Stage 3: verdict ─────────────────────────────────────────────────────────
def seed_gaps(a: dict[int, Path], b: dict[int, Path],
              limits: dict[str, float]) -> dict[str, dict[int, float]]:
    """a - b in points for each measure and shared seed."""
    seeds = sorted(a.keys() & b.keys())
    if not seeds:
        raise ValueError("the methods share no seed")
    rows = {s: (score(last_flights(a[s]), limits), score(last_flights(b[s]), limits))
            for s in seeds}
    return {key: {s: float(x[key] - y[key]) for s, (x, y) in rows.items()} for key in MARGINS}


def judge_hindsight(plain: dict[int, Path], hindsight: dict[int, Path]) -> dict:
    """Whether HER makes one method learn faster."""
    early, final = {}, {}
    for seed in sorted(hindsight):
        gaps = {}
        for update in (*EARLY_UPDATES, FINAL_UPDATE):
            on, off = (read_flights(runs[seed] / "dev" / f"{update:05d}.json")["outcome"]
                       for runs in (hindsight, plain))
            gap = 100 * float((on == SUCCESS).mean() - (off == SUCCESS).mean())
            gaps[update] = round(gap, 6)  # so that a gap exactly on a margin counts as on it
        final[seed] = gaps.pop(FINAL_UPDATE)
        early[seed] = mean(gaps)
    return {"early": early, "final": final,
            "is_faster": mean(early) >= EARLY_GAIN and min(early.values()) > 0
            and min(final.values()) >= -MARGINS["success"]}


def mean(gap: dict[int, float]) -> float:
    return sum(gap.values()) / len(gap)


def wins(gaps: dict[str, dict[int, float]]) -> list[str]:
    """Measures on which a beats b: by the margin on average, and with every seed."""
    keeps_success = min(gaps["success"].values()) > -MARGINS["success"]
    return [key for key, margin in MARGINS.items()
            if mean(gaps[key]) >= margin and min(gaps[key].values()) > 0
            and (key == "success" or keeps_success)]


def beats(gaps: dict[str, dict[int, float]]) -> bool:
    """a wins over b, and b wins on no measure in return."""
    back = {key: {seed: -value for seed, value in gap.items()} for key, gap in gaps.items()}
    return bool(wins(gaps)) and not wins(back)


def is_matched(gaps: dict[str, dict[int, float]]) -> bool:
    """With every seed, b is worse than a by less than the margin on every measure."""
    return all(max(gaps[key].values()) < margin for key, margin in MARGINS.items())


def disagreements(gaps: dict[str, dict[int, float]]) -> list[str]:
    """Measures on which the seeds differ by more than the margin, so another seed would help."""
    return [key for key, margin in MARGINS.items()
            if max(gaps[key].values()) - min(gaps[key].values()) > margin]


def conclude(untuned: dict, tuned: dict, ensemble: dict) -> str:
    """Conclusion from the gaps of the best multi-critic method to its opponents."""
    if not wins(untuned):
        if is_matched(untuned):
            return "Multi-critic showed no useful gain: the untuned single critic matches it."
        return "Not clear: multi-critic did not win, but a useful gain is not ruled out."
    if not wins(tuned):
        if is_matched(tuned):
            return "Multi-critic saves tuning, but a tuned single critic does the same."
        return "Not clear: multi-critic beats the untuned single critic only."
    # The gain has to hold against both opponents on the same measure.
    if set(wins(tuned)) & set(wins(ensemble)):
        return "Multi-critic is useful in its own right."
    if is_matched(ensemble):
        return "The gain comes from more networks, not from splitting the reward."
    return "Not clear: multi-critic beats the tuned single critic, but not three critics."


def judge(confirm: Path, choice: dict) -> dict:
    """Gaps of the chosen method to every opponent, and the conclusion."""
    arms, limits = list_runs(confirm / choice["setting"]), choice["limits"]
    arms.setdefault("single_tuned", arms["single"])  # if no tuning helped
    opponents = ("single", "single_tuned", "total_3")
    gaps = {name: seed_gaps(arms[choice["method"]], arms[name], limits) for name in opponents}
    return {"method": choice["method"], "setting": choice["setting"],
            "seeds": min(len(gap["success"]) for gap in gaps.values()), "gaps": gaps,
            "wins": {name: wins(gap) for name, gap in gaps.items()},
            "seeds_disagree_on": {name: disagreements(gap) for name, gap in gaps.items()},
            "conclusion": conclude(*gaps.values())}


def main() -> None:
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    for phase in ("no_her", "her"):
        for name in ("choice.json", "verdict.json"):
            path = Config.RESULTS_DIR / phase / name
            if path.exists():
                print(path, json.dumps(json.loads(path.read_text()), indent=2), sep="\n")


if __name__ == "__main__":
    main()
