"""Runs every stage of one phase in order, one training after another.

python -m src.study.stages no_her        screen, challenge, confirm, verdict
python -m src.study.stages follow_up     HER on the main methods, then more seeds
python -m src.study.stages effort        stronger effort weights in the confirmed setting
python -m src.study.stages no_her --seeds 3  one more seed in the confirmation; choices stay
python -m src.study.stages no_her --list     the runs known so far, without starting any
Finished runs are skipped and interrupted ones resume, so the same command continues a phase.
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import config as Config
from src.study import compare

SCREEN_SEEDS = range(2)
CONFIRM_SEEDS, FIRST_CONFIRM_SEED = 2, 100  # new seeds, unlike those of the screen
SCREEN_UPDATES, CONFIRM_UPDATES = 400, 800
HER_FIRST = ("mc_sum", "mc_gamma")  # HER goes on only if one of these learns faster with it
MAIN_METHODS = ("single", "mc_sum", "mc_gamma")
FOLLOW_SEEDS = range(FIRST_CONFIRM_SEED, FIRST_CONFIRM_SEED + 3)
EFFORTS = (3, 4)  # times the setting's effort weight; the challenge stopped at 2
SCREEN_METHODS = ("single", "mc_sum", "mc_gamma", "mc_norm", "mc_pcgrad")


@dataclass(frozen=True)
class Arm:
    """One line of a comparison; changes are train.py --set values."""

    name: str
    method: str
    changes: tuple[str, ...] = ()
    replay: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class Job:
    folder: str  # under results/
    setting: str
    arm: Arm
    seed: int
    updates: int
    is_hindsight: bool = False

    @property
    def run(self) -> str:
        return f"{self.folder}/{self.setting}/{self.arm.name}_s{self.seed}"

    @property
    def path(self) -> Path:
        return Config.RESULTS_DIR / self.run

    def command(self) -> list[str]:
        out = [self.run, "--method", self.arm.method, "--setting", self.setting,
               "--seed", str(self.seed), "--updates", str(self.updates)]
        out += ["--set", *self.arm.changes] if self.arm.changes else []
        out += ["--replay", *self.arm.replay] if self.arm.replay else []
        return out + ["--hindsight"] * self.is_hindsight


# ── The runs of each stage ───────────────────────────────────────────────────
def screen_jobs() -> list[Job]:
    """Normal single first, because it checks the learner. Then seed by seed."""
    jobs = [Job("no_her/screen", setting, Arm(method, method), seed, SCREEN_UPDATES)
            for seed in SCREEN_SEEDS for setting in Config.SETTINGS for method in SCREEN_METHODS]
    return sorted(jobs, key=lambda job: (job.setting, job.arm.name) != ("normal", "single"))


def challenge_arms(setting: str) -> tuple[list[Arm], list[Arm]]:
    """Single critics with another discount, and with other reward weights."""
    effort = Config.SETTINGS[setting].get("effort_weight", Config.TaskConfig.effort_weight)
    discounts = [Arm(f"single_gamma_{g}", "single", (f"ppo.gamma={g}",))
                 for g in (0.98, 0.99, 0.9975)]
    weights = [Arm("single_effort_half", "single", (f"task.effort_weight={effort / 2}",)),
               Arm("single_effort_double", "single", (f"task.effort_weight={effort * 2}",)),
               Arm("single_safety_double", "single", ("task.safety_weight=2.0",))]
    return discounts, weights


def challenge_jobs(choice: dict, arms: list[Arm]) -> list[Job]:
    return [Job("no_her/challenge", choice["setting"], arm, seed, SCREEN_UPDATES)
            for seed in SCREEN_SEEDS for arm in arms]


def confirm_jobs(choice: dict, phase: str, seeds: int) -> list[Job]:
    tuned = choice["tuned"]
    changes, replay = tuple(tuned["changes"]), tuple(tuned["replay"])
    arms = [Arm("single", "single"), Arm("single_tuned", "single", changes, replay),
            Arm(choice["method"], choice["method"]), Arm("total_3", "total_3", changes, replay)]
    if not changes and not replay:  # no tuning helped, so both single critics are the same runs
        arms.pop(1)
    if choice["method"] != "mc_sum":
        arms.append(Arm("mc_sum", "mc_sum"))
    return [Job(f"{phase}/confirm", choice["setting"], arm, FIRST_CONFIRM_SEED + k,
                CONFIRM_UPDATES, phase == "her") for k in range(seeds) for arm in arms]


# ── The follow-up: HER on the main methods, then a third seed and the other settings ─────────
def tuned_arm(choice: dict) -> Arm:
    tuned = choice["tuned"]
    return Arm("single_tuned", "single", tuple(tuned["changes"]), tuple(tuned["replay"]))


def hindsight_jobs(choice: dict, arms: list[Arm]) -> list[Job]:
    return [Job("her/confirm", choice["setting"], arm, seed, CONFIRM_UPDATES, True)
            for seed in FOLLOW_SEEDS[:CONFIRM_SEEDS] for arm in arms]


def seed_jobs(choice: dict) -> list[Job]:
    """The third seed of the confirmed setting, then the other settings seed by seed."""
    main = [Arm(method, method) for method in MAIN_METHODS]
    jobs = [Job("no_her/confirm", choice["setting"], arm, FOLLOW_SEEDS[-1], CONFIRM_UPDATES)
            for arm in (*main, tuned_arm(choice))]
    return jobs + [Job("no_her/confirm", setting, arm, seed, CONFIRM_UPDATES)
                   for setting in ("smooth", "normal") if setting != choice["setting"]
                   for seed in FOLLOW_SEEDS for arm in main]


def decide_hindsight(choice: dict) -> bool:
    """Whether HER goes on. Written once to results/her/decision.json."""
    path = Config.RESULTS_DIR / "her" / "decision.json"
    if not path.exists():
        plain, hindsight = (compare.list_runs(Config.RESULTS_DIR / phase / "confirm"
                                              / choice["setting"]) for phase in ("no_her", "her"))
        methods = {name: compare.judge_hindsight(plain[name], hindsight[name])
                   for name in HER_FIRST}
        path.write_text(json.dumps({"methods": methods, "goes_on": any(
            result["is_faster"] for result in methods.values())}, indent=2))
        print("HER DECISION", path.read_text(), flush=True)
    return json.loads(path.read_text())["goes_on"]


def run_follow_up() -> None:
    choice = read_choice()
    run_jobs(hindsight_jobs(choice, [Arm(method, method) for method in HER_FIRST]))
    if decide_hindsight(choice):
        run_jobs(hindsight_jobs(choice, [Arm("single", "single"), tuned_arm(choice)]))
    run_jobs(seed_jobs(choice))
    print("FOLLOW-UP FINISHED", flush=True)


# ── Stronger effort weights in the confirmed setting (PLAN.md, section 12) ───────────────────
def effort_arm(choice: dict, method: str, times: int) -> Arm:
    """single gets the discount of the tuned single; mc_gamma keeps its own discounts."""
    weight = times * Config.SETTINGS[choice["setting"]].get("effort_weight",
                                                            Config.TaskConfig.effort_weight)
    discount = [change for change in choice["tuned"]["changes"] if change.startswith("ppo.gamma=")]
    return Arm(f"{method}_effort_{times}", method,
               (*(discount if method == "single" else ()), f"task.effort_weight={weight}"))


def main_seeds(choice: dict, arms: list[Arm]) -> list[Job]:
    return [Job("no_her/confirm", choice["setting"], arm, seed, CONFIRM_UPDATES)
            for seed in FOLLOW_SEEDS for arm in arms]


def effort_jobs(choice: dict) -> list[Job]:
    """The two single critics, then the third seed of total_3."""
    tuned = choice["tuned"]
    total = Arm("total_3", "total_3", tuple(tuned["changes"]), tuple(tuned["replay"]))
    return [*main_seeds(choice, [effort_arm(choice, "single", times) for times in EFFORTS]),
            Job("no_her/confirm", choice["setting"], total, FOLLOW_SEEDS[-1], CONFIRM_UPDATES)]


def effort_path() -> Path:
    return Config.RESULTS_DIR / "no_her" / "effort.json"


def decide_effort(choice: dict) -> int | None:
    """Effort weight that the chosen method needs too, or None. Written once."""
    if not effort_path().exists():
        arms = compare.list_runs(Config.RESULTS_DIR / "no_her/confirm" / choice["setting"])
        method, limits = arms[choice["method"]], choice["limits"]
        singles = {f"single_effort_{times}": times for times in EFFORTS}
        gaps = {name: compare.seed_gaps(method, arms[name], limits) for name in singles}
        beaten = {name: compare.beats(gap) for name, gap in gaps.items()}
        closest = compare.rank_singles({name: arms[name] for name in singles},
                                       compare.mean_scores(method, limits), limits)[0]
        effort_path().write_text(json.dumps({
            "gaps": gaps, "is_beaten": beaten, "closest": closest,
            "train_with": None if all(beaten.values()) else singles[closest]}, indent=2))
        print("EFFORT DECISION", effort_path().read_text(), flush=True)
    return json.loads(effort_path().read_text())["train_with"]


def run_effort() -> None:
    choice = read_choice()
    run_jobs(effort_jobs(choice))
    if times := decide_effort(choice):
        run_jobs(main_seeds(choice, [effort_arm(choice, choice["method"], times)]))
    print("EFFORT FINISHED", flush=True)


# ── Choices between stages, kept in results/no_her/choice.json ───────────────
def choice_path() -> Path:
    return Config.RESULTS_DIR / "no_her" / "choice.json"


def read_choice() -> dict:
    return json.loads(choice_path().read_text()) if choice_path().exists() else {}


def add_choice(**entries: object) -> dict:
    """Entries are written once and never changed."""
    choice = read_choice()
    if choice.keys() & entries.keys():
        raise ValueError(f"already decided: {choice.keys() & entries.keys()}")
    choice |= entries
    choice_path().write_text(json.dumps(choice, indent=2))
    print("CHOICE", json.dumps(entries), flush=True)
    return choice


def first_check() -> None:
    runs = compare.list_runs(Config.RESULTS_DIR / "no_her/screen/normal")["single"]
    success = np.mean([100 * (compare.last_flights(run)["outcome"] == compare.SUCCESS).mean()
                       for run in runs.values()])
    print(f"CHECK Normal single reaches {success:.1f}% (needs {compare.FIRST_CHECK:.0f}%)",
          flush=True)
    if success < compare.FIRST_CHECK:
        sys.exit("The rewritten learner is worse than before. Find the cause before going on.")


def choose_method() -> dict:
    screen = Config.RESULTS_DIR / "no_her/screen"
    limits = compare.find_limits(list(compare.list_runs(screen / "normal")["single"].values()))
    return add_choice(limits=limits, **compare.pick_method(screen, limits))


def ranked_singles(choice: dict) -> list[str]:
    """Every tuned single and the untuned one, the closest to the chosen method first."""
    screen = compare.list_runs(Config.RESULTS_DIR / "no_her/screen" / choice["setting"])
    arms = compare.list_runs(Config.RESULTS_DIR / "no_her/challenge" / choice["setting"])
    target = compare.mean_scores(screen[choice["method"]], choice["limits"])
    return compare.rank_singles(arms | {"single": screen["single"]}, target, choice["limits"])


def choose_crosses(choice: dict) -> dict:
    """The best discount with the best weight, and one more attempt."""
    discounts, weights = challenge_arms(choice["setting"])
    order = {name: k for k, name in enumerate(ranked_singles(choice))}
    discount = min(discounts, key=lambda arm: order[arm.name])
    first, second = sorted(weights, key=lambda arm: order[arm.name])[:2]
    crosses = [Arm("single_cross_1", "single", discount.changes + first.changes)]
    if choice["method"] == "mc_norm":
        runs = tuple(f"no_her/screen/{choice['setting']}/mc_norm_s{s}" for s in SCREEN_SEEDS)
        crosses.append(Arm("single_replay", "single", (), runs))
    else:
        crosses.append(Arm("single_cross_2", "single", discount.changes + second.changes))
    return add_choice(crosses=[{"name": a.name, "changes": a.changes, "replay": a.replay}
                               for a in crosses])


def cross_arms(choice: dict) -> list[Arm]:
    return [Arm(c["name"], "single", tuple(c["changes"]), tuple(c["replay"]))
            for c in choice["crosses"]]


def choose_tuned(choice: dict) -> dict:
    best = ranked_singles(choice)[0]
    discounts, weights = challenge_arms(choice["setting"])
    arms = {arm.name: arm for arm in (*discounts, *weights, *cross_arms(choice),
                                      Arm("single", "single"))}
    return add_choice(tuned={"name": best, "changes": arms[best].changes,
                             "replay": arms[best].replay})


# ── Running ──────────────────────────────────────────────────────────────────
def run_jobs(jobs: list[Job]) -> None:
    """One at a time: the GPU is full with one, so more at once would not finish sooner."""
    failed = []
    for k, job in enumerate(jobs):
        if (job.path / "final.pt").exists():
            continue
        print(f"RUN {k + 1}/{len(jobs)} {job.run}", flush=True)
        log = Config.RESULTS_DIR / "logs" / f"{job.run.replace('/', '_')}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as out:
            code = subprocess.run([sys.executable, "-u", "-m", "src.learn.train", *job.command()],
                                  stdout=out, stderr=subprocess.STDOUT, check=False).returncode
        if code:
            failed.append(job.run)
            print(f"FAILED {job.run}, see {log}", flush=True)
    if failed:
        sys.exit(f"{len(failed)} runs failed: {failed}")


def known_jobs(phase: str, seeds: int) -> Iterator[Job]:
    """The runs that are decided so far."""
    choice = read_choice()
    if phase == "follow_up":
        yield from hindsight_jobs(choice, [Arm(method, method) for method in HER_FIRST])
        yield from seed_jobs(choice)
        return
    if phase == "effort":
        yield from effort_jobs(choice)
        if effort_path().exists() and (times := decide_effort(choice)):
            yield from main_seeds(choice, [effort_arm(choice, choice["method"], times)])
        return
    if phase == "no_her":
        yield from screen_jobs()
        if "method" in choice:
            yield from challenge_jobs(choice, sum(challenge_arms(choice["setting"]), []))
        if "crosses" in choice:
            yield from challenge_jobs(choice, cross_arms(choice))
    if "tuned" in choice:
        yield from confirm_jobs(choice, phase, seeds)


def run_phase(phase: str, seeds: int = CONFIRM_SEEDS) -> None:
    if phase == "no_her":
        jobs = screen_jobs()
        run_jobs(jobs[:len(SCREEN_SEEDS)])
        first_check()
        run_jobs(jobs)
        choice = read_choice()
        choice = choice if "method" in choice else choose_method()
        run_jobs(challenge_jobs(choice, sum(challenge_arms(choice["setting"]), [])))
        choice = choice if "crosses" in choice else choose_crosses(choice)
        run_jobs(challenge_jobs(choice, cross_arms(choice)))
        choice = choice if "tuned" in choice else choose_tuned(choice)
    choice = read_choice()
    if "tuned" not in choice:
        sys.exit("finish the phase without hindsight first")
    run_jobs(confirm_jobs(choice, phase, seeds))
    verdict = compare.judge(Config.RESULTS_DIR / phase / "confirm", choice)
    (Config.RESULTS_DIR / phase / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(f"VERDICT (provisional, {verdict['seeds']} seeds)", verdict["conclusion"], flush=True)
    print("SEEDS DISAGREE ON", verdict["seeds_disagree_on"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("no_her", "her", "follow_up", "effort"))
    parser.add_argument("--seeds", type=int, default=CONFIRM_SEEDS,
                        help="seeds of each method in the confirmation")
    parser.add_argument("--list", action="store_true", help="print the runs and stop")
    args = parser.parse_args()
    if args.phase in ("follow_up", "effort") and not args.list:
        if args.phase == "follow_up":
            run_follow_up()
        else:
            run_effort()
        return
    if args.list:
        for job in known_jobs(args.phase, args.seeds):
            print("done" if (job.path / "final.pt").exists() else "open", *job.command())
        return
    run_phase(args.phase, args.seeds)


if __name__ == "__main__":
    main()
