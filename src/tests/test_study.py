"""Decision rules, the queue's choices and the plots, on invented results."""

import json

import numpy as np
import pytest

import config as Config
from src.draw import plot
from src.env.nav_env import GOAL, METRICS, OUTCOMES, flight_table
from src.learn.train import parse_args
from src.study import compare, stages

ROUTES = 200
LIMITS = {"jerk_rms_mps3": 60.0, "route_speed_mps": 5.0}


def write_run(job: stages.Job, success: float, jerk: float = 60.0, speed: float = 5.0) -> None:
    """A finished run with these mean results. All runs share their noise over the routes."""
    rng = np.random.default_rng(0)
    won = np.arange(ROUTES) < round(ROUTES * success / 100)
    keys = ("path_m", "straight_m", "top_speed_mps", "clearance_m", "closest_goal_m",
            "max_tilt_deg", "max_roll_deg", "max_pitch_deg", "speed_mps", "acc_mps2", "throttle",
            "change_rms", "tilt_over_60_share")
    flights = {key: [1.0] * ROUTES for key in keys} | {
        "level": (np.arange(ROUTES) % 10).tolist(), "outcome": np.where(won, 1, 2).tolist(),
        "jerk_rms_mps3": (jerk + rng.normal(0, 5, ROUTES)).tolist(),
        "route_speed_mps": (speed + rng.normal(0, 0.3, ROUTES)).tolist()}
    (job.path / "dev").mkdir(parents=True)
    (job.path / "run.json").write_text(json.dumps({"updates": job.updates}))
    (job.path / "final.pt").touch()
    for update in (job.updates // 2, job.updates):
        (job.path / "dev" / f"{update:05d}.json").write_text(json.dumps(flights))
    log = {"update": 10, "kl": 0.01, "critic_loss/total": 0.1, "value/sum": 1.0, "weight/goal": 1.0,
           "reward/goal": 0.1, "reward/safety": 0.0, "reward/effort": 0.0}
    (job.path / "log.jsonl").write_text(json.dumps(log) + "\n" + '{"update": 20, "kl"')


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "RESULTS_DIR", tmp_path)
    return tmp_path


def test_outcome_code_matches_the_environment():
    assert compare.SUCCESS == GOAL and OUTCOMES[2:] == ("hit_static", "hit_moving", "hit_room")
    assert set(plot.HIT_NAMES) == {2, 3, 4} and "straight_m" in METRICS


def test_figures_use_quantities_that_an_evaluation_saves():
    import torch
    table = flight_table(torch.ones(1, len(METRICS) + 2), 0.02)
    needed = {"jerk_rms_mps3", "route_speed_mps", "speed_mps", "acc_mps2", "throttle", "change_rms",
              "max_tilt_deg", "max_roll_deg", "max_pitch_deg", "closest_goal_m", "outcome"}
    assert needed <= table.keys()


def test_measures_count_every_flight():
    flights = {"outcome": np.array([1, 1, 1, 2]), "jerk_rms_mps3": np.array([50, 70, 50, 10]),
               "route_speed_mps": np.array([6, 6, 4, 9])}
    assert compare.score(flights, LIMITS) == {"success": 75.0, "smooth": 50.0, "fast": 50.0}


def test_motion_gain_does_not_count_when_success_drops():
    base = {"success": 90.0, "smooth": 40.0, "fast": 40.0}
    assert compare.best_gain({"success": 89.0, "smooth": 55.0, "fast": 40.0}, base) == (5, "smooth")
    gain, measure = compare.best_gain({"success": 80.0, "smooth": 55.0, "fast": 40.0}, base)
    assert (gain, measure) == (-5, "success")


def gap(success: tuple, smooth: tuple = (1, -1), fast: tuple = (1, -1)) -> dict:
    return {key: dict(enumerate(row))
            for key, row in zip(compare.MARGINS, (success, smooth, fast))}


def test_verdicts():
    better, equal, vague = gap((3, 5)), gap((1, -1)), gap((-3, 8))
    assert compare.wins(better) == ["success"] and not compare.wins(vague)
    assert not compare.wins(gap((1.5, 1.5)))  # both seeds agree, but it is too small to matter
    assert not compare.wins(gap((1, -3), smooth=(9, 11)))  # one seed loses too much success
    assert compare.wins(gap((1, -1), smooth=(9, 11))) == ["smooth"]
    assert compare.disagreements(vague) == ["success"] and not compare.disagreements(better)
    assert "own right" in compare.conclude(better, better, better)
    assert "more networks" in compare.conclude(better, better, equal)
    assert "same" in compare.conclude(better, equal, better)
    assert "no useful gain" in compare.conclude(equal, equal, equal)
    for gaps in ((vague, equal, equal), (better, vague, better), (better, better, vague)):
        assert "Not clear" in compare.conclude(*gaps)
    smoother = gap((1, -1), smooth=(9, 11))
    assert "Not clear" in compare.conclude(better, better, smoother)  # not on the same measure


def test_gaps_pair_the_seeds(results):
    for arm in ("x", "y"):
        for seed in range(3 if arm == "x" else 2):
            write_run(stages.Job("a", "normal", stages.Arm(arm, "single"), seed, 400),
                      80 + 5 * seed + (4 if arm == "x" else 0))
    arms = compare.list_runs(results / "a/normal")
    assert compare.seed_gaps(arms["x"], arms["y"], LIMITS)["success"] == {0: 4.0, 1: 4.0}


@pytest.mark.parametrize("winner", ["mc_sum", "mc_norm"])
def test_the_queue_goes_through_every_stage(results, monkeypatch, winner):
    started = []

    def fake_training(jobs):
        for job in jobs:
            if (job.path / "final.pt").exists():
                continue
            started.append(job)
            parse_args(job.command())  # every command has to be valid
            is_best = job.setting == "smooth" and job.arm.method == winner
            tuning = {"single_gamma_0.99": 57, "single_effort_double": 56, "single_cross_1": 52.2,
                      "single_tuned": 52.2, "total_3": 52.2}
            jerk = 52 if is_best else tuning.get(job.arm.name, 60)
            write_run(job, 90 + job.seed % 3, jerk)
    monkeypatch.setattr(stages, "run_jobs", fake_training)
    stages.run_phase("no_her")
    choice = stages.read_choice()
    assert (choice["method"], choice["setting"], choice["measure"]) == (winner, "smooth", "smooth")
    assert choice["tuned"] == {"name": "single_cross_1", "replay": [],
                               "changes": ["ppo.gamma=0.99", "task.effort_weight=6.0"]}
    assert choice["crosses"][1]["name"] == {"mc_sum": "single_cross_2",
                                            "mc_norm": "single_replay"}[winner]
    count = {"mc_sum": 30 + 16 + 8, "mc_norm": 30 + 16 + 10}[winner]
    assert len(started) == count == len(list(stages.known_jobs("no_her", 2)))
    verdict = json.loads((results / "no_her/verdict.json").read_text())
    assert "tuned single critic does the same" in verdict["conclusion"]

    stages.run_phase("no_her")  # nothing is left, and no choice changes
    assert len(started) == count and stages.read_choice() == choice
    stages.run_phase("no_her", 3)  # a third seed adds only confirmation runs
    assert {(job.folder, job.seed) for job in started[count:]} == {("no_her/confirm", 102)}
    assert stages.read_choice() == choice
    count = len(started)
    stages.run_phase("her")
    assert all(job.is_hindsight for job in started[count:])
    if winner == "mc_norm":
        return  # one drawing is enough
    plot.main()
    folders = {path.name for path in (results / "no_her/plots").iterdir()}
    assert folders == {"all_seeds", "seed_0", "seed_1", "seed_100", "seed_101", "seed_102"}
    names = {path.name for path in (results / "no_her/plots/all_seeds").iterdir()}
    drawing = results / "no_her/plots/all_seeds/confirm_smooth_outcome.png"
    before = drawing.stat().st_mtime_ns
    plot.main()  # nothing is new, so nothing is drawn
    assert drawing.stat().st_mtime_ns == before
    kinds = ("outcome", "motion", "critics", "training", "final", "tradeoff")
    assert {f"confirm_smooth_{kind}.png" for kind in kinds} <= names and len(names) == 24


def test_the_queue_stops_if_the_learner_got_worse(results, monkeypatch):
    monkeypatch.setattr(stages, "run_jobs", lambda jobs: [
        write_run(job, 70) for job in jobs if not job.path.exists()])
    with pytest.raises(SystemExit, match="worse"):
        stages.run_phase("no_her")
    assert len(list((results / "no_her/screen").glob("*/*"))) == 2


def test_untuned_single_is_not_run_twice():
    choice = {"method": "mc_sum", "setting": "fast",
              "tuned": {"name": "single", "changes": [], "replay": []}}
    names = {job.arm.name for job in stages.confirm_jobs(choice, "no_her", 2)}
    assert names == {"single", "mc_sum", "total_3"}


def her_gaps(results, on, off):
    """judge_hindsight for success given as {seed: (early, final)} with and without HER."""
    for name, table in (("on", on), ("off", off)):
        for seed, (early, final) in table.items():
            folder = results / name / f"x_s{seed}" / "dev"
            folder.mkdir(parents=True)
            for update in (*compare.EARLY_UPDATES, compare.FINAL_UPDATE):
                won = round(ROUTES * (final if update == compare.FINAL_UPDATE else early) / 100)
                outcome = [1] * won + [2] * (ROUTES - won)
                (folder / f"{update:05d}.json").write_text(json.dumps({"outcome": outcome}))
    runs = [{seed: results / name / f"x_s{seed}" for seed in on} for name in ("off", "on")]
    return compare.judge_hindsight(*runs)


@pytest.mark.parametrize("on, is_faster", [
    ({100: (64, 90), 101: (62, 88)}, True), ({100: (70, 90), 101: (59, 90)}, False),
    ({100: (62, 90), 101: (62, 90)}, False), ({100: (70, 87), 101: (70, 95)}, False)])
def test_hindsight_rule(tmp_path, on, is_faster):
    result = her_gaps(tmp_path, on, {100: (60, 90), 101: (60, 90)})
    assert result["is_faster"] is is_faster


@pytest.mark.parametrize("helps", [True, False])
def test_follow_up_order(results, monkeypatch, helps):
    choice = {"method": "mc_gamma", "setting": "fast", "limits": LIMITS, "tuned": {
        "name": "single_cross_1", "changes": ["ppo.gamma=0.9975"], "replay": []}}
    (results / "no_her").mkdir()
    stages.choice_path().write_text(json.dumps(choice))
    started = []

    def fake_training(jobs):
        for job in jobs:
            parse_args(job.command())
            started.append(job)
            write_run(job, 80 + 5 * (job.is_hindsight and helps))
            flights = (job.path / "dev" / f"{job.updates:05d}.json").read_text()
            for update in compare.EARLY_UPDATES:
                (job.path / "dev" / f"{update:05d}.json").write_text(flights)
    monkeypatch.setattr(stages, "run_jobs", fake_training)
    fake_training(stages.confirm_jobs(choice, "no_her", 2))
    started.clear()
    stages.run_follow_up()
    her = [job for job in started if job.is_hindsight]
    assert [(job.arm.name, job.seed) for job in her[:4]] == [
        ("mc_sum", 100), ("mc_gamma", 100), ("mc_sum", 101), ("mc_gamma", 101)]
    assert len(her) == (8 if helps else 4) and started[:len(her)] == her
    rest = [(job.setting, job.seed) for job in started[len(her):]]
    assert rest == [("fast", 102)] * 4 + [(setting, seed) for setting in ("smooth", "normal")
                                          for seed in (100, 101, 102) for _ in range(3)]
    assert {job.updates for job in started} == {800}
    plot.main()
    assert (results / "her/plots/speed_fast.png").exists()


@pytest.mark.parametrize("jerks, train_with", [
    ({3: 60, 4: 60}, None), ({3: 60, 4: 50}, 4), ({3: 45, 4: 60}, 3)])
def test_effort_runs(results, monkeypatch, jerks, train_with):
    """mc_gamma flies with jerk 52: it beats 60, matches 50 and loses to 45."""
    choice = {"method": "mc_gamma", "setting": "fast", "limits": LIMITS, "tuned": {
        "name": "single_cross_1", "replay": [],
        "changes": ["ppo.gamma=0.9975", "task.effort_weight=2.0"]}}
    (results / "no_her").mkdir()
    stages.choice_path().write_text(json.dumps(choice))
    started = []

    def fake_training(jobs):
        for job in jobs:
            if (job.path / "final.pt").exists():
                continue
            parse_args(job.command())
            started.append(job)
            times = int(job.arm.name[-1]) if "_effort_" in job.arm.name else 0
            write_run(job, 90, jerks[times] if job.arm.method == "single" and times else 52)
    monkeypatch.setattr(stages, "run_jobs", fake_training)
    fake_training([*stages.confirm_jobs(choice, "no_her", 2), *stages.seed_jobs(choice)])
    started.clear()
    stages.run_effort()
    assert [(job.arm.name, job.seed) for job in started[:7]] == [
        *((f"single_effort_{k}", seed) for seed in (100, 101, 102) for k in (3, 4)),
        ("total_3", 102)]
    assert started[0].arm.changes == ("ppo.gamma=0.9975", "task.effort_weight=3.0")
    assert started[6].arm.changes == ("ppo.gamma=0.9975", "task.effort_weight=2.0")
    extra = [(job.arm.name, job.arm.changes, job.seed) for job in started[7:]]
    name, change = f"mc_gamma_effort_{train_with}", f"task.effort_weight={train_with}.0"
    assert extra == [(name, (change,), seed) for seed in (100, 101, 102) if train_with]
    assert {(job.setting, job.updates) for job in started} == {("fast", 800)}
    assert len(list(stages.known_jobs("effort", 2))) == len(started)
    count = len(started)
    stages.run_effort()  # the decision stays and nothing runs again
    assert len(started) == count


def test_a_trade_off_is_not_a_clear_win():
    assert compare.beats(gap((3, 5)))
    assert not compare.beats(gap((0, 0), smooth=(9, 11), fast=(-9, -11)))
    assert not compare.beats(gap((1, -1)))
