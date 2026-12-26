"""Print the progress and newest results of every run in results/. Needs no packages."""

import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECENT = 10  # log rows (100 updates) in each training mean
SPARSE = 3  # the sparsest densities get their own held-out numbers


def mean(rows: list[dict], key: str) -> float:
    values = [row[key] for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else float("nan")


def describe_flights(flights: list[dict]) -> str:
    """Arrivals, crashes and timeouts as shares of the flights."""
    count = max(len(flights), 1)
    arrived = sum(f["outcome"] == "success" for f in flights)
    crashed = sum(f["outcome"].startswith("hit_") for f in flights)
    return (f"{arrived / count:.0%} arrived, {crashed / count:.0%} crashed, "
            f"{(len(flights) - arrived - crashed) / count:.0%} timed out")


def show(run: Path) -> None:
    """Print training progress and one line per held-out evaluation at a multiple of 500."""
    settings = json.loads((run / "run.json").read_text())["ppo"]
    log = run / "log.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    print(f"\nRUN  {run.relative_to(ROOT)}, learning rate {settings['learning_rate']:g}")
    if rows:
        recent, done = rows[-RECENT:], rows[-1]["update"]
        pace = mean(recent, "s_per_update")
        left = timedelta(seconds=(settings["updates"] - done) * pace)
        print(f"  update {done} of {settings['updates']}, {pace:.2f} s each, "
              f"{left.total_seconds() / 3600:.1f} h left if it keeps running, "
              f"done about {datetime.now() + left:%a %H:%M}")
        print(f"  training: {mean(recent, 'success'):.1%} arrived, "
              f"{mean(recent, 'collision'):.1%} crashed, {mean(recent, 'timeout'):.1%} timed out, "
              f"closest {mean(recent, 'episode_closest_goal_m'):.1f} m, "
              f"KL {mean(recent, 'kl'):.3f}, clipped {mean(recent, 'clip_fraction'):.0%}")
        if any(row.get("episode_jerk_rms_mps3") is not None for row in recent):
            print(f"  motion: RMS jerk {mean(recent, 'episode_jerk_rms_mps3'):.1f} m/s³, "
                  f"near surfaces {mean(recent, 'episode_near_surface_s'):.2f} s, "
                  f"low speed in open space {mean(recent, 'episode_open_low_speed_s'):.2f} s")
    evals = [json.loads(path.read_text()) for path in sorted(run.glob("eval/dev/*.json"))]
    for result in evals:
        if result["update"] % 500 == 0 or result is evals[-1]:
            sparse = [f for f in result["flights"] if f["level"] < SPARSE]
            print(f"  held-out at {result['update']}: {describe_flights(result['flights'])}; "
                  f"sparse maps: {describe_flights(sparse)}")


if __name__ == "__main__":
    for path in sorted((ROOT / "results").glob("**/run.json")):
        show(path.parent)
