"""Choice of the flight to draw and aggregation of flight diagnostics."""

from src.draw.plot import score
from src.tests.evaluate import random_route


def test_random_route_is_repeatable_and_new_at_each_checkpoint():
    updates = range(0, 5001, 250)
    picks = [random_route(update, 160) for update in updates]
    assert picks == [random_route(update, 160) for update in updates]
    assert all(0 <= pick < 160 for pick in picks) and len(set(picks)) == len(picks)


def test_motion_plots_scope_metrics_to_the_right_flights():
    flights = [
        {"outcome": "success", "time_s": 6.0, "climb_m": -7.0, "jerk_rms_mps3": 10.,
         "powered_dive_s": 0.2},
        {"outcome": "success", "time_s": 11.0, "climb_m": -9.0},  # legacy record
        {"outcome": "hit_room", "time_s": 1.5, "climb_m": -8.0, "jerk_rms_mps3": 2.,
         "powered_dive_s": 0.8},
        {"outcome": "timeout", "time_s": 20.0, "climb_m": 1.0, "straight_m": 16.,
         "closest_goal_m": 15.5},
    ]
    assert score(flights, "arrival_jerk_rms_mps3") == 10.
    assert score(flights[1:], "arrival_jerk_rms_mps3") is None
    assert score(flights, "descent_powered_dive_share") == 1.
    assert score(flights, "early_collision") == score(flights, "quick_arrival") == 0.25
    assert score(flights, "timeout_progress_m") == 0.5
