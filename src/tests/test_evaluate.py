"""Choice of the flight that evaluate.py draws."""

from src.tests.evaluate import random_route


def test_random_route_is_repeatable_and_new_at_each_checkpoint():
    updates = range(0, 5001, 250)
    picks = [random_route(update, 160) for update in updates]
    assert picks == [random_route(update, 160) for update in updates]
    assert all(0 <= pick < 160 for pick in picks) and len(set(picks)) == len(picks)
