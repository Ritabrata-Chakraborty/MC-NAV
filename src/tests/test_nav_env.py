"""Check episodes: outcomes, resets and time limits. Flies without Isaac."""

import copy
from dataclasses import replace

import pytest
import torch

import config as Config
from src.env.cube_world import CubeWorld
from src.env.nav_env import MOTION_KEYS, OUTCOMES, TIMEOUT, NavEnv
from src.maps.config import MapConfig
from src.maps.generate import generate_map
from src.tests.free_drones import FreeDrones

TASK = replace(Config.TaskConfig(), num_rays=800)
HOVER = torch.full((1, 4), 0.5)


@pytest.fixture(scope="module")
def maps():
    room = MapConfig(size_m=(20.0, 20.0, 20.0), density=0.01, num_points=12)
    return [generate_map(room, seed) for seed in (0, 1)]


def make_env(maps, count: int, task: Config.TaskConfig = TASK, seed: int = 0) -> NavEnv:
    env = NavEnv(CubeWorld(maps, count, "cpu"), FreeDrones(count, "cpu"), task, seed)
    env.reset(env.ids)
    return env


def begin_at(env: NavEnv, start: list, goal: list) -> None:
    one = torch.zeros(1, dtype=torch.long)
    env.begin(one, one, torch.tensor([start]), torch.tensor([goal]), torch.zeros(1))


def make_empty_env(maps) -> NavEnv:
    """One drone in a room whose blocks are all far away."""
    env = make_env(copy.deepcopy(maps), 1)
    env.world.static_center[:] = 1e6
    env.world.blocks["path_start"][:] = env.world.blocks["path_end"][:] = 1e6
    return env


@pytest.mark.parametrize("start", [[0.0, 0.0, 0.05], [0.0, 0.0, 19.95], [9.8, 0.0, 10.0]])
def test_touching_the_room_counts_before_the_goal(maps, start):
    env = make_empty_env(maps)
    begin_at(env, start, start)
    step = env.step(HOVER)
    assert step.terminated.item() and len(step.done_ids) == 1
    assert OUTCOMES[int(env.episodes[0][0, 0])] == "hit_room"


@pytest.mark.parametrize("kind", ["static", "moving"])
def test_collisions_name_what_was_hit(maps, kind):
    env = make_empty_env(maps)
    center = torch.tensor([1.0, 0.0, 10.0])
    if kind == "static":
        env.world.static_center[0, 0], env.world.static_half[0, 0] = center, 0.8
    else:
        blocks = env.world.blocks
        blocks["path_start"][0, 0] = blocks["path_end"][0, 0] = center
        blocks["size_min"][0, 0] = blocks["size_max"][0, 0] = 1.6
    begin_at(env, [0.0, 0.0, 10.0], [9.0, 0.0, 10.0])
    env.step(HOVER)
    assert OUTCOMES[int(env.episodes[0][0, 0])] == f"hit_{kind}"


def test_time_limit_is_not_a_failure(maps):
    env = make_env(maps, 1, replace(TASK, max_steps=3))
    begin_at(env, maps[0].points[0].tolist(), maps[0].points[1].tolist())
    steps = [env.step(HOVER) for _ in range(3)]
    assert not any(s.terminated.item() for s in steps) and len(steps[-1].done_ids) == 1
    assert env.episodes[0][0, 0] == TIMEOUT and env.steps.item() == 0


@pytest.mark.parametrize("goal,expected", [([9., 0., 10.], "timeout"),
                                          ([0.3, 0., 10.], "success"),
                                          ([0., 0., 0.05], "hit_room")])
def test_agile_deadline_is_terminal_and_preserves_event_precedence(maps, goal, expected):
    task = replace(Config.TASK_PRESETS["agile"], max_steps=1, num_rays=800)
    env = make_env(maps, 1, task)
    env.world.static_center[:] = 1e6
    env.world.blocks["path_start"][:] = env.world.blocks["path_end"][:] = 1e6
    start = [0., 0., 0.05 if expected == "hit_room" else 10.]
    begin_at(env, start, goal)
    assert env.observe(env.ids)["state"][0, -1].item() == 1
    step = env.step(HOVER)
    assert step.terminated.item() and step.done_ids.tolist() == [0]
    assert OUTCOMES[int(env.episodes[0][0, 0])] == expected
    assert step.final_obs["state"][0, -1].item() == 0
    assert step.obs["state"][0, -1].item() == 1


def test_ending_one_episode_leaves_the_others_alone(maps):
    env, other = make_env(maps, 4), make_env(maps, 4)
    env.steps[2] = TASK.max_steps
    action = torch.rand(4, 4, generator=torch.Generator().manual_seed(0))
    a, b = env.step(action), other.step(action)
    assert a.done_ids.tolist() == [2] and not len(b.done_ids)
    keep = torch.tensor([0, 1, 3])
    for key in a.obs:
        torch.testing.assert_close(a.obs[key][keep], b.obs[key][keep], atol=1e-5, rtol=0)
        torch.testing.assert_close(a.final_obs[key][0], b.obs[key][2], atol=1e-5, rtol=0)
        assert not torch.equal(a.obs[key][2], b.obs[key][2])


def test_resuming_a_legacy_flight_omits_partial_motion_metrics(maps):
    env = make_empty_env(maps)
    begin_at(env, [0., 0., 10.], [9., 0., 10.])
    env.advance(HOVER)
    saved = copy.deepcopy(env.state_dict())
    for key in (*MOTION_KEYS, "jerk_sq_sum", "motion_steps"):
        del saved["tensors"][key]
    env.load_state_dict(saved)
    env.advance(HOVER)
    assert all(torch.isnan(getattr(env, key)).item() for key in MOTION_KEYS)
    begin_at(env, [0., 0., 10.], [9., 0., 10.])
    env.advance(HOVER)
    assert all(torch.isfinite(getattr(env, key)).item() for key in MOTION_KEYS)
