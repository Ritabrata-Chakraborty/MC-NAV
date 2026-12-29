"""Observation, command, episodes and reward, on the CPU."""

import copy
from dataclasses import replace

import pytest
import torch

import config as Config
from src.env import observation as obs_lib
from src.env.cube_world import CubeWorld
from src.env.hummingbird import HOVER_FRACTION
from src.env.nav_env import FLYING, GOAL, HIT, TIMEOUT, NavEnv, flight_table
from src.env.rotation import quat_to_matrix
from src.maps.config import MapConfig
from src.maps.generate import generate_map

TASK = Config.TaskConfig()


@pytest.fixture(scope="module")
def room():
    return generate_map(MapConfig(density=0.004), 0)


def make_env(room, count: int = 4, task: Config.TaskConfig = TASK) -> NavEnv:
    env = NavEnv(CubeWorld([room], count, "cpu"), task, 0)
    env.reset(env.ids)
    env.observe()
    return env


def random_quat(count: int) -> torch.Tensor:
    q = torch.randn(count, 4, generator=torch.Generator().manual_seed(0))
    return q / q.norm(dim=1, keepdim=True)


def test_route_frame_is_a_rotation_along_the_route():
    direction = torch.tensor([[3.0, 1, 2], [0, 0, 5], [0, 0, -5], [1, 0, 0]])
    frame = obs_lib.route_frame(direction)
    assert torch.allclose(frame @ frame.mT, torch.eye(3).expand(4, 3, 3), atol=1e-5)
    assert torch.allclose(torch.linalg.det(frame), torch.ones(4), atol=1e-5)
    ahead = torch.einsum("nij,nj->ni", frame, direction)
    assert torch.allclose(ahead[:, 0], direction.norm(dim=1)) and ahead[:, 1:].abs().max() < 1e-5
    assert (frame[[0, 3], 2, 2] > 0).all()


def test_rays_look_forward_in_the_middle_of_the_image():
    rays = obs_lib.grid_rays(TASK, "cpu").view(*TASK.ray_grid, 3)
    v, h = TASK.ray_grid
    assert torch.allclose(rays.norm(dim=-1), torch.ones(v, h))
    assert rays[v // 2 - 1:v // 2 + 1, h // 2 - 1:h // 2 + 1, 0].min() > 0.99
    assert rays[-1, :, 2].min() > 0.99


def test_command_turns_the_thrust_axis_the_same_way_for_every_yaw():
    count = 64
    rot, spin = quat_to_matrix(random_quat(count)), torch.tensor([[0.0, 0.1, 0.2, -0.1]])
    frame = obs_lib.route_frame(torch.randn(count, 3))
    command = obs_lib.make_command(TASK, spin.expand(count, 4), frame, rot)
    assert torch.allclose(command[:, 0], torch.full((count,), HOVER_FRACTION))
    wanted = torch.einsum("nji,nj->ni", frame, spin.expand(count, 4)[:, 1:]) * 10
    axis = rot[:, :, 2]
    got = torch.einsum("nij,nj->ni", rot, command[:, 1:])
    turns = [torch.linalg.cross(rate, axis) for rate in (got, wanted)]
    assert torch.allclose(*turns, atol=1e-5)
    extremes = obs_lib.make_command(TASK, torch.tensor([[-1.0, 1, 1, 1], [1, -1, -1, -1]]),
                                    frame[:2], rot[:2])
    assert torch.allclose(extremes[:, 0], torch.tensor([0.0, 1.0]), atol=1e-6)
    assert (extremes[:, 1:].abs() <= torch.tensor(TASK.max_rates_rps) + 1e-5).all()


def test_pooling_keeps_the_nearest_and_farthest_return():
    distance = torch.full((1, TASK.ray_grid[0] * TASK.ray_grid[1]), torch.inf)
    distance[0, 0] = 2.0
    near, far = obs_lib.pool_scan(TASK, distance)
    assert near[0, 0, 0] == 2 and far[0, 0, 0] == TASK.sense_range_m
    assert (near.flatten()[1:] == TASK.sense_range_m).all()


def test_hovering_neither_falls_nor_ends(room):
    env = make_env(room)
    start = env.drones.state[0].clone()
    for _ in range(25):
        reward, outcome = env.advance(torch.zeros(4, 4))
        obs = env.observe()
    assert (outcome == FLYING).all()
    assert (env.drones.state[0] - start).norm(dim=1).max() < 0.05
    assert reward[:, 0].abs().max() < 1e-3
    assert obs["state"].shape == (4, obs_lib.STATE_DIM) and obs["state"].abs().max() < 3
    assert obs["grid"].shape == (4, obs_lib.GRID_CHANNELS, 18, 36)
    assert 0 <= obs["grid"].min() and obs["grid"].max() <= 1


def test_arrival_contact_and_deadline_end_the_episode_and_pay_once(room):
    env = make_env(room)
    pos = env.drones.state[0].clone()
    env.goal[0], env.goal_m[0] = pos[0] + 0.1, 0.17
    moved = pos.clone()
    moved[1] = torch.tensor([0.0, 0.0, 0.01])  # through the floor
    env.drones.state = (moved, *env.drones.state[1:])
    env.steps[2] = TASK.max_steps - 1
    step = env.step(torch.zeros(4, 4))
    assert step.outcome[0] == GOAL and step.outcome[1] >= HIT and step.outcome[2] == TIMEOUT
    assert step.done.tolist() == [True, True, True, False]
    assert step.reward[0, 0] > TASK.goal_reward - 1 and step.reward[1, 1] <= -TASK.hit_cost
    assert env.steps.tolist() == [0, 0, 0, 1] and len(env.finished[0]) == 3
    assert (env.scans[0] == env.scans[0, :1]).all()  # no scan left from the last episode


def test_progress_sums_to_the_distance_flown(room):
    env = make_env(room)
    before, total = env.goal_m.clone(), torch.zeros(4)
    for _ in range(20):
        reward, _ = env.advance(torch.tensor([[0.3, 0.05, 0.05, 0.0]]).expand(4, 4))
        total += reward[:, 0]
    assert torch.allclose(total, TASK.progress * (before - env.goal_m), atol=1e-3)


def test_reward_pays_no_extra_speed_and_weights_scale_their_channel(room):
    env = make_env(room, 2)
    env.goal_m[:] = 10.0
    flying, action = torch.full((2,), FLYING), torch.ones(2, 4)
    change, gap = torch.ones(2), torch.tensor([0.3, 5.0])
    goal_m = torch.tensor([9.8, 9.95])  # 10 and 2.5 m/s
    plain = env._reward(goal_m, gap, flying, action, change)
    assert torch.allclose(plain[:, 0], torch.tensor([0.12, 0.05]), atol=1e-5)
    assert plain[0, 1] < 0 and plain[1, 1] == 0
    assert torch.allclose(plain[:, 2], torch.full((2,), -(0.1 + 3 * 0.01)))
    env.task = replace(TASK, safety_weight=2.0, effort_weight=3.0)
    weighted = env._reward(goal_m, gap, flying, action, change)
    assert torch.allclose(weighted, plain * torch.tensor([1.0, 2.0, 3.0]))


def test_flight_measures(room):
    env = make_env(room, 2)
    env.frame[:] = torch.eye(3)
    zero, identity = torch.zeros(2, 3), torch.eye(3).expand(2, 3, 3)
    tilted = identity.clone()
    angle = torch.tensor(0.5)
    tilted[1] = torch.tensor([[angle.cos(), 0, angle.sin()], [0, 1, 0],
                              [-angle.sin(), 0, angle.cos()]])  # leans along the route
    for acc in (1.0, 2.0):  # the first step has no jerk, because there is nothing before it
        now = torch.full((2, 3), acc)
        env._measure(zero, zero, tilted, torch.ones(2), torch.ones(2), now, torch.zeros(2))
        env.acc = now
    ended = torch.stack([torch.ones(2), torch.zeros(2), *env.metrics.values()], 1)
    flights = flight_table(ended, TASK.dt_s)
    assert flights["jerk_rms_mps3"][0] == pytest.approx((3**0.5 / 0.02) / 2**0.5, rel=1e-4)
    assert flights["max_pitch_deg"][1] == pytest.approx(28.65, abs=0.05)
    assert flights["max_roll_deg"][1] == pytest.approx(0, abs=0.05)
    assert flights["max_tilt_deg"][1] == pytest.approx(28.65, abs=0.05)


def test_roll_and_pitch_never_exceed_the_tilt_of_an_upright_drone(room):
    env = make_env(room, 64)
    rot = quat_to_matrix(random_quat(64))
    still = torch.zeros(64, 3)
    env._measure(still, still, rot, torch.ones(64), torch.ones(64), still, torch.zeros(64))
    tilt, roll, pitch = (env.metrics[f"max_{k}_deg"] for k in ("tilt", "roll", "pitch"))
    is_upright = tilt < 90
    assert 10 < is_upright.sum() < 60 and max(roll.max(), pitch.max()) <= 90
    assert (torch.maximum(roll, pitch)[is_upright] <= tilt[is_upright] + 0.01).all()


def test_training_starts_with_a_full_lidar_history(room):
    env = NavEnv(CubeWorld([room], 16, "cpu"), TASK, 0)
    obs = env.start()
    assert env.steps.max() > 0 and torch.equal(obs["grid"][:, 0], obs["grid"][:, 2])


def test_a_saved_environment_continues_the_same_way(room):
    env = NavEnv(CubeWorld([room], 6, "cpu"), TASK, 0)
    env.start()
    for _ in range(3):
        env.step(torch.full((6, 4), 0.1))
    saved = copy.deepcopy(env.state_dict())
    other = NavEnv(CubeWorld([room], 6, "cpu"), TASK, 5)
    other.load_state_dict(saved)
    for action in (-1.0, 0.3, -1.0, 1.0):
        a, b = (e.step(torch.full((6, 4), action)) for e in (env, other))
        assert torch.equal(a.reward, b.reward) and torch.equal(a.obs["grid"], b.obs["grid"])
        assert torch.equal(a.obs["state"], b.obs["state"])
