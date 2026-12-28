"""The iteration 3 observation, command, episode logic and learner, on the CPU."""

from dataclasses import replace

import pytest
import torch

import config as Config
from src.env import observation as obs_lib
from src.env.cube_world import CubeWorld
from src.env.free_drones import FreeDrones
from src.env.hummingbird import HOVER_FRACTION
from src.env.nav_env import FLYING, GOAL, HIT, TIMEOUT, NavEnv
from src.env.rotation import quat_to_matrix
from src.learn.ppo import PPO, collect, compute_gae
from src.learn.train import Curriculum, override
from src.maps.config import MapConfig
from src.maps.generate import generate_map

TASK = Config.TaskConfig()


@pytest.fixture(scope="module")
def room():
    return generate_map(MapConfig(density=0.004), 0)


def make_env(room, count: int = 4, task: Config.TaskConfig = TASK) -> NavEnv:
    env = NavEnv(CubeWorld([room], count, "cpu"), FreeDrones(count, "cpu"), task, 0)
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
    assert torch.allclose(torch.linalg.cross(got, axis), torch.linalg.cross(wanted, axis), atol=1e-5)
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


def test_fast_approach_and_late_braking_cost_reward(room):
    task = replace(TASK, paid_speed_mps=5.0, closing_cost=1.0)
    env = make_env(room, 2, task)
    env.goal_m[:], env.gap_m[:] = 10.0, torch.tensor([1.1, 5.0])
    flying, still = torch.full((2,), FLYING), torch.zeros(2, 4)
    reward = env._reward(torch.tensor([9.8, 9.95]), torch.tensor([0.9, 4.8]), flying, still,
                         torch.zeros(2))
    assert torch.allclose(reward[:, 0], torch.tensor([0.1, 0.05]), atol=1e-5)
    assert reward[0, 1] < -0.05  # 10 m/s at 0.9 m from a surface, where 4.2 m/s can still stop
    assert reward[1, 1] == pytest.approx(-0.02 * (10 - 96**0.5), abs=1e-3)


def test_gae_stops_at_the_end_of_an_episode():
    reward, value = torch.ones(3, 1, 1), torch.zeros(3, 1, 1)
    done = torch.tensor([[False], [True], [False]])
    advantage, _ = compute_gae(reward, value, torch.full((1, 1), 10.0), done, 0.5, 1.0)
    assert advantage.flatten().tolist() == [1.5, 1.0, 6.0]


@pytest.mark.parametrize("method", Config.METHODS)
def test_update_changes_actor_and_critics(room, method):
    torch.manual_seed(0)
    ppo = replace(Config.PPOConfig(), num_envs=4, rollout_steps=8, minibatches=2, epochs=2)
    env = make_env(room)
    learner = PPO(TASK, Config.METHODS[method], ppo, "cpu")
    old = [p.clone() for p in learner.parameters()]
    rollout, last = collect(env, learner, env.observe())
    stats = learner.update(rollout, last)
    assert all(map(lambda x: x == x, stats.values()))
    assert all((a != b).any() for a, b in zip(old, learner.parameters()))
    assert len(learner.critics) == (3 if method == "mc_sum" else 1)


def test_curriculum_opens_a_level_only_on_success():
    curriculum = Curriculum(list(range(10)), 9, "cpu")
    top = curriculum.top
    rows = torch.zeros(600, 12)
    rows[:, 1] = top
    curriculum.record(rows)
    assert curriculum.top == top
    rows[:, 0] = GOAL
    curriculum.record(rows)
    assert curriculum.top == top + 1 and (curriculum.odds() > 0).sum() == top + 2


def test_override_rejects_unknown_settings():
    assert override("ppo", Config.PPOConfig(), ["ppo.gamma=0.995"]).gamma == 0.995
    with pytest.raises(ValueError):
        override("task", TASK, ["task.nothing=1"])
