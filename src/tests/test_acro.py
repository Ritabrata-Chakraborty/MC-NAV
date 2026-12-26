"""Check body-rate flight: controller, body shape, reward and episodes. Flies without Isaac."""

import copy
from dataclasses import replace

import pytest
import torch

import config as Config
from src.dnav.dnav_paper import Encoder, Observer
from src.dnav.dnav_world import quat_to_matrix
from src.env import acro
from src.env.cube_world import CubeWorld
from src.env.hummingbird import GRAVITY, MASS_KG, MAX_THRUST_N
from src.env.nav_env import FLIGHT_KEYS, GOAL, HIT, OUTCOMES, NavEnv
from src.learn.ppo import PPO, collect
from src.maps.config import MapConfig
from src.maps.generate import generate_map
from src.tests.free_drones import FreeDrones

TASK = replace(Config.TaskConfig(), num_rays=800)
HOVER = torch.full((1, 4), 0.5)


def fly(action: list, seconds: float) -> tuple[FreeDrones, torch.Tensor]:
    """A drone after holding one action, and the up component of its z axis at every step."""
    drones = FreeDrones(1, "cpu")
    drones.configure(TASK)
    drones.place(torch.zeros(1, 3), torch.tensor([[1.0, 0, 0]]), torch.tensor([0]))
    up = []
    for _ in range(round(seconds / TASK.dt_s)):
        drones.step(acro.make_command(TASK, torch.tensor([action])))
        up.append(quat_to_matrix(drones.state[1])[0, 2, 2])
    return drones, torch.stack(up)


# ── Controller ───────────────────────────────────────────────────────────────
def test_the_middle_action_hovers():
    drones, up = fly([0.5] * 4, 2.0)
    assert drones.state[0].norm() < 0.01 and up.min() > 0.9999


def test_full_thrust_climbs_with_all_rotors():
    drones, _ = fly([1.0, 0.5, 0.5, 0.5], 1.0)
    before = drones.state[2][0, 2].item()
    drones.step(acro.make_command(TASK, torch.tensor([[1.0, 0.5, 0.5, 0.5]])))
    climb = (drones.state[2][0, 2].item() - before) / TASK.dt_s
    assert climb == pytest.approx(4 * MAX_THRUST_N / MASS_KG - GRAVITY, rel=0.01)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("thrust", [0.0, 0.5, 1.0])
def test_rates_are_tracked_at_any_thrust(axis, thrust):
    action = [thrust, 0.5, 0.5, 0.5]
    action[1 + axis] = 1.0
    drones, _ = fly(action, 1.5 if axis == 2 else 0.5)  # yaw is weak
    rot = quat_to_matrix(drones.state[1])[0]
    wanted = torch.zeros(3)
    wanted[axis] = TASK.max_rates_rps[axis]
    torch.testing.assert_close(rot.T @ drones.state[3][0], wanted, atol=0.5, rtol=0)


def test_a_roll_command_flips_the_drone_within_a_second():
    _, up = fly([0.5, 1.0, 0.5, 0.5], 1.0)
    upside_down = int(up.argmin())
    assert up[upside_down] < -0.95 and up[upside_down:].max() > 0.95


# ── Body and observation ─────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def maps():
    room = MapConfig(size_m=(20.0, 20.0, 20.0), density=0.01, num_points=12)
    return [generate_map(room, seed) for seed in (0, 1)]


def make_env(maps, count: int, task: Config.TaskConfig = TASK) -> NavEnv:
    env = NavEnv(CubeWorld(maps, count, "cpu"), FreeDrones(count, "cpu"), task, 0)
    env.reset(env.ids)
    return env


def make_empty_env(maps) -> NavEnv:
    env = make_env(copy.deepcopy(maps), 1)
    env.world.static_center[:] = 1e6
    env.world.blocks["path_start"][:] = env.world.blocks["path_end"][:] = 1e6
    return env


def begin_at(env: NavEnv, start: list, goal: list) -> None:
    one = torch.zeros(1, dtype=torch.long)
    env.begin(one, one, torch.tensor([start]), torch.tensor([goal]), torch.zeros(1))


def test_only_a_rolled_drone_fits_through_a_narrow_slot(maps):
    env = make_empty_env(maps)
    env.world.static_center[0, :2] = torch.tensor([[0.0, 1.2, 10.0], [0.0, -1.2, 10.0]])
    env.world.static_half[0, :2] = 1.0  # a slot 0.4 m wide; the drone is 0.54 m wide
    begin_at(env, [0.0, 0.0, 10.0], [9.0, 0.0, 10.0])
    pos, half_turn = torch.tensor([[0.0, 0.0, 10.0]]), 0.5**0.5
    level, rolled = torch.tensor([[1.0, 0, 0, 0]]), torch.tensor([[half_turn, half_turn, 0, 0]])
    boxes = env.world.boxes()
    assert env._clearance(boxes, pos, level).min() < 0
    assert env._clearance(boxes, pos, rolled).min().item() == pytest.approx(0.14, abs=1e-4)


def test_clearance_is_measured_from_the_surface(maps):
    env = make_empty_env(maps)
    level, boxes = torch.tensor([[1.0, 0, 0, 0]]), env.world.boxes()
    gap = env._clearance(boxes, torch.tensor([[0.0, 0.0, 1.0]]), level)
    assert gap[0, 2].item() == pytest.approx(1 - TASK.body_half_height_m, abs=1e-5)
    gap = env._clearance(boxes, torch.tensor([[9.0, 0.0, 10.0]]), level)
    assert gap[0, 2].item() == pytest.approx(1 - TASK.body_radius_m, abs=1e-5)


def test_mean_attitude_ignores_the_sign():
    a, b = torch.tensor([[1.0, 0, 0, 0]]), torch.tensor([[-0.8, -0.6, 0, 0]])
    middle = acro.mean_attitude(a, b)
    torch.testing.assert_close(quat_to_matrix(middle), quat_to_matrix(acro.mean_attitude(a, -b)))
    assert middle[0, 0] > 0.94


def test_policy_sees_every_third_frame(maps):
    world, observer = CubeWorld(maps, 1, "cpu"), Observer(TASK, 1, "cpu")
    ids, frame, start = torch.tensor([0]), torch.eye(3)[None], world.points[0, :1]
    for k in range(7):
        pos = start + torch.tensor([[0.01 * k, 0, 0]])
        observer.observe(world, world.boxes(), pos, frame, ids)
    assert observer.age.item() == observer.ages[-1]  # so no older frame is repeated
    slots = (observer.newest[0] - observer.ages) % observer.origin.shape[1]
    seen = (observer.origin[0, slots, 0] - start[0, 0]) * 100
    torch.testing.assert_close(seen, torch.tensor([6.0, 3.0, 0.0]), atol=1e-3, rtol=0)


# ── Reward ───────────────────────────────────────────────────────────────────
NO, YES, STILL = torch.tensor([False]), torch.tensor([True]), torch.zeros(1, 4)


def reward(old_m: float, new_m: float, is_goal=NO, is_hit=NO, clearance_m: float = 5.0,
           change=STILL, *, task=TASK, **terms) -> torch.Tensor:
    return acro.channel_rewards(task, torch.tensor([old_m]), torch.tensor([new_m]), is_goal,
                                is_hit, torch.tensor([clearance_m]), change, **terms)[0]


def test_reward_terms():
    gamma, dt = Config.PPOConfig.gamma, TASK.dt_s
    closer = reward(20.0, 19.0)
    assert closer[0].item() == pytest.approx(0.4 * (gamma * 51 - 50) - 0.15 * dt, abs=1e-5)
    assert closer[1:].tolist() == [0, 0]
    crash = reward(20.0, 20.0, is_hit=YES, clearance_m=-0.01)
    torch.testing.assert_close(crash, torch.tensor([-0.4 * 50 - 0.15 * dt, -7 - 0.15 * dt, 0]))
    near = reward(20.0, 20.0, clearance_m=TASK.near_m / 2)
    assert near[1].item() == pytest.approx(-0.15 * dt / 4)
    # Half the reference slew rate costs a quarter; beyond the rate the cost stops growing.
    half = torch.full((1, 4), 0.5 * dt / TASK.slew_s)
    assert reward(20.0, 20.0, change=half)[2].item() == pytest.approx(-0.05 * dt / 4)
    assert reward(20.0, 20.0, change=half * 9)[2].item() == pytest.approx(-0.05 * dt)


def discounted(distances: list[float], **last) -> float:
    """Return of a flight through these distances to the goal."""
    steps = [reward(a, b).sum().item() for a, b in zip(distances[:-2], distances[1:-1])]
    steps.append(reward(*distances[-2:], **last).sum().item())
    return sum(Config.PPOConfig.gamma**k * r for k, r in enumerate(steps))


def test_flying_back_and_forth_earns_nothing():
    loop = [20.0, 18.0, 16.0, 18.0] * 50 + [20.0]
    assert discounted(loop) < discounted([20.0] * len(loop)) + 0.01


def test_arriving_beats_waiting_and_waiting_beats_crashing():
    arrive = discounted([20 - 0.1 * k for k in range(200)] + [0.4], is_goal=YES)
    wait = discounted([20.0] * 5000)
    crash = discounted([20.0, 20.0], is_hit=YES)
    assert arrive > wait > crash


def test_a_crash_costs_more_than_every_running_cost_it_ends():
    worst = (TASK.time_cost + TASK.near_cost + TASK.slew_cost) * TASK.dt_s
    assert worst / (1 - Config.PPOConfig.gamma) < TASK.hit_cost
    room_m = sum(x**2 for x in Config.MapConfig.size_m) ** 0.5
    assert room_m < TASK.far_m  # so the potential always points to the goal


def test_agile_reward_bounds_and_monotonic_costs():
    task = Config.TASK_PRESETS["agile"]
    gamma = Config.PPOConfig.gamma
    n = torch.arange(1, task.max_steps + 1, dtype=torch.double)
    worst_tick = task.dt_s * (task.time_cost + task.near_cost + task.slew_cost + task.jerk_cost)
    tail = worst_tick * (1 - gamma**n) / (1 - gamma)
    assert (tail + task.timeout_cost * gamma**(n - 1)).max() < task.hit_cost
    assert (task.goal_reward * gamma**(n - 1) - tail).min() > 0

    clearance = [reward(20., 20., clearance_m=c, task=task)[1].item()
                 for c in (0., 0.1, 0.4, task.near_m, 2.)]
    assert clearance[0] < clearance[1] < clearance[2] < clearance[3] == clearance[4] == 0
    jerk = [reward(20., 20., task=task, jerk_mps3=torch.tensor([j]))[2].item()
            for j in (0., task.jerk_scale_mps3, 1e6)]
    assert 0 == jerk[0] > jerk[1] > jerk[2] >= -task.jerk_cost * task.dt_s - 1e-8

    def flight(distances, **end):
        ticks = zip(distances[:-1], distances[1:])
        return sum(gamma**i * reward(a, b, task=task, **(end if i == len(distances) - 2 else {}))
                   .sum().item() for i, (a, b) in enumerate(ticks))

    hover = [20.] * (task.max_steps + 1)
    loop = [20., 18., 16., 18.] * (task.max_steps // 4) + [20.]
    timeout = flight(hover, is_timeout=YES)
    assert flight(loop, is_timeout=YES) == pytest.approx(timeout, abs=1e-4)
    assert flight([20., 20.], is_hit=YES) < timeout < flight([20., 0.4], is_goal=YES)


def test_powered_inversion_and_jerk_are_measured(maps):
    env = make_empty_env(maps)
    begin_at(env, [0., 0., 15.], [0., 0., 3.])
    pos, quat, vel, spin = env.drones.state
    env.drones.state = (pos, torch.tensor([[0., 1., 0., 0.]]), vel, spin)
    command = torch.tensor([[1., 0.5, 0.5, 0.5]])
    env.advance(command)
    assert env.jerk_rms_mps3.item() == 0
    for _ in range(4):
        env.advance(command)
    assert env.max_tilt_deg.item() == pytest.approx(180)
    assert env.inverted_s.item() == pytest.approx(5 * TASK.dt_s)
    assert env.powered_dive_s.item() == pytest.approx(5 * TASK.dt_s)
    assert 0 < env.jerk_rms_mps3.item() <= env.jerk_peak_mps3.item()
    assert env.peak_descent_mps.item() > GRAVITY * 5 * TASK.dt_s
    begin_at(env, [0., 0., 15.], [9., 0., 15.])
    env.advance(HOVER)
    assert env.jerk_rms_mps3.item() == env.inverted_s.item() == env.powered_dive_s.item() == 0


# ── Episodes ─────────────────────────────────────────────────────────────────
def test_reaching_the_goal_ends_the_episode_with_the_bonus(maps):
    env = make_empty_env(maps)
    begin_at(env, [0.0, 0.0, 10.0], [0.3, 0.0, 10.0])
    step = env.step(HOVER)
    assert step.terminated.item() and env.episodes[0][0, 0] == GOAL
    # The potential the drone still held is paid back at the end.
    expected = TASK.goal_reward - TASK.progress * (TASK.far_m - 0.3)
    assert step.reward[0, 0].item() == pytest.approx(expected, abs=0.01)


def test_a_fall_hits_the_floor_and_is_measured(maps):
    env = make_empty_env(maps)
    begin_at(env, [0.0, 0.0, 1.0], [9.0, 0.0, 10.0])
    while not env.episodes:
        step = env.step(torch.tensor([[0.0, 1.0, 0.5, 0.5]]))
    row = dict(zip(FLIGHT_KEYS, env.episodes[0][0, 3:].tolist()))
    assert OUTCOMES[int(env.episodes[0][0, 0])] == "hit_room"
    assert step.reward[0, 1] < -TASK.hit_cost + 0.1
    assert 3 < row["top_speed_mps"] < 5 and row["max_tilt_deg"] > 90 and row["max_spin_rps"] > 8


def test_a_fast_drone_cannot_jump_over_a_thin_block(maps):
    env = make_empty_env(maps)
    env.world.static_center[0, 0] = torch.tensor([1.0, 0.0, 10.0])
    env.world.static_half[0, 0] = torch.tensor([0.05, 2.0, 2.0])
    begin_at(env, [0.0, 0.0, 10.0], [9.0, 0.0, 10.0])
    pos, quat, _, spin = env.drones.state
    env.drones.state = (pos, quat, torch.tensor([[12.0, 0.0, 0.0]]), spin)
    outcomes = [env.advance(HOVER)[2].item() for _ in range(8)]
    assert HIT in outcomes


@pytest.mark.parametrize("name", ["dnav", "mc_pcgrad"])
def test_resumed_training_equals_uninterrupted_training(maps, name):
    method = Config.METHODS[name]
    ppo = Config.PPOConfig(num_envs=4, rollout_steps=8, epochs=1, minibatches=2)

    def build():
        torch.manual_seed(0)
        return make_env(maps, 4), PPO(lambda w: Encoder(TASK, w), acro.ACT_DIM, method, ppo)

    env, learner = build()
    obs = env.observe(env.ids)
    assert obs["state"].shape == (4, acro.STATE_DIM)
    rollout, obs = collect(env, learner, obs)
    learner.update(rollout)
    saved = copy.deepcopy({"env": env.state_dict(), "learner": learner.checkpoint(), "obs": obs})
    rng = torch.get_rng_state()
    rollout, obs = collect(env, learner, obs)
    learner.update(rollout)
    again, twin = build()
    again.load_state_dict(saved["env"])
    twin.restore(saved["learner"])
    torch.set_rng_state(rng)
    rollout, _ = collect(again, twin, saved["obs"])
    twin.update(rollout)
    assert torch.equal(env.drones.state[0], again.drones.state[0])
    assert all(torch.equal(a, b) for a, b in zip(learner.parameters(), twin.parameters()))
