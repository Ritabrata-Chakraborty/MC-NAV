"""Critic methods, hindsight, the density schedule and resuming, on the CPU."""

import json
from dataclasses import replace

import pytest
import torch

import config as Config
from src.env.cube_world import CubeWorld
from src.env.nav_env import NavEnv
from src.env.observation import goal_features
from src.learn import evaluate, train
from src.learn.hindsight import relabel
from src.learn.ppo import PPO, collect, compute_gae, project_conflicts
from src.maps.config import MapConfig
from src.maps.generate import generate_map

TASK = Config.TaskConfig()
TINY = replace(Config.PPOConfig(), num_envs=8, rollout_steps=8, minibatches=2, epochs=2)


@pytest.fixture(scope="module")
def room():
    return generate_map(MapConfig(density=0.004), 0)


@pytest.fixture(scope="module")
def flown(room):
    """The same rollout for every method, except for the values of its critics."""
    def fly(method: str, ppo: Config.PPOConfig = TINY) -> tuple[PPO, dict, dict]:
        env = NavEnv(CubeWorld([room], ppo.num_envs, "cpu"), TASK, 0)
        learner = PPO(TASK, Config.METHODS[method], ppo, "cpu", seed=3)
        rollout, last = collect(env, learner, env.start())
        return learner, rollout, last
    return fly


def test_gae_stops_at_the_end_of_an_episode_and_discounts_each_stream():
    reward, value = torch.ones(3, 1, 2), torch.zeros(3, 1, 2)
    done = torch.tensor([[False], [True], [False]])
    advantage, _ = compute_gae(reward, value, torch.full((1, 2), 10.0), done,
                               torch.tensor([0.5, 0.1]), 1.0)
    assert advantage[:, 0, 0].tolist() == [1.5, 1.0, 6.0]
    assert advantage[:, 0, 1].tolist() == pytest.approx([1.1, 1.0, 2.0])


def test_split_advantages_add_up_to_the_scalar_one():
    """With one discount, the sum of critics has the single objective."""
    rng = torch.Generator().manual_seed(0)
    reward, value = (torch.randn(12, 5, 3, generator=rng) for _ in range(2))
    last, done = torch.randn(5, 3, generator=rng), torch.rand(12, 5, generator=rng) < 0.1
    weight = torch.tensor([1.0, 2.0, 0.3])
    split, _ = compute_gae(reward, value, last, done, torch.full((3,), 0.99), 0.95)
    total, _ = compute_gae(*((x * weight).sum(-1, keepdim=True) for x in (reward, value, last)),
                           done, torch.tensor([0.99]), 0.95)
    torch.testing.assert_close((split * weight).sum(-1), total[..., 0])


@pytest.mark.parametrize("method", Config.METHODS)
def test_update_changes_actor_and_critics(flown, method):
    learner, rollout, last = flown(method)
    old = [p.clone() for p in learner.parameters()]
    stats = learner.update(rollout, last)
    assert all(x == x for x in stats.values())
    assert all((a != b).any() for a, b in zip(old, learner.parameters()))
    assert len(learner.critics) == (1 if method == "single" else 3)
    assert {f"critic_loss/{name}" for name in learner.critic_names} <= stats.keys()


def test_methods_with_one_seed_start_alike(flown):
    first, rollout, _ = flown("single")
    for method in Config.METHODS:
        other, same, _ = flown(method)
        assert all(torch.equal(a, b) for a, b in zip(first.actor_params, other.actor_params))
        assert all(map(torch.equal, first.critics[0].parameters(), other.critics[0].parameters()))
        assert torch.equal(rollout["action"], same["action"])
        assert torch.equal(rollout["reward"], same["reward"])


def test_rescaling_moves_no_prediction(flown):
    learner, rollout, last = flown("mc_sum")
    before = learner.raw_value(last)
    learner.num_updates += 1
    with torch.no_grad():
        learner._rescale_values(5 + 40 * torch.randn(100, 3))
    assert (learner.return_std > 10).all()
    torch.testing.assert_close(learner.raw_value(last), before, atol=1e-4, rtol=1e-4)


def test_critics_train_for_all_epochs_when_the_actor_stops(flown):
    learner, rollout, last = flown("single", replace(TINY, target_kl=1e-9, epochs=4))
    calls = []
    step = learner._critic_step
    learner._critic_step = lambda batch: calls.append(1) or step(batch)
    assert learner.update(rollout, last)["actor_epochs"] == 1 and len(calls) == 4 * 2


def test_ensemble_uses_the_mean_of_its_critics(flown):
    learner, _, last = flown("total_3")
    value = learner.raw_value(last)
    assert value.shape == (8, 3) and value.std(1).min() > 0
    torch.testing.assert_close(learner._baseline(value)[:, 0], value.mean(1))


def test_adaptive_weights_follow_relative_size_within_limits(flown):
    learner, _, _ = flown("mc_norm")
    for size in [torch.tensor([4.0, 2.0, 1.0])] * Config.ADAPT_START:
        learner.num_updates += 1
        learner._adapt_weights(size)
    torch.testing.assert_close(learner.weight, torch.ones(3))
    for _ in range(400):  # all channels shrink alike: nothing changes
        learner.num_updates += 1
        learner._adapt_weights(torch.tensor([2.0, 1.0, 0.5]))
    torch.testing.assert_close(learner.weight, torch.ones(3), atol=1e-3, rtol=0)
    for _ in range(400):  # the last channel nearly disappears
        learner.num_updates += 1
        learner._adapt_weights(torch.tensor([2.0, 1.0, 0.001]))
    assert learner.weight[2] == 2.0 and learner.weight.min() == 0.5


def test_projection_adds_agreeing_gradients_and_removes_conflicts():
    rng = torch.Generator().manual_seed(0)
    total, share = project_conflicts([torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0])], rng)
    assert total.tolist() == [2.0, 1.0] and share == 0
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])
    total, share = project_conflicts([a, b], rng)
    assert share == 1 and total.tolist() == pytest.approx([0.5, 1.5])


def test_projected_step_without_conflicts_is_the_plain_step(flown, monkeypatch):
    """With no projection, one gradient per channel must add up to the gradient of the sum."""
    monkeypatch.setattr("src.learn.ppo.project_conflicts", lambda grads, _: (sum(grads), 0.0))
    ppo = replace(TINY, minibatches=1, epochs=1, clip_ratio=1e9)
    steps = []
    for method in ("mc_sum", "mc_pcgrad"):
        learner, rollout, last = flown(method, ppo)
        learner.update(rollout, last)
        steps.append(torch.cat([p.grad.flatten() for p in learner.actor_params]))
    torch.testing.assert_close(*steps, atol=1e-5, rtol=1e-3)


# ── Hindsight ────────────────────────────────────────────────────────────────
def straight_rollout(ticks: int = 24, drones: int = 3) -> dict:
    """Drones fly 0.1 m per step along x, toward a goal 20 m away; the frame is the identity."""
    pos = torch.zeros(ticks, drones, 3)
    pos[..., 0] = 0.1 * torch.arange(ticks)[:, None]
    goal = torch.tensor([20.0, 0.0, 0.0]).expand(ticks, drones, 3)
    frame = torch.eye(3).expand(ticks, drones, 3, 3)
    old = torch.arange(ticks * drones * 17.0).view(ticks, drones, 17)
    state = torch.cat([torch.zeros(ticks, drones, 5), old], -1)
    return {"pos": pos, "goal": goal, "frame": frame, "state": state,
            "grid": torch.zeros(ticks, drones, 4, 18, 36), "gap_m": torch.ones(ticks, drones),
            "action": torch.full((ticks, drones, 4), 3.0),
            "done": torch.zeros(ticks, drones, dtype=torch.bool)}


def test_hindsight_puts_a_reached_point_on_the_line_as_the_goal():
    rollout = straight_rollout()
    rollout["pos"][..., 1] = 0.3  # beside the line, but within the goal radius
    extra = relabel(rollout, TASK, torch.Generator().manual_seed(0))
    assert len(extra["state"]) > 100 and (extra["target"] == 1).all()  # clipped
    # The goal is ahead and 0.3 m to the side, nearer than the 2.3 m flown in the rollout.
    distance = 40 * extra["state"][:, 4]
    assert distance.min() > TASK.goal_radius_m and distance.max() < 2.4
    torch.testing.assert_close(extra["state"][:, 1] * distance, torch.full_like(distance, -0.3))
    # Everything but the goal features is the recorded state.
    rows = rollout["state"][..., 5:].flatten(0, 1)
    assert all((rows == row).all(1).any() for row in extra["state"][:20, 5:])


@pytest.mark.parametrize("break_it", [
    lambda r: r["done"].fill_(True), lambda r: r["gap_m"].fill_(0.1),
    lambda r: r["pos"][..., 1].fill_(0.8), lambda r: r["pos"][..., 0].neg_()])
def test_hindsight_rejects_ended_unsafe_distant_and_backward_flights(break_it):
    rollout = straight_rollout()
    break_it(rollout)
    assert relabel(rollout, TASK, torch.Generator().manual_seed(0)) is None


def test_hindsight_pulls_the_actor_and_leaves_the_critics(flown):
    ppo = replace(TINY, hindsight_coef=10.0)
    (plain, rollout, last), (pulled, _, _) = flown("single", ppo), flown("single", ppo)
    extra = {"grid": rollout["grid"][0], "state": rollout["state"][0], "target": torch.ones(8, 4)}
    plain.update(rollout, last)
    pulled.update(rollout, last, extra)
    assert pulled.actor(extra).mean() > plain.actor(extra).mean()
    assert all(map(torch.equal, plain.critics.parameters(), pulled.critics.parameters()))


def test_goal_features_ignore_the_route_direction():
    frame = torch.tensor([[[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]]])
    features = goal_features(frame, torch.tensor([[0.0, 8.0, 0.0]]))
    assert features[0].tolist() == pytest.approx([1, 0, 0, 1, 0.2])


# ── Training ─────────────────────────────────────────────────────────────────
def test_density_schedule():
    assert [Config.open_levels(u) for u in (1, 100, 101, 115, 116, 205, 206, 800)] == [
        2, 2, 3, 3, 4, 9, 10, 10]
    levels = torch.tensor([0, 0, 0, 1, 2, 2])
    odds = train.map_odds(levels, 1)
    assert odds[4:].sum() == 0 and odds[:3].sum() == pytest.approx(1) and odds[3] == 1


def test_override_rejects_unknown_settings():
    assert train.override("ppo", TINY, ["ppo.gamma=0.9", "task.near_m=1"]).gamma == 0.9
    with pytest.raises(ValueError):
        train.override("task", TASK, ["task.nothing=1"])


@pytest.fixture
def small_world(room, tmp_path, monkeypatch):
    """Training in a few seconds: one map, few drones, short flights, frequent checkpoints."""
    monkeypatch.setattr(Config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(Config, "ROUTES_PER_MAP", 4)
    for module in (train, evaluate):
        monkeypatch.setattr(module, "load_maps", lambda _: ([0], [room]))
    monkeypatch.setattr(train, "LOG_EVERY", 1)
    monkeypatch.setattr(train, "EVAL_EVERY", 2)

    def run(name: str, *extra: str, updates: int = 4) -> list[dict]:
        train.train(train.parse_args([
            name, "--method", "mc_norm", "--setting", "smooth", "--seed", "1", "--updates",
            str(updates), "--device", "cpu", *extra, "--set", "ppo.num_envs=8",
            "ppo.rollout_steps=8", "ppo.minibatches=2", "task.max_steps=30"]))
        return train.read_log(tmp_path / name / "log.jsonl")
    return run


def without_times(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if k != "s_per_update"} for row in rows]


def test_an_interrupted_run_ends_like_an_uninterrupted_one(small_world, room, tmp_path,
                                                            monkeypatch):
    whole = small_world("whole", "--hindsight")
    collect_once, count = train.collect, []

    def fail_in_update_4(*args):
        count.append(1)
        if len(count) == 4:
            raise KeyboardInterrupt
        return collect_once(*args)
    monkeypatch.setattr(train, "collect", fail_in_update_4)
    with pytest.raises(KeyboardInterrupt):
        small_world("parts", "--hindsight")
    monkeypatch.setattr(train, "collect", collect_once)
    assert without_times(small_world("parts", "--hindsight")) == without_times(whole)
    a, b = (torch.load(tmp_path / name / "final.pt")["model"] for name in ("whole", "parts"))
    assert all(torch.equal(a[key], b[key]) for key in a)
    assert {p.name for p in (tmp_path / "parts").glob("*.pt")} == {"iter_00002.pt", "final.pt"}
    gifs = [path.name for path in (tmp_path / "whole/gifs").iterdir()]
    assert len(gifs) == 1 and gifs[0].startswith(f"00004_{room.name}_r3_")
    flights = json.loads((tmp_path / "whole/dev/00004.json").read_text())
    assert len(flights["outcome"]) == 4 and flights["straight_m"][0] >= TASK.min_route_m


def test_drawn_flights_cover_sparse_to_dense_maps():
    assert evaluate.pick_flights(3, 20) == (3, 10 * 32 + 3, 19 * 32 + 3)
    assert evaluate.pick_flights(0, 20) == ()


def test_replay_uses_the_recorded_weights_and_settings_are_checked(small_world, tmp_path):
    small_world("source")
    path = tmp_path / "source/log.jsonl"
    rows = train.read_log(path)
    for row in rows:
        row |= {"weight/goal": 1.0, "weight/safety": 2.0, "weight/effort": 0.5}
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    small_world("replayed", "--replay", "source")
    saved = torch.load(tmp_path / "replayed/final.pt")["model"]
    assert saved["reward_weight"].tolist() == [1.0, 2.0, 0.5]
    with pytest.raises(ValueError, match="other settings"):
        small_world("replayed")
