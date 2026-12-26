"""Checks for GAE, critic decomposition, gradient combination and every method."""

import math

import pytest
import torch

import config as Config
from src.dnav.dnav_paper import Encoder
from src.learn.aggregators import GRADIENT_METHODS, GradientCombiner
from src.learn.ppo import PPO, collect, compute_gae
from src.tests.toy_nav import FlatEncoder, ToyNav


def make_learner(name: str, ppo: Config.PPOConfig | None = None, device: str = "cpu") -> PPO:
    return PPO(lambda width: FlatEncoder(29, width), 2, Config.METHODS[name], ppo, device)


def make_rollout(steps: int = 8, envs: int = 32, obs_dim: int = 29) -> dict:
    torch.manual_seed(0)
    terminated = torch.rand(steps, envs) < 0.1
    done = terminated | (torch.rand(steps, envs) < 0.1)
    slots = done.flatten().nonzero().squeeze(1)
    return {
        "obs": {"flat": torch.randn(steps + 1, envs, obs_dim)},
        "final_obs": {"flat": torch.randn(len(slots), obs_dim)}, "final_slot": slots,
        "action": torch.rand(steps, envs, 2).clamp(0.05, 0.95), "logp": torch.zeros(steps, envs),
        "reward": torch.randn(steps, envs, 3), "terminated": terminated, "done": done,
    }


def test_gae_truncation_bootstraps_without_leaking():
    reward, value = torch.zeros(2, 1, 1), torch.zeros(2, 1, 1)
    reward[1] = 100.0  # belongs to the next episode
    next_value = torch.full((2, 1, 1), 10.0)
    done = torch.tensor([[True], [False]])
    advantage, _ = compute_gae(reward, value, next_value, torch.zeros(2, 1, dtype=torch.bool),
                               done, torch.tensor([0.9]), 0.95)
    assert advantage[0].item() == pytest.approx(9.0)
    advantage, _ = compute_gae(reward, value, next_value, done, done, torch.tensor([0.9]), 0.95)
    assert advantage[0].item() == pytest.approx(0.0)


def test_decomposed_advantages_sum_to_scalar_with_equal_gamma():
    """Null control: with one gamma, decomposition alone leaves GAE unchanged."""
    r = make_rollout()
    value, next_value = torch.randn(8, 32, 3), torch.randn(8, 32, 3)
    args = (r["terminated"], r["done"], torch.tensor(0.99), 0.95)
    split, _ = compute_gae(r["reward"], value, next_value, *args)
    total, _ = compute_gae(r["reward"].sum(-1, keepdim=True), value.sum(-1, keepdim=True),
                           next_value.sum(-1, keepdim=True), *args)
    torch.testing.assert_close(split.sum(-1, keepdim=True), total, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("name", GRADIENT_METHODS)
def test_agreeing_gradients_combine_to_their_sum(name):
    gradient = torch.randn(50, generator=torch.Generator().manual_seed(1))
    result = GradientCombiner(name)(gradient.repeat(3, 1))
    assert torch.cosine_similarity(result, gradient, dim=0) > 0.999
    # CAGrad adds up to c=0.5 of the mean gradient norm by design.
    limit = 1.51 if name == "cagrad" else 1.02
    assert 0.98 <= (result.norm() / (3 * gradient.norm())).item() <= limit


def test_pcgrad_matches_the_two_objective_formula():
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])
    expected = (a - (a @ b) / (b @ b) * b) + (b - (a @ b) / (a @ a) * a)
    torch.testing.assert_close(GradientCombiner("pcgrad")(torch.stack([a, b])), expected)


@pytest.mark.parametrize("name", ["pcgrad", "mgda", "upgrad", "config"])
def test_conflicting_gradients_do_not_hurt_either_objective(name):
    jacobian = torch.tensor([[1.0, 0.0], [-0.5, 0.2]])
    assert (jacobian @ GradientCombiner(name)(jacobian) >= -1e-4).all()


@pytest.mark.parametrize("name", Config.METHODS)
def test_every_method_updates_actor_and_critics(name):
    torch.manual_seed(0)
    learner = make_learner(name, Config.PPOConfig(epochs=1, minibatches=2))
    before = {k: v.clone() for k, v in learner.named_parameters()}
    stats = learner.update(make_rollout(), collision_rate=0.5)
    assert all(math.isfinite(v) for v in stats.values())
    for key, param in learner.named_parameters():
        assert torch.isfinite(param).all() and not torch.equal(param, before[key]), key


def test_loss_sum_equals_plain_backward():
    """The per-objective path must reproduce ordinary backprop when it only sums."""
    torch.manual_seed(0)
    learner = make_learner("mc_loss_sum")
    r = make_rollout()
    dist = learner.policy({"flat": r["obs"]["flat"][:-1].flatten(0, 1)})
    log_prob = dist.log_prob(r["action"].flatten(0, 1))
    losses = -(r["reward"].flatten(0, 1) * log_prob[:, None]).mean(0)
    other = -0.1 * dist.entropy().mean()
    expected = torch.autograd.grad(losses.sum() + other, learner.actor_params, retain_graph=True)
    jacobian = learner._objective_gradients(losses)
    other.backward()
    learner._add_combined(jacobian, learner.combiner(jacobian))
    for param, target in zip(learner.actor_params, expected):
        torch.testing.assert_close(param.grad, target, atol=1e-5, rtol=1e-4)


def test_collect_keeps_the_observation_from_before_each_reset():
    env, learner = ToyNav(64), make_learner("single")
    env.steps[:] = 90  # so that time limits fall into the rollout
    start = env.observe()
    rollout, obs = collect(env, learner, start)
    assert rollout["obs"]["flat"].shape == (33, 64, 29)
    assert torch.equal(rollout["obs"]["flat"][0], start["flat"])
    assert torch.equal(rollout["obs"]["flat"][-1], obs["flat"])
    done = rollout["done"].flatten().nonzero().squeeze(1)
    assert torch.equal(rollout["final_slot"].sort().values, done) and len(done) >= 64
    after = rollout["obs"]["flat"][1:].flatten(0, 1)[rollout["final_slot"]]
    assert not torch.isclose(rollout["final_obs"]["flat"], after).all(1).any()


def test_values_after_a_time_limit_come_from_the_final_observation():
    learner, r = make_learner("single"), make_rollout()
    r["terminated"][:], r["done"][:] = False, False
    r["done"][3, 5] = True
    r["final_slot"], r["final_obs"] = torch.tensor([3 * 32 + 5]), {"flat": torch.randn(1, 29)}
    r["reward"][:] = 0
    with torch.no_grad():
        value = learner.value_norm.denormalize(learner.value(r["final_obs"]))
    data, _ = learner._prepare(r)
    returns = learner.value_norm.denormalize(data["ret"]).view(8, 32)
    assert returns[3, 5].item() == pytest.approx(Config.PPOConfig.gamma * value.item(), abs=1e-4)


def test_old_values_and_targets_share_one_normalization():
    learner, r = make_learner("single"), make_rollout()
    r["reward"] += 50  # far from what the normalization has seen
    learner.value_norm.update(torch.randn(100, 1))
    with torch.no_grad():
        value = learner.value({"flat": r["obs"]["flat"][:-1].flatten(0, 1)})
        value = learner.value_norm.denormalize(value)
    data, _ = learner._prepare(r)
    torch.testing.assert_close(learner.value_norm.denormalize(data["value_old"]), value,
                               atol=1e-3, rtol=1e-4)


def test_value_loss_takes_the_larger_error_of_each_sample():
    learner = make_learner("single")
    data, _ = learner._prepare(make_rollout())
    with torch.no_grad():
        value, target = learner.value({"flat": data["obs_flat"]}), data["ret"]
    # Half of the old values make the clipped error larger, the other half the plain one.
    towards = (target - value).sign()
    towards[::2] *= -1
    data["value_old"] = value + 0.5 * towards
    clipped = data["value_old"] - 0.1 * towards
    expected = torch.maximum((value - target) ** 2, (clipped - target) ** 2).mean() / 2
    row = learner._step(data)
    log = dict(zip(learner.log_names, row))
    assert log["critic_loss"].item() == pytest.approx(expected.item(), rel=1e-4)


def test_ensembles_average_members_within_each_channel():
    learner = make_learner("mc_ensemble")
    reward = torch.randn(4, 6, 3)
    assert torch.equal(learner._critic_rewards(reward), torch.cat([reward] * 3, -1))
    members = torch.randn(4, 6, 3, 3)  # members, channels
    expected = members.mean(2).sum(-1, keepdim=True)
    expected = (expected - expected.mean()) / expected.std()
    torch.testing.assert_close(learner._objective_advantages(members.flatten(2)), expected)


def test_channel_weights_survive_channel_normalization(monkeypatch):
    monkeypatch.setattr(Config, "CHANNEL_WEIGHTS", (1.0, 4.0, 1.0))
    advantage = make_learner("mc_loss_sum")._objective_advantages(torch.randn(50, 60, 3))
    torch.testing.assert_close(advantage.std((0, 1)), torch.tensor([1.0, 4.0, 1.0]))


def test_safety_weight_acts_in_the_same_update():
    learner = make_learner("mc_lagrange")
    learner.update(make_rollout(), collision_rate=1.0)
    assert learner.safety_weight.item() == pytest.approx(1 + Config.LAGRANGE_LR * 0.95)


def test_wide_critics_match_ensemble_capacity():
    def count(name):
        learner = PPO(lambda width: Encoder(Config.TaskConfig(), width), 3, Config.METHODS[name])
        return sum(p.numel() for p in learner.critics.parameters())
    assert count("single_wide") == pytest.approx(count("ensemble_mean"), rel=0.02)
    assert count("mc_wide") == pytest.approx(count("mc_ensemble"), rel=0.02)


def test_shared_encoder_cannot_combine_gradients():
    method = Config.MethodConfig(is_shared=True, is_decomposed=True, combine="pcgrad")
    with pytest.raises(ValueError, match="own encoder"):
        PPO(lambda width: FlatEncoder(29, width), 2, method)


def test_toy_world_reports_consistent_flags():
    env = ToyNav(64)
    for _ in range(120):
        step = env.step(torch.rand(64, 2, generator=env.rng))
        assert step.obs["flat"].shape == (64, env.obs_dim) and step.reward.shape == (64, 3)
        assert torch.isfinite(step.obs["flat"]).all() and not (env.success & env.collision).any()
        assert torch.equal(step.terminated, env.success | env.collision)
        assert set(step.terminated.nonzero().squeeze(1).tolist()) <= set(step.done_ids.tolist())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("name", ["dnav", "mc_ensemble", "mc_upgrad"])
def test_recorded_step_matches_the_plain_one(name):
    torch.manual_seed(0)
    plain, fast = (make_learner(name, device="cuda:0") for _ in range(2))
    fast.restore(plain.checkpoint())
    critics, objectives = len(plain.gammas), 3 if plain.combiner else 1
    for _ in range(8):
        batch = {"obs_flat": torch.rand(256, 29), "action": torch.rand(256, 2).clamp(0.01, 0.99),
                 "logp": torch.randn(256) * 0.1, "value_old": torch.rand(256, critics),
                 "ret": torch.rand(256, critics), "adv": torch.randn(256, objectives)}
        batch = {k: v.cuda() for k, v in batch.items()}
        index = torch.randperm(256, device="cuda:0")
        slow_log = plain._step({k: v[index] for k, v in batch.items()})
        torch.testing.assert_close(slow_log, fast._fast_step(batch, index), atol=1e-3, rtol=1e-3)
    assert fast.graphs is not None
    for a, b in zip(plain.parameters(), fast.parameters()):
        torch.testing.assert_close(a, b, atol=1e-3, rtol=0)


def test_one_seed_gives_every_method_the_same_actor():
    def actor(name: str) -> list[torch.Tensor]:
        torch.manual_seed(3)
        return make_learner(name).actor_params
    reference = actor("dnav")
    for name in Config.METHODS:
        assert all(torch.equal(a, b) for a, b in zip(reference, actor(name)))
