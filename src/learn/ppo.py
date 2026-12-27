"""PPO learner whose critics and actor-gradient combination follow a MethodConfig."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import config as Config
from src.learn.aggregators import GRADIENT_METHODS, GradientCombiner, pairwise_cosine

Obs = dict[str, Tensor]
ACTOR_WIDTH = 128
NUM_EAGER = 3  # plain steps before recording, so Adam has created its state


# ── Building blocks ──────────────────────────────────────────────────────────
def compute_gae(
    reward: Tensor, value: Tensor, next_value: Tensor, terminated: Tensor, done: Tensor,
    gamma: Tensor, gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    """GAE over [T, N, C]. Truncation bootstraps but never leaks across a reset."""
    bootstrap = (~terminated).float().unsqueeze(-1)
    carry = (~done).float().unsqueeze(-1)
    delta = reward + gamma * bootstrap * next_value - value
    advantage = torch.zeros_like(delta)
    running = torch.zeros_like(delta[0])
    for t in reversed(range(delta.shape[0])):
        running = delta[t] + gamma * gae_lambda * carry[t] * running
        advantage[t] = running
    return advantage, advantage + value


def standardize(x: Tensor) -> Tensor:
    """Zero mean and unit variance over all dimensions but the last."""
    dims = tuple(range(x.dim() - 1))
    return (x - x.mean(dims)) / x.std(dims).clamp_min(1e-7)


class ValueNorm(nn.Module):
    """Debiased running normalization of returns, one entry per critic (as D-NAV)."""

    def __init__(self, size: int, beta: float = 0.995) -> None:
        super().__init__()
        self.beta = beta
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("mean_sq", torch.zeros(size))
        self.register_buffer("debias", torch.zeros(()))

    def _stats(self) -> tuple[Tensor, Tensor]:
        debias = self.debias.clamp_min(1e-5)
        mean = self.mean / debias
        return mean, (self.mean_sq / debias - mean**2).clamp_min(1e-2).sqrt()

    @torch.no_grad()
    def update(self, x: Tensor) -> None:
        x = x.reshape(-1, x.shape[-1])
        self.mean.lerp_(x.mean(0), 1 - self.beta)
        self.mean_sq.lerp_((x**2).mean(0), 1 - self.beta)
        self.debias.lerp_(torch.ones_like(self.debias), 1 - self.beta)

    def normalize(self, x: Tensor) -> Tensor:
        mean, std = self._stats()
        return (x - mean) / std

    def denormalize(self, x: Tensor) -> Tensor:
        mean, std = self._stats()
        return x * std + mean


# ── Rollouts ─────────────────────────────────────────────────────────────────
@dataclass
class Step:
    """What an environment returns. obs is after resets; final_obs is before them."""

    obs: Obs
    reward: Tensor  # [N, K], unsummed, in config.CHANNELS order
    terminated: Tensor  # [N]
    done_ids: Tensor  # [D] episodes that ended, terminated or cut off
    final_obs: Obs | None  # [D, ...], None if no episode ended


class Env(Protocol):
    def step(self, action: Tensor) -> Step: ...


def collect(env: Env, learner: "PPO", obs: Obs, hindsight: bool = False) -> tuple[dict, Obs]:
    """One rollout for PPO.update, and the observation to continue from."""
    rows: list[dict[str, Tensor]] = []
    all_obs, finals, slots = [obs], [], []
    for t in range(learner.ppo.rollout_steps):
        extra = {}
        if hindsight:
            extra = {"position": env.drones.state[0].clone(), "frame": env.frame.clone()}
        action, logp = learner.act(obs)
        step = env.step(action)
        if hindsight:
            extra["clearance"] = env.step_clearance.clone()
        done = torch.zeros_like(step.terminated)
        if len(step.done_ids):
            done[step.done_ids] = True
            finals.append(step.final_obs)
            slots.append(t * len(done) + step.done_ids)
        rows.append({"action": action, "logp": logp, "reward": step.reward,
                     "terminated": step.terminated, "done": done, **extra})
        obs = step.obs
        all_obs.append(obs)
    rollout: dict = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
    rollout["obs"] = {key: torch.stack([o[key] for o in all_obs]) for key in obs}  # [T + 1, N, ...]
    rollout["final_obs"] = ({key: torch.cat([o[key] for o in finals]) for key in obs}
                            if finals else None)
    rollout["final_slot"] = torch.cat(slots) if slots else None  # index into the flat [T * N]
    return rollout, obs


# ── Learner ──────────────────────────────────────────────────────────────────
class PPO(nn.Module):
    """Beta-policy PPO. Unless the method shares its encoder, critics affect the actor only
    through advantages. Critics are ordered member by member, each with every objective."""

    def __init__(self, make_encoder: Callable[[int], nn.Module], act_dim: int,
                 method: Config.MethodConfig, ppo: Config.PPOConfig | None = None,
                 device: str | torch.device = "cpu") -> None:
        """make_encoder(width) maps an observation dict to [B, width] features."""
        super().__init__()
        self.method, self.ppo = method, ppo or Config.PPOConfig()
        self.num_objectives = len(Config.CHANNELS) if method.is_decomposed else 1
        num_critics = self.num_objectives * method.num_ensemble
        self.objectives = Config.CHANNELS if method.is_decomposed else ("total",)
        # Log names in critic order: "total", "total_1" (ensemble), "goal", "goal_1", ...
        self.critic_names = [f"{name}_{k + 1}" if method.num_ensemble > 1 else name
                             for k in range(method.num_ensemble) for name in self.objectives]
        self.combiner = (GradientCombiner(method.combine)
                         if method.combine in GRADIENT_METHODS else None)
        if method.is_shared and self.combiner is not None:
            raise ValueError("gradient combination needs an actor with its own encoder")
        gammas = method.gammas or (self.ppo.gamma,) * self.num_objectives
        if len(gammas) != self.num_objectives:
            raise ValueError("gammas must have one entry per objective")

        self.actor_encoder = make_encoder(ACTOR_WIDTH)
        self.actor_head = nn.Linear(ACTOR_WIDTH, 2 * act_dim)
        # Before the critics draw random numbers, so one seed gives every method the same actor.
        nn.init.orthogonal_(self.actor_head.weight, 0.01)
        nn.init.zeros_(self.actor_head.bias)
        if method.is_shared:
            self.critics = nn.Linear(ACTOR_WIDTH, num_critics)
            # D-NAV clips the two heads only.
            clipped = [self.actor_head, self.critics]
        else:
            self.critics = nn.ModuleList(
                nn.Sequential(make_encoder(method.critic_width), nn.Linear(method.critic_width, 1))
                for _ in range(num_critics))
            # Clip each critic alone, so adding critics does not shrink the others' steps.
            clipped = [nn.ModuleList([self.actor_encoder, self.actor_head]), *self.critics]
        self.value_norm = ValueNorm(num_critics)
        self.register_buffer("gammas", torch.tensor(gammas).repeat(method.num_ensemble))
        self.register_buffer("channel_weights", torch.tensor(Config.CHANNEL_WEIGHTS))
        self.register_buffer("safety_weight", torch.tensor(1.0))
        self.to(device)
        self.clip_groups = [list(module.parameters()) for module in clipped]
        self.actor_params = [*self.actor_encoder.parameters(), *self.actor_head.parameters()]
        self.is_cuda = torch.device(device).type == "cuda"
        self.optim = torch.optim.Adam(self.parameters(), lr=self.ppo.learning_rate,
                                      fused=self.is_cuda, capturable=self.is_cuda)
        self.graphs: tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph] | None = None
        self.num_eager = 0
        self.log_names: list[str] = []

    def checkpoint(self) -> dict:
        return {"model": self.state_dict(), "optim": self.optim.state_dict()}

    def restore(self, saved: dict) -> None:
        self.load_state_dict(saved["model"])
        self.optim.load_state_dict(saved["optim"])
        self.graphs, self.num_eager = None, 0  # a recorded step points at the old tensors

    # ── Acting ───────────────────────────────────────────────────────────────
    def forward(self, obs: Obs) -> tuple[torch.distributions.Independent, Tensor]:
        """Beta policy on [0, 1]^act_dim, which the environment scales, and normalized values."""
        feature = self.actor_encoder(obs)
        value = self.critics(feature) if self.method.is_shared else self.value(obs)
        return self._distribution(feature), value

    def _distribution(self, feature: Tensor) -> torch.distributions.Independent:
        alpha, beta = (1 + F.softplus(self.actor_head(feature)) + 1e-6).chunk(2, -1)
        dist = torch.distributions.Beta(alpha, beta, validate_args=False)
        return torch.distributions.Independent(dist, 1, validate_args=False)

    def policy(self, obs: Obs) -> torch.distributions.Independent:
        return self._distribution(self.actor_encoder(obs))

    def value(self, obs: Obs) -> Tensor:
        if self.method.is_shared:
            return self.critics(self.actor_encoder(obs))
        return torch.cat([critic(obs) for critic in self.critics], -1)

    @torch.no_grad()
    def act(self, obs: Obs, is_greedy: bool = False) -> tuple[Tensor, Tensor]:
        dist = self.policy(obs)
        action = (dist.mean if is_greedy else dist.sample()).clamp(1e-5, 1 - 1e-5)
        return action, dist.log_prob(action)

    # ── Advantages ───────────────────────────────────────────────────────────
    def _critic_rewards(self, reward: Tensor) -> Tensor:
        """Map channel rewards [T, N, K] to one reward stream per critic."""
        if not self.method.is_decomposed:
            reward = (reward * self.channel_weights).sum(-1, keepdim=True)
        return reward.repeat(1, 1, self.method.num_ensemble)

    def _objective_advantages(self, advantage: Tensor) -> Tensor:
        """Reduce critic advantages [T, N, C] to the actor's objectives [T, N, J]."""
        members = advantage.unflatten(-1, (self.method.num_ensemble, self.num_objectives))
        advantage = members.amin(-2) if self.method.ensemble_reduce == "min" else members.mean(-2)
        if not self.method.is_decomposed:
            return standardize(advantage)
        if self.method.norm == "channel":
            advantage = standardize(advantage)
        weights = self.channel_weights.clone()
        if self.method.combine == "lagrange":
            weights[Config.SAFETY_INDEX] *= self.safety_weight
        # Weights come after normalization, which would cancel them.
        advantage = advantage * weights
        return advantage if self.combiner else standardize(advantage.sum(-1, keepdim=True))

    @torch.no_grad()
    def _prepare(self, rollout: dict) -> tuple[dict, dict[str, float]]:
        """Flat training data and value diagnostics from a rollout."""
        steps, envs = rollout["done"].shape
        obs = {k: v.flatten(0, 1) for k, v in rollout["obs"].items()}
        value_all = self.value(obs).unflatten(0, (steps + 1, envs))
        next_value = value_all[1:].clone()
        if rollout["final_obs"] is not None:
            next_value.flatten(0, 1)[rollout["final_slot"]] = self.value(rollout["final_obs"])
        value = self.value_norm.denormalize(value_all[:-1])
        advantage, returns = compute_gae(
            self._critic_rewards(rollout["reward"]), value, self.value_norm.denormalize(next_value),
            rollout["terminated"], rollout["done"], self.gammas, self.ppo.gae_lambda)
        self.value_norm.update(returns)
        # Both in the same, updated units; D-NAV leaves value_old in the old ones.
        data = {"action": rollout["action"], "logp": rollout["logp"],
                "value_old": self.value_norm.normalize(value),
                "adv": self._objective_advantages(advantage),
                "ret": self.value_norm.normalize(returns)}
        data = {k: v.flatten(0, 1) for k, v in data.items()}
        data |= {f"obs_{k}": v[:steps * envs] for k, v in obs.items()}
        explained = 1 - advantage.var((0, 1)) / returns.var((0, 1)).clamp_min(1e-6)
        error = advantage.abs().mean((0, 1))
        per_critic = {"explained_variance": explained, "value_mae": error,
                      "value": value.mean((0, 1))}
        return data, {f"{key}/{name}": v for key, row in per_critic.items()
                      for name, v in zip(self.critic_names, row.tolist())}

    # ── Update ───────────────────────────────────────────────────────────────
    def update(self, rollout: dict, collision_rate: float | None = None) -> dict[str, float]:
        """One PPO update from collect(); returns mean diagnostics."""
        if self.method.combine == "lagrange" and collision_rate is not None:
            step = Config.LAGRANGE_LR * (collision_rate - Config.COLLISION_LIMIT)
            self.safety_weight.add_(step).clamp_(0.0, Config.LAGRANGE_MAX)
        data, stats = self._prepare(rollout)
        count, logs = len(data["adv"]), []
        for _ in range(self.ppo.epochs):
            order = torch.randperm(count, device=data["adv"].device)
            for index in order.chunk(self.ppo.minibatches):
                logs.append(self._fast_step(data, index))
        means = torch.stack(logs).mean(0).tolist()
        stats |= dict(zip(self.log_names, means))
        return stats | {"safety_weight": self.safety_weight.item()}

    def _fast_step(self, data: dict[str, Tensor], index: Tensor) -> Tensor:
        """_step on rows index of data, replaying recorded GPU work instead of running Python.
        Every call needs the same number of rows."""
        if not self.is_cuda or self.num_eager < NUM_EAGER:
            self.num_eager += 1
            return self._step({k: v[index] for k, v in data.items()})
        if self.graphs is None:
            self._record({k: v[index] for k, v in data.items()})
        for k, v in data.items():
            torch.index_select(v, 0, index, out=self.static[k])
        backward, descend = self.graphs
        backward.replay()
        if self.combiner is not None:
            self.combined.copy_(self.combiner(self.jacobian))
        descend.replay()
        return self.static_log.clone()

    def _record(self, batch: dict[str, Tensor]) -> None:
        """Record _step as two CUDA graphs without running it. Combiners partly run on the CPU, so
        they stay in between."""
        backward, descend = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        self.static = batch
        self.optim.zero_grad(set_to_none=True)
        with torch.cuda.graph(backward):
            log, self.jacobian = self._backward(batch)
        self.combined = None if self.jacobian is None else torch.empty_like(self.jacobian[0])
        with torch.cuda.graph(descend, pool=backward.pool()):
            self.static_log = self._descend(log, self.jacobian, self.combined)
        self.graphs = backward, descend

    def _step(self, batch: dict[str, Tensor]) -> Tensor:
        """One minibatch step; returns the values named in log_names."""
        log, jacobian = self._backward(batch)
        return self._descend(log, jacobian, self.combiner(jacobian) if self.combiner else None)

    def _backward(self, batch: dict[str, Tensor]) -> tuple[dict[str, Tensor], Tensor | None]:
        """Write the gradients to .grad. With a combiner, the actor's objectives are left out and
        returned as rows of a [J, P] matrix."""
        clip = self.ppo.clip_ratio
        dist, value = self({k[4:]: v for k, v in batch.items() if k.startswith("obs_")})
        log_ratio = (dist.log_prob(batch["action"]) - batch["logp"])[:, None]
        ratio = log_ratio.exp()
        surrogate = torch.min(batch["adv"] * ratio,
                              batch["adv"] * ratio.clamp(1 - clip, 1 + clip))
        losses = -self.ppo.actor_scale * surrogate.mean(0)
        entropy = dist.entropy().mean()

        clipped = batch["value_old"] + (value - batch["value_old"]).clamp(-clip, clip)
        errors = [F.huber_loss(v, batch["ret"], delta=self.ppo.huber_delta,
                               reduction="none") for v in (value, clipped)]
        critic_losses = torch.max(*errors).mean(0)  # larger per sample; D-NAV averages first
        critic_loss = critic_losses.sum()

        self.optim.zero_grad(set_to_none=True)
        # Detached: a log that keeps its graph alive can break _record (seen with CAGrad).
        log = {"actor_loss": losses.sum(), "critic_loss": critic_loss, "entropy": entropy,
               "kl": (ratio - 1 - log_ratio).mean(),
               "clip_fraction": ((ratio - 1).abs() > clip).float().mean()}
        log |= {f"critic_loss/{name}": v for name, v in zip(self.critic_names, critic_losses)}
        log = {k: v.detach() for k, v in log.items()}
        other_loss = critic_loss - self.ppo.entropy_coef * entropy
        if self.combiner is None:
            (losses.sum() + other_loss).backward()
            return log, None
        log |= {f"actor_loss/{name}": v for name, v in zip(self.objectives, losses.detach())}
        jacobian = self._objective_gradients(losses)
        other_loss.backward()
        return log, jacobian

    def _objective_gradients(self, losses: Tensor) -> Tensor:
        """One row [P] per objective: the gradient of its loss for the actor's parameters."""
        return torch.stack([torch.cat([g.flatten() for g in torch.autograd.grad(
            loss, self.actor_params, retain_graph=True)]) for loss in losses])

    def _descend(self, log: dict[str, Tensor], jacobian: Tensor | None,
                 combined: Tensor | None) -> Tensor:
        """Clip the gradients and step the optimizer; returns the values named in log_names."""
        if combined is not None:
            log = log | self._add_combined(jacobian, combined)
        norms = [nn.utils.clip_grad_norm_(group, self.ppo.max_grad_norm)
                 for group in self.clip_groups]
        # A shared encoder has one head for all critics, so one norm.
        names = ("shared",) if self.method.is_shared else self.critic_names
        log = log | {"actor_grad_norm": norms[0]}
        log |= {f"critic_grad_norm/{name}": v for name, v in zip(names, norms[1:])}
        self.optim.step()
        self.log_names = list(log)
        return torch.stack([v.detach() for v in log.values()])

    def _add_combined(self, jacobian: Tensor, combined: Tensor) -> dict[str, Tensor]:
        """Add the combined objective gradient [P] to .grad; returns how the objectives agree."""
        sizes = [p.numel() for p in self.actor_params]
        for param, grad in zip(self.actor_params, combined.split(sizes)):
            param.grad.add_(grad.view_as(param))
        cosine = pairwise_cosine(jacobian)
        log = {f"cos_{a}_{b}": cosine[i, j]
               for i, a in enumerate(Config.CHANNELS)
               for j, b in enumerate(Config.CHANNELS) if i < j}
        log |= {f"grad_{name}": norm for name, norm in zip(Config.CHANNELS, jacobian.norm(dim=1))}
        return log | {"combined_to_sum": combined.norm() / jacobian.sum(0).norm().clamp_min(1e-12)}
