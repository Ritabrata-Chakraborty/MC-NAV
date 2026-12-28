"""PPO with one critic per return stream; only the advantages connect critics and actor."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import config as Config
from src.env.observation import ACT_DIM, GRID_CHANNELS, STATE_DIM

Obs = dict[str, Tensor]
WIDTH = 256


def compute_gae(reward: Tensor, value: Tensor, last_value: Tensor, done: Tensor, gamma: float,
                gae_lambda: float) -> tuple[Tensor, Tensor]:
    """Advantages and returns over [T, N, C]. Every done is a terminal state."""
    carry = (~done).float().unsqueeze(-1)
    advantage, running = torch.zeros_like(reward), torch.zeros_like(last_value)
    following = last_value
    for t in reversed(range(len(reward))):
        delta = reward[t] + gamma * carry[t] * following - value[t]
        running = delta + gamma * gae_lambda * carry[t] * running
        advantage[t], following = running, value[t]
    return advantage, advantage + value


class Encoder(nn.Module):
    """Lidar image, wrapped around in azimuth, and state to WIDTH features."""

    def __init__(self, grid_shape: tuple[int, int]) -> None:
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(GRID_CHANNELS, 32, 3, stride=2),
                                    nn.Conv2d(32, 32, 3, stride=2), nn.Conv2d(32, 32, 3)])
        with torch.no_grad():
            size = self._convolve(torch.zeros(1, GRID_CHANNELS, *grid_shape)).shape[1]
        self.image = nn.Sequential(nn.Linear(size, WIDTH), nn.LayerNorm(WIDTH), nn.ELU())
        self.state = nn.Sequential(nn.Linear(STATE_DIM, 64), nn.LayerNorm(64), nn.ELU())
        self.trunk = nn.Sequential(nn.Linear(WIDTH + 64, WIDTH), nn.ELU(),
                                   nn.Linear(WIDTH, WIDTH), nn.ELU())

    def _convolve(self, x: Tensor) -> Tensor:
        # Half precision in this memory layout is four times faster on the lab's GPU.
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda):
            for conv in self.convs:
                x = torch.cat([x[..., -1:], x, x[..., :1]], -1)
                x = F.elu(conv(F.pad(x, (0, 0, 1, 1))))
        return x.float().flatten(1)

    def forward(self, obs: Obs) -> Tensor:
        image = self.image(self._convolve(obs["grid"].float()))
        return self.trunk(torch.cat([image, self.state(obs["state"])], 1))


class PPO(nn.Module):
    """Gaussian policy on [-1, 1]; the environment clips, so the mean is the greedy action."""

    def __init__(self, task: Config.TaskConfig, method: Config.MethodConfig,
                 ppo: Config.PPOConfig, device: str) -> None:
        super().__init__()
        self.ppo, self.method = ppo, method
        shape = tuple(side // task.pool for side in task.ray_grid)
        self.actor = nn.Sequential(Encoder(shape), nn.Linear(WIDTH, ACT_DIM))
        nn.init.orthogonal_(self.actor[1].weight, 0.01)
        nn.init.zeros_(self.actor[1].bias)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), math.log(ppo.init_std)))
        self.names = Config.CHANNELS if method.is_decomposed else ("total",)
        self.critics = nn.ModuleList(nn.Sequential(Encoder(shape), nn.Linear(WIDTH, 1))
                                     for _ in self.names)
        self.register_buffer("return_mean", torch.zeros(len(self.names)))
        self.register_buffer("return_std", torch.ones(len(self.names)))
        self.register_buffer("num_updates", torch.zeros(()))
        self.to(device, memory_format=torch.channels_last)
        self.lr = ppo.learning_rate
        self.optim = torch.optim.Adam(self.parameters(), lr=self.lr,
                                      fused=torch.device(device).type == "cuda")

    # ── Acting ───────────────────────────────────────────────────────────────
    def policy(self, obs: Obs) -> torch.distributions.Normal:
        std = self.log_std.exp().clamp_min(self.ppo.min_std)
        mean = self.actor(obs)
        return torch.distributions.Normal(mean, std.expand_as(mean), validate_args=False)

    def value(self, obs: Obs) -> Tensor:
        """Normalized values [B, C]."""
        return torch.cat([critic(obs) for critic in self.critics], 1)

    def raw_value(self, obs: Obs) -> Tensor:
        return self.value(obs) * self.return_std + self.return_mean

    # ── Learning ─────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _prepare(self, rollout: dict, last_obs: Obs) -> tuple[dict[str, Tensor], dict[str, float]]:
        ppo, reward = self.ppo, rollout["reward"]
        if not self.method.is_decomposed:
            reward = reward.sum(-1, keepdim=True)
        value = rollout["value"]
        advantage, returns = compute_gae(reward, value, self.raw_value(last_obs), rollout["done"],
                                         ppo.gamma, ppo.gae_lambda)
        flat = returns.flatten(0, 1)
        rate = max(0.01, 1 / (self.num_updates.item() + 1))
        self.num_updates += 1
        self.return_mean.lerp_(flat.mean(0), rate)
        self.return_std.lerp_(flat.std(0).clamp_min(1e-3), rate)
        explained = 1 - advantage.var((0, 1)) / returns.var((0, 1)).clamp_min(1e-6)
        total = advantage.sum(-1)
        data = {"action": rollout["action"], "mean": rollout["mean"], "logp": rollout["logp"],
                "adv": (total - total.mean()) / total.std().clamp_min(1e-6),
                "value": (value - self.return_mean) / self.return_std,
                "ret": (returns - self.return_mean) / self.return_std,
                "grid": rollout["grid"], "state": rollout["state"]}
        stats = {f"explained/{n}": v for n, v in zip(self.names, explained.tolist())}
        return {k: v.flatten(0, 1) for k, v in data.items()}, stats

    def update(self, rollout: dict, last_obs: Obs) -> dict[str, float]:
        """One PPO update; stops early if the policy has moved too far."""
        ppo = self.ppo
        data, stats = self._prepare(rollout, last_obs)
        old_std = self.log_std.detach().exp().clamp_min(ppo.min_std)
        count, logs, epochs = len(data["adv"]), [], 0
        for _ in range(ppo.epochs):
            order = torch.randperm(count, device=data["adv"].device)
            rows = [self._step({k: v[index] for k, v in data.items()}, old_std)
                    for index in order.chunk(ppo.minibatches)]
            logs += rows
            epochs += 1
            kl = torch.stack([row[0] for row in rows]).mean().item()
            self._adapt_lr(kl)
            if kl > 2 * ppo.target_kl:
                break
        means = torch.stack(logs).mean(0).tolist()
        names = ("kl", "actor_loss", "critic_loss", "clip_share", "grad_norm")
        return stats | dict(zip(names, means)) | {
            "lr": self.lr, "epochs": epochs, "std": old_std.mean().item()}

    def _adapt_lr(self, kl: float) -> None:
        low, high = self.ppo.lr_range
        if kl > 1.5 * self.ppo.target_kl:
            self.lr = max(low, self.lr / 1.3)
        elif kl < 0.6 * self.ppo.target_kl:
            self.lr = min(high, self.lr * 1.1)
        for group in self.optim.param_groups:
            group["lr"] = self.lr

    def _step(self, batch: dict[str, Tensor], old_std: Tensor) -> Tensor:
        ppo = self.ppo
        dist = self.policy(batch)
        ratio = (dist.log_prob(batch["action"]).sum(1) - batch["logp"]).exp()
        clipped = ratio.clamp(1 - ppo.clip_ratio, 1 + ppo.clip_ratio)
        actor_loss = -torch.min(batch["adv"] * ratio, batch["adv"] * clipped).mean()
        entropy = dist.entropy().sum(1).mean()

        value = self.value(batch)
        near = batch["value"] + (value - batch["value"]).clamp(-ppo.clip_ratio, ppo.clip_ratio)
        errors = [(v - batch["ret"]).square() for v in (value, near)]
        critic_loss = torch.max(*errors).mean(0).sum()

        self.optim.zero_grad(set_to_none=True)
        (actor_loss + critic_loss - ppo.entropy_coef * entropy).backward()
        actor_norm = nn.utils.clip_grad_norm_([*self.actor.parameters(), self.log_std],
                                              ppo.max_grad_norm)
        for critic in self.critics:  # each alone, so more critics do not shrink each other's steps
            nn.utils.clip_grad_norm_(critic.parameters(), ppo.max_grad_norm)
        self.optim.step()
        with torch.no_grad():
            old = torch.distributions.Normal(batch["mean"], old_std, validate_args=False)
            kl = torch.distributions.kl_divergence(old, dist).sum(1).mean()
            share = ((ratio - 1).abs() > ppo.clip_ratio).float().mean()
        return torch.stack([kl, actor_loss.detach(), critic_loss.detach(), share, actor_norm])

    def checkpoint(self) -> dict:
        return {"model": self.state_dict(), "optim": self.optim.state_dict(), "lr": self.lr}

    def restore(self, saved: dict) -> None:
        self.load_state_dict(saved["model"])
        self.optim.load_state_dict(saved["optim"])
        self.lr = saved["lr"]


@torch.no_grad()
def collect(env: "NavEnv", learner: PPO, obs: Obs) -> tuple[dict[str, Tensor], Obs]:  # noqa: F821
    """One rollout [T, N, ...] for PPO.update, and the observation to continue from."""
    rows: list[dict[str, Tensor]] = []
    for _ in range(learner.ppo.rollout_steps):
        dist = learner.policy(obs)
        action = dist.sample()
        step = env.step(action)
        rows.append({"grid": obs["grid"].half(), "state": obs["state"], "action": action,
                     "mean": dist.mean, "logp": dist.log_prob(action).sum(1),
                     "value": learner.raw_value(obs), "reward": step.reward, "done": step.done})
        obs = step.obs
    return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}, obs
