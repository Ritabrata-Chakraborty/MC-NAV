"""PPO with one or more critics. Critics reach the actor only through the advantages.

Reward streams are the channels (split methods) or their sum. Each stream has one or more critics,
whose mean is the baseline of that stream.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import config as Config
from src.env.nav_env import NavEnv
from src.env.observation import ACT_DIM, GRID_CHANNELS, STATE_DIM

Obs = dict[str, Tensor]
WIDTH = 256


# ── Advantages ───────────────────────────────────────────────────────────────
def compute_gae(reward: Tensor, value: Tensor, last_value: Tensor, done: Tensor, gamma: Tensor,
                gae_lambda: float) -> tuple[Tensor, Tensor]:
    """Advantages and returns over [T, N, K], one discount per stream [K]. Every done is a
    terminal state."""
    carry = (~done).float().unsqueeze(-1)
    advantage, running = torch.zeros_like(reward), torch.zeros_like(last_value)
    following = last_value
    for t in reversed(range(len(reward))):
        delta = reward[t] + gamma * carry[t] * following - value[t]
        running = delta + gamma * gae_lambda * carry[t] * running
        advantage[t], following = running, value[t]
    return advantage, advantage + value


def project_conflicts(grads: list[Tensor], rng: torch.Generator) -> tuple[Tensor, float]:
    """PCGrad: remove from each gradient what opposes another one, then add them. Also returns the
    share of pairs that conflict."""
    pairs = [(i, j) for i in range(len(grads)) for j in range(i)]
    share = sum(bool(grads[i] @ grads[j] < 0) for i, j in pairs) / len(pairs)
    total = torch.zeros_like(grads[0])
    for i, grad in enumerate(grads):
        grad = grad.clone()
        for j in torch.randperm(len(grads), generator=rng).tolist():
            if j != i:
                along = grad @ grads[j]
                grad -= along.clamp_max(0) / (grads[j] @ grads[j]).clamp_min(1e-12) * grads[j]
        total += grad
    return total, share


# ── Networks ─────────────────────────────────────────────────────────────────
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


# ── Learner ──────────────────────────────────────────────────────────────────
class PPO(nn.Module):
    """Gaussian policy on [-1, 1]; the environment clips, so the mean is the greedy action."""

    def __init__(self, task: Config.TaskConfig, method: Config.MethodConfig, ppo: Config.PPOConfig,
                 device: str, seed: int = 0) -> None:
        super().__init__()
        self.task, self.ppo, self.method = task, ppo, method
        shape = tuple(side // task.pool for side in task.ray_grid)
        # Every network and random stream has its own seed. Runs with the same seed therefore share
        # the actor, the noise and the minibatches, whatever their critics.
        torch.manual_seed(1000 * seed)
        self.actor = nn.Sequential(Encoder(shape), nn.Linear(WIDTH, ACT_DIM))
        nn.init.orthogonal_(self.actor[1].weight, 0.01)
        nn.init.zeros_(self.actor[1].bias)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), math.log(ppo.init_std)))

        self.streams = Config.CHANNELS if method.is_split else ("total",)
        self.critic_names = [name if method.ensemble == 1 else f"{name}_{k + 1}"
                             for name in self.streams for k in range(method.ensemble)]
        self.critics = nn.ModuleList()
        for k in range(len(self.critic_names)):
            torch.manual_seed(1000 * seed + k + 1)
            self.critics.append(nn.Sequential(Encoder(shape), nn.Linear(WIDTH, 1)))

        streams, critics, channels = map(len, (self.streams, self.critics, Config.CHANNELS))
        gammas = method.gammas or (ppo.gamma,) * streams
        if len(gammas) != streams:
            raise ValueError("gammas must have one entry per channel")
        self.register_buffer("gammas", torch.tensor(gammas))
        self.register_buffer("return_mean", torch.zeros(critics))
        self.register_buffer("return_std", torch.ones(critics))
        self.register_buffer("num_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("reward_weight", torch.ones(channels))  # set by train.py --replay
        self.register_buffer("weight", torch.ones(streams))  # of the advantages, for is_adaptive
        self.register_buffer("size", torch.ones(streams))
        self.register_buffer("size_at_start", torch.ones(streams))
        self.to(device, memory_format=torch.channels_last)

        self.actor_params = [*self.actor.parameters(), self.log_std]
        self.lr, is_cuda = ppo.actor_lr, torch.device(device).type == "cuda"
        self.actor_optim = torch.optim.Adam(self.actor_params, lr=self.lr, fused=is_cuda)
        self.critic_optim = torch.optim.Adam(self.critics.parameters(), lr=ppo.critic_lr,
                                             fused=is_cuda)
        self.rng = {name: torch.Generator(where).manual_seed(1000 * seed + 100 + k)
                    for k, (name, where) in enumerate((("noise", device), ("batches", device),
                                                       ("hindsight", device), ("order", "cpu")))}

    # ── Acting ───────────────────────────────────────────────────────────────
    def policy(self, obs: Obs) -> torch.distributions.Normal:
        std = self.log_std.exp().clamp_min(self.ppo.min_std)
        mean = self.actor(obs)
        return torch.distributions.Normal(mean, std.expand_as(mean), validate_args=False)

    def value(self, obs: Obs) -> Tensor:
        """Normalized value of every critic [B, C]."""
        return torch.cat([critic(obs) for critic in self.critics], 1)

    def raw_value(self, obs: Obs) -> Tensor:
        return self.value(obs) * self.return_std + self.return_mean

    # ── Preparing an update ──────────────────────────────────────────────────
    def _baseline(self, value: Tensor) -> Tensor:
        """Mean over the critics of each stream, [..., C] to [..., K]."""
        return value.unflatten(-1, (len(self.streams), self.method.ensemble)).mean(-1)

    @torch.no_grad()
    def _prepare(self, rollout: dict, last_obs: Obs) -> tuple[dict[str, Tensor], dict[str, float]]:
        """Flat training data and value diagnostics from a rollout."""
        reward, value = rollout["reward"] * self.reward_weight, rollout["value"]
        if not self.method.is_split:
            reward = reward.sum(-1, keepdim=True)
        baseline = self._baseline(value)
        advantage, returns = compute_gae(reward, baseline, self._baseline(self.raw_value(last_obs)),
                                         rollout["done"], self.gammas, self.ppo.gae_lambda)
        target = returns.repeat_interleave(self.method.ensemble, -1)
        stats = self._value_stats(value, target, baseline, returns)
        self.num_updates += 1
        self._rescale_values(target.flatten(0, 1))

        weighted = advantage * self.weight
        stats |= {f"weight/{name}": w for name, w in zip(self.streams, self.weight.tolist())}
        size = advantage.std((0, 1))
        stats |= {f"advantage_std/{name}": s for name, s in zip(self.streams, size.tolist())}
        self._adapt_weights(size)
        spread = weighted.sum(-1).std().clamp_min(1e-6)
        if not self.method.is_projected:
            weighted = weighted.sum(-1, keepdim=True)
        data = {key: rollout[key] for key in ("grid", "state", "action", "mean", "logp")}
        data |= {"adv": (weighted - weighted.mean((0, 1))) / spread,
                 "value": (value - self.return_mean) / self.return_std,
                 "ret": (target - self.return_mean) / self.return_std}
        return {k: v.flatten(0, 1) for k, v in data.items()}, stats

    def _value_stats(self, value: Tensor, target: Tensor, baseline: Tensor,
                     returns: Tensor) -> dict[str, float]:
        """Mean value, mean error and explained variance of every critic and of their sum."""
        value = torch.cat([value, baseline.sum(-1, keepdim=True)], -1)
        target = torch.cat([target, returns.sum(-1, keepdim=True)], -1)
        error = target - value
        rows = {"value": value.mean((0, 1)), "value_error": error.abs().mean((0, 1)),
                "explained": 1 - error.var((0, 1)) / target.var((0, 1)).clamp_min(1e-6)}
        return {f"{key}/{name}": x for key, row in rows.items()
                for name, x in zip((*self.critic_names, "sum"), row.tolist())}

    def _rescale_values(self, target: Tensor) -> None:
        """Follow the returns' scale and correct the output layers to keep predictions (PopArt)."""
        rate = max(0.01, 1 / self.num_updates.item())
        old_mean, old_std = self.return_mean.clone(), self.return_std.clone()
        self.return_mean.lerp_(target.mean(0), rate)
        self.return_std.lerp_(target.std(0).clamp_min(1e-3), rate)
        for k, critic in enumerate(self.critics):
            critic[1].weight.mul_(old_std[k] / self.return_std[k])
            critic[1].bias.mul_(old_std[k]).add_(old_mean[k] - self.return_mean[k])
            critic[1].bias.div_(self.return_std[k])

    def _adapt_weights(self, size: Tensor) -> None:
        """Set the channel weights of the next update from the running size of the advantages."""
        if not self.method.is_adaptive:
            return
        count = self.num_updates.item()
        self.size.lerp_(size, max(Config.ADAPT_RATE, 1 / count))
        if count == Config.ADAPT_START:
            self.size_at_start.copy_(self.size)
        if count >= Config.ADAPT_START:
            ratio = self.size_at_start / self.size.clamp_min(1e-6)
            ratio = ratio / ratio.log().mean().exp()  # a common factor would not change the policy
            self.weight.copy_(ratio.clamp(*Config.ADAPT_LIMITS))

    # ── Updating ─────────────────────────────────────────────────────────────
    def update(self, rollout: dict, last_obs: Obs, extra: Obs | None = None) -> dict[str, float]:
        """One PPO update; the actor stops early if it moved too far. extra: see hindsight.py."""
        ppo = self.ppo
        data, stats = self._prepare(rollout, last_obs)
        old_std = self.log_std.detach().exp().clamp_min(ppo.min_std)
        count, actor_logs, critic_logs, epochs, is_moving = len(data["adv"]), [], [], 0, True
        for _ in range(ppo.epochs):
            order = torch.randperm(count, generator=self.rng["batches"], device=old_std.device)
            rows = []
            for index in order.chunk(ppo.minibatches):
                batch = {key: x[index] for key, x in data.items()}
                critic_logs.append(self._critic_step(batch))
                if is_moving:
                    rows.append(self._actor_step(batch, old_std, extra))
            if is_moving:
                actor_logs += rows
                epochs += 1
                kl = torch.stack([row[0] for row in rows]).mean().item()
                self._adapt_lr(kl)
                is_moving = kl <= 2 * ppo.target_kl
        names = ("kl", "actor_loss", "entropy", "clip_share", "actor_grad", "conflicts",
                 "hindsight_loss")
        stats |= dict(zip(names, torch.stack(actor_logs).mean(0).tolist()))
        losses = torch.stack(critic_logs).mean(0).tolist()
        stats |= {f"critic_loss/{name}": x for name, x in zip(self.critic_names, losses)}
        return stats | {"actor_lr": self.lr, "actor_epochs": epochs, "std": old_std.mean().item(),
                        "hindsight_samples": len(extra["state"]) if extra else 0}

    def _adapt_lr(self, kl: float) -> None:
        low, high = self.ppo.actor_lr_range
        if kl > 1.5 * self.ppo.target_kl:
            self.lr = max(low, self.lr / 1.3)
        elif kl < 0.6 * self.ppo.target_kl:
            self.lr = min(high, self.lr * 1.1)
        for group in self.actor_optim.param_groups:
            group["lr"] = self.lr

    def _critic_step(self, batch: dict[str, Tensor]) -> Tensor:
        """Returns the loss of each critic [C]."""
        limit = self.ppo.clip_ratio
        value = self.value(batch)
        near = batch["value"] + (value - batch["value"]).clamp(-limit, limit)
        loss = torch.max(*((v - batch["ret"]).square() for v in (value, near))).mean(0)
        self.critic_optim.zero_grad(set_to_none=True)
        loss.sum().backward()
        for critic in self.critics:  # each alone, so more critics do not shrink each other's steps
            nn.utils.clip_grad_norm_(critic.parameters(), self.ppo.max_grad_norm)
        self.critic_optim.step()
        return loss.detach()

    def _actor_step(self, batch: dict[str, Tensor], old_std: Tensor, extra: Obs | None) -> Tensor:
        ppo = self.ppo
        dist = self.policy(batch)
        ratio = (dist.log_prob(batch["action"]).sum(1) - batch["logp"]).exp()[:, None]
        clipped = ratio.clamp(1 - ppo.clip_ratio, 1 + ppo.clip_ratio)
        losses = -torch.min(batch["adv"] * ratio, batch["adv"] * clipped).mean(0)  # per stream
        entropy, hindsight, conflicts = dist.entropy().sum(1).mean(), ratio.new_zeros(()), 0.0
        if extra:
            hindsight = (self.actor(extra) - extra["target"]).square().mean()
        side_loss = ppo.hindsight_coef * hindsight - ppo.entropy_coef * entropy

        self.actor_optim.zero_grad(set_to_none=True)
        if self.method.is_projected:
            grads = [torch.cat([g.flatten() for g in torch.autograd.grad(
                loss, self.actor_params, retain_graph=True)]) for loss in losses]
            grad, conflicts = project_conflicts(grads, self.rng["order"])
            side_loss.backward()
            sizes = [p.numel() for p in self.actor_params]
            for param, part in zip(self.actor_params, grad.split(sizes)):
                part = torch.empty_like(param).copy_(part.view_as(param))  # keeps the memory layout
                param.grad = part if param.grad is None else param.grad.add_(part)
        else:
            (losses.sum() + side_loss).backward()
        norm = nn.utils.clip_grad_norm_(self.actor_params, ppo.max_grad_norm)
        self.actor_optim.step()
        with torch.no_grad():
            old = torch.distributions.Normal(batch["mean"], old_std, validate_args=False)
            kl = torch.distributions.kl_divergence(old, dist).sum(1).mean()
            share = ((ratio - 1).abs() > ppo.clip_ratio).float().mean()
        return torch.stack([kl, losses.sum().detach(), entropy.detach(), share, norm,
                            norm.new_tensor(conflicts), hindsight.detach()])

    # ── Resuming ─────────────────────────────────────────────────────────────
    def checkpoint(self) -> dict:
        return {"model": self.state_dict(), "actor_optim": self.actor_optim.state_dict(),
                "critic_optim": self.critic_optim.state_dict(), "lr": self.lr,
                "rng": {name: rng.get_state() for name, rng in self.rng.items()}}

    def restore(self, saved: dict) -> None:
        self.load_state_dict(saved["model"])
        self.actor_optim.load_state_dict(saved["actor_optim"])
        self.critic_optim.load_state_dict(saved["critic_optim"])
        self.lr = saved["lr"]
        for name, state in saved["rng"].items():
            self.rng[name].set_state(state.cpu())


@torch.no_grad()
def collect(env: NavEnv, learner: PPO, obs: Obs) -> tuple[dict[str, Tensor], Obs]:
    """One rollout [T, N, ...] for PPO.update, and the observation to continue from."""
    rows: list[dict[str, Tensor]] = []
    for _ in range(learner.ppo.rollout_steps):
        dist = learner.policy(obs)
        noise = torch.randn(dist.mean.shape, generator=learner.rng["noise"], device=env.device)
        action = dist.mean + dist.stddev * noise
        where = {"pos": env.drones.state[0], "goal": env.goal.clone(), "frame": env.frame.clone()}
        step = env.step(action)
        rows.append({"grid": obs["grid"].half(), "state": obs["state"], "action": action,
                     "mean": dist.mean, "logp": dist.log_prob(action).sum(1),
                     "value": learner.raw_value(obs), "reward": step.reward, "done": step.done,
                     "gap_m": env.gap_m.clone(), **where})
        obs = step.obs
    return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}, obs
