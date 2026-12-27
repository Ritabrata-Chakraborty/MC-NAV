"""Auxiliary imitation of safely achieved future goals on recent PPO experience."""

import torch


def relabel(rollout: dict, radius: float) -> tuple[dict, torch.Tensor] | None:
    """Sample same-episode prefixes and replay actions toward achieved positions."""
    position, frame, clearance = rollout["position"], rollout["frame"], rollout["clearance"]
    ticks, drones = clearance.shape
    device = position.device
    t = torch.randint(ticks - 1, (512,), device=device)
    future = t + 1 + (torch.rand(len(t), device=device) * (ticks - 1 - t)).long()
    i = torch.randint(drones, (len(t),), device=device)
    barrier = (rollout["done"] | (clearance < 0.20)).long().cumsum(0)
    previous = torch.cat([torch.zeros_like(barrier[:1]), barrier], 0)
    goal = position[future, i] - position[t, i]
    distance = goal.norm(dim=1)
    valid = (previous[future, i] == previous[t, i]) & (distance > radius + 0.10)
    if not valid.any():
        return None
    t, i, goal, distance = t[valid], i[valid], goal[valid], distance[valid]
    obs = {key: values[t, i] for key, values in rollout["obs"].items()}
    # Keep the recorded sensor frame and body-frame action. Only goal features change.
    obs["state"][:, :3] = (frame[t, i] @ goal.unsqueeze(-1)).squeeze(-1) / distance[:, None]
    obs["state"][:, 3] = goal[:, :2].norm(dim=1) / 10
    obs["state"][:, 4] = goal[:, 2] / 10
    return obs, rollout["action"][t, i]


def replay(learner, rollout: dict, radius: float) -> dict[str, float]:
    """Apply a small, bounded actor-only update outside the captured PPO optimizer."""
    batch = relabel(rollout, radius)
    if batch is None:
        return {"hindsight_samples": 0, "hindsight_loss": 0.0}
    obs, action = batch
    loss = -learner.policy(obs).log_prob(action).mean()
    params = learner.actor_params
    gradients = torch.autograd.grad(loss, params)
    norm = torch.stack([g.norm() for g in gradients]).norm()
    if not torch.isfinite(norm):
        raise FloatingPointError("non-finite hindsight gradient")
    with torch.no_grad():
        scale = 0.002 / norm.clamp_min(1)
        for param, gradient in zip(params, gradients):
            param.sub_(scale * gradient)
    return {"hindsight_samples": len(action), "hindsight_loss": loss.item()}
