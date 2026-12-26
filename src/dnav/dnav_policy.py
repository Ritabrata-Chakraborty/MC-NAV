"""D-NAV's released network, rebuilt without TorchRL so its checkpoint loads directly."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ACTION_LIMIT = 2.0  # m/s per axis, from D-NAV's ppo.yaml


def make_mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for n_in, n_out in zip(sizes, sizes[1:]):
        layers += [nn.Linear(n_in, n_out), nn.LeakyReLU(), nn.LayerNorm(n_out)]
    return nn.Sequential(*layers)


class DNavPolicy(nn.Module):
    """Greedy D-NAV actor; module names match the checkpoint keys."""

    def __init__(self) -> None:
        super().__init__()
        self.his_inv_depth_encoder = nn.Sequential(
            nn.Conv2d(2, 16, (5, 3), padding=(2, 1)), nn.ELU())
        self.point_encoder = make_mlp([3, 3, 32, 8])
        self.diff_mlp = make_mlp([16, 32, 64, 8])
        self.lidar_feature_extractor = nn.Sequential(
            nn.Conv2d(16, 16, (5, 3), stride=(2, 1), padding=(2, 1)), nn.ELU(),
            nn.Conv2d(16, 16, (5, 3), stride=(2, 2), padding=(2, 1)), nn.ELU(),
            nn.Flatten(), nn.Linear(432, 128), nn.LayerNorm(128))
        self.final_mlp = make_mlp([152, 256, 128])
        self.alpha_layer = nn.Linear(128, 3)
        self.beta_layer = nn.Linear(128, 3)

    @classmethod
    def from_checkpoint(cls, path: Path, device: str) -> "DNavPolicy":
        raw = torch.load(path, map_location=device, weights_only=True)
        state = {k.replace("actor.module.0.module.", ""): v for k, v in raw.items()
                 if not k.startswith(("critic", "value_norm", "gae"))}
        policy = cls().to(device)
        policy.load_state_dict(state, strict=True)
        return policy.eval()

    def _encode_points(self, points: Tensor) -> Tensor:
        return self.point_encoder(points).max(dim=1).values

    @torch.no_grad()
    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        """Return the mean velocity command in the goal frame [N, 3], m/s."""
        depth = self.lidar_feature_extractor(self.his_inv_depth_encoder(obs["his_depth"]))
        now, pre = self._encode_points(obs["now_points"]), self._encode_points(obs["pre_points"])
        delta = self.diff_mlp(torch.cat([now, pre], -1))
        feature = self.final_mlp(torch.cat([depth, now, delta, obs["state"]], -1))
        alpha = 1 + F.softplus(self.alpha_layer(feature)) + 1e-6
        beta = 1 + F.softplus(self.beta_layer(feature)) + 1e-6
        return (2 * alpha / (alpha + beta) - 1) * ACTION_LIMIT
