"""Combine per-objective actor gradients. Algorithms come from TorchJD."""

from torch import Tensor
from torchjd import aggregation

GRADIENT_METHODS = ("loss_sum", "pcgrad", "cagrad", "mgda", "upgrad", "config")


class GradientCombiner:
    """Map a [K, P] matrix of objective gradients to one [P] update direction."""

    def __init__(self, name: str) -> None:
        builders = {
            "loss_sum": aggregation.Sum,
            "pcgrad": aggregation.PCGrad,
            "cagrad": lambda: aggregation.CAGrad(c=0.5),
            "mgda": aggregation.MGDA,
            "upgrad": aggregation.UPGrad,
            "config": aggregation.ConFIG,
        }
        self.aggregator = builders[name]()
        # MGDA's solver reads back from the device at every iteration: 0.4 to 0.9 s a call on a
        # shared GPU. It only needs the [K, K] gramian, so give it one on the CPU (about 12 ms).
        self.is_solved_on_cpu = name == "mgda"
        # These average the objectives; the others sum them. Rescale to a sum so the
        # entropy bonus and gradient clipping mean the same thing for every method.
        self.is_mean_scaled = name in ("cagrad", "mgda", "upgrad")

    def __call__(self, jacobian: Tensor) -> Tensor:
        if self.is_solved_on_cpu:
            weights = self.aggregator.gramian_weighting((jacobian @ jacobian.T).cpu())
            direction = weights.to(jacobian.device) @ jacobian
        else:
            direction = self.aggregator(jacobian)
        return direction * jacobian.shape[0] if self.is_mean_scaled else direction


def pairwise_cosine(jacobian: Tensor) -> Tensor:
    """Return the [K, K] cosine similarity between objective gradients."""
    unit = jacobian / jacobian.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return unit @ unit.T
