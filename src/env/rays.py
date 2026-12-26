"""Ray casting and box distances as Warp kernels, on the GPU or the CPU.

Import this only after Isaac Sim has started, because Isaac brings its own Warp.
"""

import math
from contextlib import AbstractContextManager, nullcontext

import torch
import warp as wp
from torch import Tensor

wp.config.quiet = True
wp.init()
wp.set_module_options({"enable_backward": False})
MARGIN_M = 1e-3  # far above the rounding error of a distance in a 40 m room


@wp.kernel
def _box_gaps(points: wp.array2d(dtype=wp.vec3), center: wp.array2d(dtype=wp.vec3),
              half: wp.array2d(dtype=wp.vec3), gap: wp.array2d(dtype=wp.float32)) -> None:
    i, b = wp.tid()
    c, h = center[i, b], half[i, b]
    best = float(wp.inf)
    for p in range(points.shape[1]):
        q = points[i, p] - c
        out = wp.vec3(wp.max(wp.abs(q[0]) - h[0], 0.0), wp.max(wp.abs(q[1]) - h[1], 0.0),
                      wp.max(wp.abs(q[2]) - h[2], 0.0))
        best = wp.min(best, wp.length(out))
    gap[i, b] = best


@wp.func
def _inverse(x: wp.float32) -> wp.float32:
    if wp.abs(x) < 1e-8:
        return 1e8
    return 1.0 / x


@wp.kernel
def _trace(origin: wp.array(dtype=wp.vec3), direction: wp.array2d(dtype=wp.vec3),
           center: wp.array2d(dtype=wp.vec3), half: wp.array2d(dtype=wp.vec3),
           gap: wp.array2d(dtype=wp.float32), order: wp.array2d(dtype=wp.int32),
           reach_m: wp.float32, margin_m: wp.float32,
           hit: wp.array2d(dtype=wp.float32), box: wp.array2d(dtype=wp.int32)) -> None:
    i, r = wp.tid()
    o, d = origin[i], direction[i, r]
    inverse = wp.vec3(_inverse(d[0]), _inverse(d[1]), _inverse(d[2]))
    best, index = float(wp.inf), int(0)
    for k in range(order.shape[1]):
        # Nearest box first: no later box can be hit before its own distance.
        if gap[i, k] > wp.min(best, reach_m) + margin_m:
            break
        b = order[i, k]
        c, h = center[i, b], half[i, b]
        low = wp.cw_mul(c - h - o, inverse)
        high = wp.cw_mul(c + h - o, inverse)
        enter = wp.max(wp.min(low, high))
        leave = wp.min(wp.max(low, high))
        if leave >= enter and enter > 0.0 and enter < best:
            best, index = enter, b
    hit[i, r] = best
    box[i, r] = index


def _stream(like: Tensor) -> AbstractContextManager:
    """Run kernels in PyTorch's own GPU queue, so both see each other's results in order."""
    if like.device.type != "cuda":
        return nullcontext()
    return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(like.device)))


def _array(x: Tensor, dtype: type) -> wp.array:
    return wp.from_torch(x.contiguous(), dtype=dtype)


def box_gaps(points: Tensor, center: Tensor, half: Tensor) -> Tensor:
    """Distance [N, B] from the closest of the points [N, P, 3] to every box, 0 inside."""
    gap = torch.empty(center.shape[:2], device=center.device)
    with _stream(center):
        wp.launch(_box_gaps, dim=gap.shape, device=wp.device_from_torch(gap.device),
                  inputs=[_array(x, wp.vec3) for x in (points, center, half)],
                  outputs=[wp.from_torch(gap)])
    return gap


def trace(origin: Tensor, direction: Tensor, center: Tensor, half: Tensor,
          reach_m: float = math.inf, gap: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """First hit distance and box index [N, R] of rays from origin [N, 3] along unit [N, R, 3].

    Boxes are axis aligned [N, B, 3]. A miss is inf, and boxes beyond reach_m may count as missed.
    Boxes around the origin are ignored. gap is box_gaps from the origin, if known already.
    """
    if gap is None:
        gap = box_gaps(origin[:, None], center, half)
    gap, order = gap.sort(1)
    hit = torch.empty(direction.shape[:2], device=origin.device)
    box = torch.empty(direction.shape[:2], device=origin.device, dtype=torch.int32)
    with _stream(origin):
        wp.launch(_trace, dim=hit.shape, device=wp.device_from_torch(hit.device),
                  inputs=[*(_array(x, wp.vec3) for x in (origin, direction, center, half)),
                          _array(gap, wp.float32), _array(order.int(), wp.int32),
                          reach_m, MARGIN_M],
                  outputs=[wp.from_torch(hit), wp.from_torch(box)])
    return hit, box.long()
