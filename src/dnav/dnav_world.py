"""D-NAV's obstacles and lidar observation as batched tensors (no simulator calls).

Follows external/D-NAV env_train_dyna_lidar.py, including quirks its checkpoint was
trained with. The PhysX lidar is replaced by exact ray casting on the same shapes.
"""

import math

import numpy as np
import torch
from torch import Tensor

HALF_MAP_M = 22.0
MAP_HEIGHT_M = 4.5
SENSE_RANGE_M = 4.0
MIN_RANGE_M = 0.2
H_BINS, V_BINS, BLOCK_BINS = 36, 6, 6
MIN_ELEVATION, MAX_ELEVATION = math.radians(-10), math.radians(40)
NUM_POINTS = 16
NEAR_BOXES, NEAR_CYLINDERS = 40, 16


# ── Rotations (w, x, y, z) ───────────────────────────────────────────────────
def quat_to_matrix(q: Tensor) -> Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], -1).unflatten(-1, (3, 3))


def quat_multiply(a: Tensor, b: Tensor) -> Tensor:
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


# ── Obstacles ────────────────────────────────────────────────────────────────
def make_static_boxes(count: int, seed: int,
                      half_map: float = HALF_MAP_M) -> tuple[np.ndarray, np.ndarray]:
    """Centers and half sizes of the pillars, using D-NAV's placement rule."""
    rng = np.random.RandomState(seed)
    edges, probs = [1.0, 1.5, 2.0, 4.0, 6.0], [0.1, 0.15, 0.20, 0.55]
    pixels = round(2 * half_map / 0.1)
    placed: list[tuple[int, int, int, int]] = []
    heights = []
    for _ in range(count):
        level = rng.choice(4, p=probs)
        heights.append(round(rng.uniform(edges[level], edges[level + 1]), 1))
        for _ in range(100_000):
            w, l = (int(rng.choice([4, 8])) for _ in range(2))
            x = min(int(rng.choice(np.arange(0, pixels, 4))), pixels - w)
            y = min(int(rng.choice(np.arange(0, pixels, 4))), pixels - l)
            is_clear = True
            for xp, yp, _, _ in placed:
                dx, dy = abs(xp - x) - w, abs(yp - y) - l
                if not (dx < 0 and dy < 0) and 2 <= math.hypot(dx, dy) <= 10:
                    is_clear = False
                    break
            if is_clear:
                break
        placed.append((x, y, w, l))
    p, h = np.array(placed, dtype=float).reshape(-1, 4) * 0.1, np.array(heights)
    center = np.stack([p[:, 0] + p[:, 2] / 2 - half_map,
                       p[:, 1] + p[:, 3] / 2 - half_map, h / 2], -1)
    return center, np.stack([p[:, 2] / 2, p[:, 3] / 2, h / 2], -1)


class DNavWorld:
    """Static pillars plus moving boxes and cylinders shared by all drones."""

    def __init__(self, num_static: int, num_dynamic: int, rotate_fraction: float,
                 speed_range: tuple[float, float], seed: int, device: str,
                 half_map: float = HALF_MAP_M) -> None:
        self.device, self.dt_s, self.half_map = device, 0.05, half_map
        self.rng = torch.Generator(device).manual_seed(seed)
        self.speed_range = speed_range
        center, half = make_static_boxes(num_static, seed, half_map)
        self.static_pos = torch.tensor(center, dtype=torch.float, device=device)
        self.static_half = torch.tensor(half, dtype=torch.float, device=device)

        per_kind = num_dynamic // 16
        self.num_dynamic = per_kind * 16
        self.num_rotating = int(self.num_dynamic * rotate_fraction)
        self.num_boxes = self.num_dynamic // 2
        sizes = []
        for k in range(8):  # one dimension grows with k; the other stays 0.375 m
            long, short = (k + 1) * 0.375, 0.375
            size = (long, short) if k % 2 == 0 else (short, long)
            sizes += [(*size, 6.0 if k == 1 else 4.0)] * per_kind
        for k in range(8):
            sizes += [((k + 1) * 0.125, (k + 1) * 0.125, 5.0)] * per_kind
        self.dyn_half = torch.tensor(sizes, dtype=torch.float, device=device).view(-1, 3) / 2
        self.dyn_origin = self._scatter_origins(np.random.RandomState(seed + 1))
        self.dyn_pos = self.dyn_origin.clone()
        self.dyn_quat = torch.tensor([1.0, 0, 0, 0], device=device).repeat(self.num_dynamic, 1)
        self.dyn_goal, self.dyn_vel = torch.zeros_like(self.dyn_pos), torch.zeros_like(self.dyn_pos)
        rate = self._rand(self.num_dynamic)
        rate = torch.where(rate < 0.5, rate - 1, rate)
        axis = torch.randint(0, 3, (self.num_dynamic,), generator=self.rng, device=device)
        self.spin = torch.nn.functional.one_hot(axis, 3) * rate[:, None]
        self.step_count = 0

    def _rand(self, *shape: int) -> Tensor:
        return torch.rand(*shape, generator=self.rng, device=self.device)

    def _scatter_origins(self, rng: np.random.RandomState) -> Tensor:
        """Spread origins evenly, relaxing the spacing when a spot is hard to find."""
        if self.num_dynamic == 0:
            return torch.zeros(0, 3, device=self.device)
        spacing = 2 * math.sqrt(self.half_map**2 / self.num_dynamic)
        placed: list[np.ndarray] = []
        for i in range(self.num_dynamic):
            gap, tries = spacing, 0
            while True:
                xy = rng.uniform(-self.half_map, self.half_map, 2)
                z = rng.uniform(0, MAP_HEIGHT_M) if i < self.num_boxes else 2.5
                if all(np.hypot(*(xy - q[:2])) > gap for q in placed):
                    break
                tries += 1
                if tries % 500 == 0:
                    gap *= 0.8
            placed.append(np.array([*xy, z]))
        return torch.tensor(np.array(placed), dtype=torch.float, device=self.device)

    def move(self) -> None:
        """Advance moving obstacles by one control step."""
        if self.num_dynamic == 0:
            return
        is_near = (self.dyn_pos - self.dyn_goal).norm(dim=1) < 0.5
        if self.step_count == 0:
            is_near[:] = True
        spread = torch.tensor([10.0, 10.0, 9.0], device=self.device)
        local = self._rand(self.num_dynamic, 3) * spread - 5
        goal = torch.where(is_near[:, None], self.dyn_origin + local, self.dyn_goal)
        goal[:, :2] = goal[:, :2].clamp(-self.half_map, self.half_map)
        goal[:, 2] = goal[:, 2].clamp(0, MAP_HEIGHT_M)
        goal[self.num_boxes:, 2] = 2.5
        self.dyn_goal = goal
        if self.step_count % int(2.0 / self.dt_s) == 0:
            low, high = self.speed_range
            speed = low + (high - low) * self._rand(self.num_dynamic, 1)
            heading = goal - self.dyn_pos
            self.dyn_vel = speed * heading / heading.norm(dim=1, keepdim=True).clamp_min(1e-6)
        n = self.num_rotating
        self.dyn_pos[n:] += self.dyn_vel[n:] * self.dt_s
        if n:
            roll, pitch, yaw = (self.spin[:n] * self.dt_s / 2).unbind(-1)
            zero = torch.zeros_like(roll)
            qz = torch.stack([yaw.cos(), zero, zero, yaw.sin()], -1)
            qy = torch.stack([pitch.cos(), zero, pitch.sin(), zero], -1)
            qx = torch.stack([roll.cos(), roll.sin(), zero, zero], -1)
            delta = quat_multiply(qz, quat_multiply(qy, qx))
            quat = quat_multiply(self.dyn_quat[:n], delta)
            self.dyn_quat[:n] = quat / quat.norm(dim=1, keepdim=True)
        self.step_count += 1

    # ── Geometry queries ─────────────────────────────────────────────────────
    def _boxes(self) -> tuple[Tensor, Tensor, Tensor]:
        n = self.num_boxes
        eye = torch.eye(3, device=self.device).expand(len(self.static_pos), 3, 3)
        return (torch.cat([self.static_pos, self.dyn_pos[:n]]),
                torch.cat([self.static_half, self.dyn_half[:n]]),
                torch.cat([eye, quat_to_matrix(self.dyn_quat[:n])]))

    def _distances(self, point: Tensor, boxes: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        """Signed distances [N, boxes] and [N, cylinders]; negative means inside."""
        pos, half, rot = boxes
        local = torch.einsum("bji,nbj->nbi", rot, point[:, None] - pos)
        q = local.abs() - half
        boxes = q.clamp_min(0).norm(dim=-1) + q.max(-1).values.clamp_max(0)
        n = self.num_boxes
        rel = point[:, None] - self.dyn_pos[n:]
        q = torch.stack([rel[..., :2].norm(dim=-1) - self.dyn_half[n:, 0],
                         rel[..., 2].abs() - self.dyn_half[n:, 2]], -1)
        return boxes, q.clamp_min(0).norm(dim=-1) + q.max(-1).values.clamp_max(0)

    def clearance(self, point: Tensor) -> Tensor:
        """True distance from each point to the nearest obstacle surface."""
        boxes, cylinders = self._distances(point, self._boxes())
        return torch.cat([boxes, cylinders], -1).min(-1).values

    def raycast(self, origin: Tensor, direction: Tensor, max_range: float = math.inf) -> Tensor:
        """Hit distance [N, R] from origin [N, 3] along unit direction [N, R, 3].

        Hits beyond max_range may be missed; a finite value is faster.
        """
        boxes = self._boxes()
        size = 32 if math.isinf(max_range) else 128
        return torch.cat([self._raycast(o, d, boxes, max_range)
                          for o, d in zip(origin.split(size), direction.split(size))])

    def _raycast(self, origin: Tensor, direction: Tensor, boxes: tuple[Tensor, ...],
                 max_range: float) -> Tensor:
        far = torch.tensor(float("inf"), device=self.device)
        dz = direction[..., 2]
        hit = torch.where(dz < -1e-6, -origin[:, None, 2] / dz.clamp_max(-1e-6), far)  # ground
        box_dist, cyl_dist = self._distances(origin, boxes)
        num_boxes = min(NEAR_BOXES, box_dist.shape[1])
        num_cylinders = min(NEAR_CYLINDERS, cyl_dist.shape[1])
        if not math.isinf(max_range):  # only as many as the most crowded drone has in range
            none = torch.zeros((), dtype=torch.long, device=self.device)
            counts = torch.stack([
                (box_dist <= max_range).sum(1).amax(),
                (cyl_dist <= max_range).sum(1).amax() if num_cylinders else none]).tolist()
            num_boxes = min(num_boxes, max(counts[0], 1))
            num_cylinders = min(num_cylinders, counts[1])

        pos, half, rot = boxes
        near = box_dist.topk(num_boxes, largest=False).indices
        rot = rot[near]
        o = torch.einsum("nbji,nbj->nbi", rot, origin[:, None] - pos[near])[:, None]
        d = torch.einsum("nbji,nrj->nrbi", rot, direction)
        inv = 1 / torch.where(d.abs() < 1e-8, torch.full_like(d, 1e-8), d)
        a, b = (-half[near][:, None] - o) * inv, (half[near][:, None] - o) * inv
        enter, leave = torch.minimum(a, b).amax(-1), torch.maximum(a, b).amin(-1)
        hit = torch.minimum(hit, torch.where((leave >= enter) & (enter > 0), enter, far).amin(-1))

        if num_cylinders:
            near = cyl_dist.topk(num_cylinders, largest=False).indices
            rel = (origin[:, None] - self.dyn_pos[self.num_boxes:][near])[:, None]
            size = self.dyn_half[self.num_boxes:][near][:, None]
            dxy = direction[:, :, None, :2]
            qa = (dxy**2).sum(-1).clamp_min(1e-9)
            qb = (rel[..., :2] * dxy).sum(-1)
            disc = qb**2 - qa * ((rel[..., :2] ** 2).sum(-1) - size[..., 0] ** 2)
            t = (-qb - disc.clamp_min(0).sqrt()) / qa
            is_level = (rel[..., 2] + t * dz[..., None]).abs() <= size[..., 2]
            is_hit = (disc > 0) & (t > 0) & is_level
            hit = torch.minimum(hit, torch.where(is_hit, t, far).amin(-1))
        return hit


# ── Observation ──────────────────────────────────────────────────────────────
class DNavObserver:
    """Builds D-NAV's depth grids, salient point sets and goal-frame state."""

    def __init__(self, num_envs: int, elevation_deg: tuple[float, float], device: str) -> None:
        azimuth = torch.deg2rad(torch.arange(-180.0, 180.0, 2.0, device=device))
        elevation = torch.deg2rad(torch.linspace(*elevation_deg, 26, device=device))
        az, el = torch.meshgrid(azimuth, elevation, indexing="ij")
        rays = torch.stack([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()], -1)
        self.rays = rays.view(-1, 3)
        self.prev_points = torch.zeros(num_envs, len(self.rays), 3, device=device)
        self.prev_mask = torch.zeros(num_envs, len(self.rays), dtype=torch.bool, device=device)
        self.prev_pos = torch.zeros(num_envs, 3, device=device)
        self.is_new = torch.ones(num_envs, dtype=torch.bool, device=device)

    @staticmethod
    def _bin(points: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Nearest distance per angular cell, plus the in-view mask and azimuth block."""
        dist = points.norm(dim=-1).clamp_min(1e-6)
        azimuth = torch.atan2(points[..., 1], points[..., 0])
        elevation = torch.asin((points[..., 2] / dist).clamp(-1, 1))
        mask = mask & (elevation >= MIN_ELEVATION) & (elevation <= MAX_ELEVATION)
        h = ((azimuth + math.pi) / (2 * math.pi) * H_BINS).long().clamp(0, H_BINS - 1)
        v = ((elevation - MIN_ELEVATION) / (MAX_ELEVATION - MIN_ELEVATION) * V_BINS).long()
        v = v.clamp(0, V_BINS - 1)
        grid = torch.full((len(points), H_BINS * V_BINS), float("inf"), device=points.device)
        grid.scatter_reduce_(1, h * V_BINS + v, torch.where(mask, dist, float("inf")), "amin")
        grid = torch.where(grid.isinf(), SENSE_RANGE_M, grid).view(-1, H_BINS, V_BINS)
        return grid, mask, h // BLOCK_BINS

    @staticmethod
    def _sample(points: Tensor, mask: Tensor, block: Tensor, target: Tensor) -> Tensor:
        """The 16 points of the target block nearest its centroid, zero padded."""
        mask = mask & (block == target[:, None])
        count = mask.sum(1, keepdim=True)
        center = (points * mask[..., None]).sum(1) / count.clamp_min(1)
        dist = torch.where(mask, (points - center[:, None]).norm(dim=-1), float("inf"))
        value, index = dist.topk(NUM_POINTS, largest=False)
        chosen = points.gather(1, index[..., None].expand(-1, -1, 3))
        return torch.where(value.isinf()[..., None], 0.0, chosen)

    def observe(self, world: DNavWorld, pos: Tensor, quat: Tensor, vel: Tensor, goal: Tensor,
                goal_dir: Tensor, active: Tensor) -> tuple[dict[str, Tensor], Tensor]:
        """Return the policy inputs and the nearest binned lidar distance.

        Finished drones (not active) skip ray casting and see empty space.
        """
        rot = quat_to_matrix(quat)
        direction = torch.einsum("nij,rj->nri", rot, self.rays)
        dist = torch.full(direction.shape[:2], float("inf"), device=pos.device)
        dist[active] = world.raycast((pos + 0.1 * rot[:, :, 2])[active], direction[active])
        mask = (dist < SENSE_RANGE_M) & (dist > MIN_RANGE_M)
        x_axis = goal_dir[:, :2] / goal_dir[:, :2].norm(dim=1, keepdim=True)
        frame = torch.zeros(len(pos), 3, 3, device=pos.device)  # rows: goal-frame axes
        frame[:, 0, :2] = x_axis
        frame[:, 1, 0], frame[:, 1, 1] = -x_axis[:, 1], x_axis[:, 0]
        frame[:, 2, 2] = 1
        points = torch.einsum("nij,nrj->nri", frame, direction * dist.clamp_max(10.0)[..., None])
        depth, mask, block = self._bin(points, mask)

        new = self.is_new
        prev = torch.where(new[:, None, None], points, self.prev_points)
        prev_mask = torch.where(new[:, None], mask, self.prev_mask)
        prev_pos = torch.where(new[:, None], pos, self.prev_pos)
        # D-NAV adds the world-frame shift to goal-frame points; kept on purpose.
        prev = prev + (prev_pos - pos)[:, None]
        prev_depth, prev_mask, prev_block = self._bin(prev, prev_mask)
        history = 1 - torch.stack([prev_depth, depth], 1) / SENSE_RANGE_M
        change = (history[:, 0] - history[:, 1]).abs()
        target = change.view(-1, H_BINS // BLOCK_BINS, BLOCK_BINS * V_BINS).mean(-1).argmax(1)

        rel = goal - pos
        unit = rel / rel.norm(dim=1, keepdim=True).clamp_min(1e-6)
        state = torch.cat([
            torch.einsum("nij,nj->ni", frame, unit), rel[:, :2].norm(dim=1, keepdim=True),
            rel[:, 2:], torch.einsum("nij,nj->ni", frame, vel)], -1)
        obs = {"his_depth": history, "state": state,
               "now_points": self._sample(points, mask, block, target),
               "pre_points": self._sample(prev, prev_mask, prev_block, target)}
        self.prev_points, self.prev_mask, self.prev_pos = points, mask, pos.clone()
        self.is_new = torch.zeros_like(new)
        self.frame = frame
        return obs, depth.flatten(1).min(1).values
