"""Check D-NAV's observation in the cubes."""

import torch

import config as Config
from src.dnav.dnav_paper import Encoder, Observer, goal_frame, sphere_rays
from src.env.acro import STATE_DIM
from src.env.cube_world import CubeWorld
from src.maps.config import MapConfig
from src.maps.generate import generate_map

TASK = Config.TaskConfig()


def test_rays_cover_the_sphere_evenly():
    rays = sphere_rays(TASK.num_rays, "cpu")
    torch.testing.assert_close(rays.norm(dim=1), torch.ones(len(rays)))
    nearest = (rays @ rays.T).fill_diagonal_(-1).amax(1).clamp(-1, 1).acos().rad2deg()
    assert 2.0 < nearest.min() and nearest.max() < 4.0


def test_old_frames_line_up_with_the_world_after_moving():
    world = CubeWorld([generate_map(MapConfig(size_m=(20.0, 20.0, 20.0), dynamic_share=0.0,
                                              density=0.02, num_points=12), 0)], 4, "cpu")
    observer, ids = Observer(TASK, 4, "cpu"), torch.arange(4)
    frame = goal_frame(torch.tensor([[1.0, 2, 0], [-1, 0, 5], [0, -1, 0], [0, 0, 1]]))
    pos = world.points[0, :4].clone()
    depth, points = observer.observe(world, world.boxes(), pos, frame, ids)
    assert depth.shape == (4, 3, 36, 6) and points.shape == (4, 3, 3, 16, 3)
    assert torch.equal(depth[:, 0], depth[:, 2])  # a new episode repeats its first frame
    moved = pos + torch.tensor([0.3, -0.2, 0.25])
    observer.observe(world, world.boxes(), moved, frame, ids)
    dist = observer.dist[:, 1, :, None]
    old = (observer.rays @ frame) * dist + observer.origin[:, 1, None]
    for i in range(4):
        hits = old[i][dist[i, :, 0].isfinite()]
        boxes = world.boxes(torch.zeros(len(hits), dtype=torch.long))
        clearance = world.clearance(boxes, hits[:, None])
        assert len(hits) and clearance.amin(1).max() < 1e-3


def test_most_changed_bins_are_selected():
    grid = torch.full((1, 3, 36, 6), 5.0)
    grid[0, 0, 0, 0], grid[0, 1, 13, 4], grid[0, 2, 35, 5] = 1.0, 3.0, 4.0
    # Bin index = azimuth block * 2 + elevation half; the middle frame counts twice.
    assert set(Observer(TASK, 1, "cpu")._select(grid)[0].tolist()) == {0, 5, 11}


def test_goal_frame_is_a_rotation_even_for_vertical_routes():
    frame = goal_frame(torch.tensor([[3.0, 4, 1], [0, 0, 9], [1e-5, 0, -9]]))
    torch.testing.assert_close(frame @ frame.mT, torch.eye(3).expand(3, 3, 3))
    torch.testing.assert_close(frame[0] @ torch.tensor([3.0, 4, 1]), torch.tensor([5.0, 0, 1]))


def test_encoder_uses_every_input():
    n = 8
    state = torch.rand(n, STATE_DIM)
    obs = {"depth": torch.rand(n, 3, 36, 6), "points": torch.rand(n, 3, 3, 16, 3), "state": state}
    obs = {k: v.requires_grad_() for k, v in obs.items()}
    Encoder(TASK, 128)(obs).square().sum().backward()
    assert all(v.grad.abs().sum() > 0 for v in obs.values())
