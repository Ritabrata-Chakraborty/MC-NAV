"""Check the batched maps against ObstacleMap and brute force."""

from dataclasses import replace

import numpy as np
import pytest
import torch

import config as Config
from src.dnav.dnav_paper import sphere_rays
from src.env.cube_world import CubeWorld, clear_short_pairs
from src.maps.config import MapConfig
from src.maps.generate import generate_map

SMALL = MapConfig(size_m=(20.0, 20.0, 20.0), density=0.02, num_points=12)


@pytest.fixture(scope="module")
def world() -> CubeWorld:
    """Two maps of different size, flown by 24 drones at different times."""
    maps = [generate_map(SMALL, 0), generate_map(MapConfig(size_m=(20.0, 20.0, 20.0), density=0.01,
                                                           num_points=9), 1)]
    world = CubeWorld(maps, 24, "cpu")
    world.map_id[:] = torch.arange(24) % 2
    world.time_s[:] = torch.linspace(0, 130, 24)
    return world


def test_boxes_match_the_map_at_each_drones_time(world):
    center, half = world.boxes()
    for i in range(24):
        expected = world.maps[int(world.map_id[i])].boxes(float(world.time_s[i]))
        real = center[i, :, 0] < 1e5
        # Static and dynamic blocks are padded apart, so compare in order without the padding.
        np.testing.assert_allclose(center[i][real], expected[0], atol=2e-4)
        np.testing.assert_allclose(2 * half[i][real], expected[1], atol=2e-4)


def test_scan_matches_brute_force(world):
    pos = torch.rand(24, 3, generator=torch.Generator().manual_seed(0)) * 18
    pos = pos + torch.tensor([-9.0, -9, 1])
    rays = sphere_rays(500, "cpu")
    boxes = world.boxes()
    found = world.scan(boxes, pos, rays.expand(24, -1, 3), 5.0)
    clearance = world.clearance(boxes, pos[:, None])
    for i in range(24):
        center, size = world.maps[int(world.map_id[i])].boxes(float(world.time_s[i]))
        low, high = center - size / 2, center + size / 2
        p, d = pos[i].double().numpy(), rays.double().numpy()
        outside = np.linalg.norm(np.maximum(np.maximum(low - p, p - high), 0), axis=1)
        num_static = len(world.maps[int(world.map_id[i])].static_center)
        expected = (outside[:num_static].min(), outside[num_static:].min(),
                    min(10 - np.abs(p[:2]).max(), p[2], 20 - p[2]))
        np.testing.assert_allclose(clearance[i].numpy(), expected, atol=1e-4)
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (low - p)[None] / d[:, None], (high - p)[None] / d[:, None]
            enter, leave = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
            hit = np.where((leave >= enter) & (enter > 0), enter, np.inf).min(1)
            room = np.stack([(10 * (np.sign(d[:, k]) + (k == 2)) - p[k]) / d[:, k]
                             for k in range(3)]).min(0)
        hit = np.minimum(hit, room)
        actual = found[i].numpy()
        clear_cut = np.abs(hit - 5) > 1e-3
        np.testing.assert_array_equal(np.isfinite(actual)[clear_cut], (hit <= 5)[clear_cut])
        near = np.isfinite(actual) & (hit <= 5)
        # Rays that graze an edge may round differently.
        assert (np.abs(actual[near] - hit[near]) < 1e-3).mean() > 0.998


def test_stopping_at_the_nearest_box_changes_nothing(world):
    """trace() skips boxes behind a hit or out of reach; every box must give the same distances."""
    pos = torch.rand(24, 3, generator=torch.Generator().manual_seed(1)) * 18
    pos = pos + torch.tensor([-9.0, -9, 1])
    rays = sphere_rays(200, "cpu").expand(24, -1, 3)
    center, half = world.boxes()
    every = torch.zeros(center.shape[:2])  # no box is known to be far, so none is skipped
    slow, _ = world.rays.trace(pos, rays, center, half, gap=every)
    fast, _ = world.rays.trace(pos, rays, center, half)
    assert torch.equal(slow, fast)
    short, _ = world.rays.trace(pos, rays, center, half, reach_m=5.0)
    assert torch.equal(short[slow <= 5], slow[slow <= 5]) and (short[slow > 5] > 5).all()


def test_room_is_closed_on_all_sides(world):
    pos = torch.tensor([[1.0, 2.0, 19.5]])
    rays = torch.cat([torch.eye(3), -torch.eye(3)])[None]
    distance = world.room_hit(pos, rays)[0]
    torch.testing.assert_close(distance, torch.tensor([9.0, 8.0, 0.5, 11.0, 12.0, 19.5]))


def test_routes_are_long_enough_and_on_the_right_map(world):
    map_id = torch.arange(2000) % 2
    start, goal = world.sample_routes(map_id, torch.Generator().manual_seed(0))
    assert (goal - start).norm(dim=1).min() >= Config.TaskConfig.min_route_m
    for k, room in enumerate(world.maps):
        used = torch.cat([start, goal], 1)[map_id == k].numpy().round(3)
        assert {tuple(p[:3]) for p in used} <= {tuple(p) for p in room.points.astype("f4").round(3)}
        wanted = 2 * len(room.pairs(Config.TaskConfig.min_route_m))
        assert len({tuple(p) for p in used}) == wanted  # every pair in both directions


def test_short_routes_exclude_static_and_swept_boxes(world):
    room = world.maps[0]
    moving = replace(room.dynamic, path_start=np.array([[-6., 2., 5.]]),
                     path_end=np.array([[-6., 4., 5.]]), size_max=np.ones((1, 3)))
    room = replace(room, dynamic=moving, static_center=np.array([[-3., 0., 5.]]),
                   static_size=np.ones((1, 3)), points=np.array([
                       [-6., 0., 5.], [0., 0., 5.], [-6., 6., 5.], [0., 6., 5.],
                       [-9.8, 6., 5.],
                   ]))
    pairs = set(map(tuple, clear_short_pairs(room, 0.9)))
    assert (2, 3) in pairs
    assert (0, 1) not in pairs and (0, 2) not in pairs
    assert all(4 not in pair for pair in pairs)


def test_short_routes_mix_with_full_routes(world):
    world.enable_short_routes(Config.TASK_PRESETS["agile"])
    map_id = torch.zeros(512, dtype=torch.long)
    start, goal, short = world.sample_short_routes(map_id, torch.Generator().manual_seed(42), 0.25)
    length = (goal - start).norm(dim=1)
    assert 0.18 < short.float().mean() < 0.32
    assert (length[short] >= 4).all() and (length[short] <= 10).all()
    assert (length[~short] >= Config.TaskConfig.min_route_m).all()


def test_splits_share_no_map_and_curriculum_goes_up():
    names = [name for split in Config.MAP_SEEDS for _, name in Config.map_names(split)]
    seeds = [name.rsplit("_s", 1)[1] for name in names]
    assert len(set(names)) == len(names) == len(set(seeds)) == 140
    level = []
    for update in range(5000):
        odds = Config.level_odds(update, 5000)
        assert sum(odds) == pytest.approx(1) and min(odds) >= 0
        level.append(int(np.argmax(odds)))
    assert level[:3750] == [update // 375 for update in range(3750)]
    assert Config.level_odds(3750, 5000) == Config.level_odds(5000, 5000) == [0.1] * 10
