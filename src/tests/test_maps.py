"""Check that maps never overlap, stay reachable, repeat and reload unchanged."""

from dataclasses import replace

import numpy as np
import pytest

import config as Config
from src.maps.config import MapConfig
from src.maps.generate import MapError, box_gaps, generate_map, is_reachable
from src.maps.obstacle_map import ObstacleMap

SMALL = MapConfig(size_m=(20.0, 20.0, 10.0), density=0.025, num_points=8, point_spacing_m=4.0)


@pytest.fixture(scope="module")
def small_map() -> ObstacleMap:
    return generate_map(SMALL, seed=3, name="small")


def corners(center: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return center - size / 2, center + size / 2


@pytest.mark.parametrize("time_s", [0.0, 3.7, 21.0, 48.3])
def test_blocks_and_points_keep_their_distance(small_map, time_s):
    low, high = corners(*small_map.boxes(time_s))
    stops = small_map.points
    low = np.vstack([low, stops - SMALL.zone_m / 2])
    high = np.vstack([high, stops + SMALL.zone_m / 2])
    gaps = box_gaps(low, high, low, high)
    np.fill_diagonal(gaps, np.inf)
    assert gaps.min() >= SMALL.clearance_m - 1e-9


@pytest.mark.parametrize("time_s", [0.0, 3.7, 21.0, 48.3])
def test_blocks_stay_in_the_room(small_map, time_s):
    low, high = corners(*small_map.boxes(time_s))
    half = small_map.size_m[:2] / 2
    assert (low[:, :2] >= -half - 1e-9).all() and (high[:, :2] <= half + 1e-9).all()
    assert low[:, 2].min() >= -1e-9 and high[:, 2].max() <= small_map.size_m[2] + 1e-9


def test_motion_repeats_and_keeps_its_limits(small_map):
    blocks = small_map.dynamic
    for a, b in zip(blocks.state(1.3), blocks.state(1.3 + small_map.loop_s)):
        np.testing.assert_allclose(a, b, atol=1e-9)
    times = np.arange(0, small_map.loop_s, 0.05)
    centers, sizes = (np.array(x) for x in zip(*[blocks.state(t) for t in times]))
    speed = np.linalg.norm(np.diff(centers, axis=0), axis=2) / 0.05
    assert speed.max() <= SMALL.speed_mps[1] + 1e-6
    assert (sizes >= blocks.size_min - 1e-9).all() and (sizes <= blocks.size_max + 1e-9).all()
    assert blocks.is_moving.any() and blocks.is_resizing.any()


@pytest.mark.parametrize("odds, moves, resizes", [
    ((1, 0, 0), True, False), ((0, 1, 0), False, True)])
def test_kind_odds_select_the_motion(odds, moves, resizes):
    blocks = generate_map(replace(SMALL, kind_odds=odds), seed=1).dynamic
    assert (blocks.is_moving == moves).all() and (blocks.is_resizing == resizes).all()


def test_density_is_met(small_map):
    largest_block = 4.0 * 3.0 * 0.375 + 5.0
    assert 0 <= small_map.density() - SMALL.density < largest_block / small_map.size_m.prod()


def test_no_lane_along_the_walls(small_map):
    low, high = corners(small_map.static_center, small_map.static_size)
    half = small_map.size_m[:2] / 2
    gaps = np.concatenate([low[:, :2] + half, half - high[:, :2]])
    assert ((gaps < 1e-9) | (gaps >= SMALL.clearance_m - 1e-9)).all()
    assert (gaps < 1e-9).any()


@pytest.mark.parametrize("seed", range(5))
def test_moving_blocks_leave_no_thin_gap_in_a_small_room(seed):
    config = replace(SMALL, size_m=(9.0, 9.0, 9.0), density=0.01, dynamic_share=1.0, num_points=2)
    low, high = generate_map(config, seed).dynamic.swept()
    gaps = np.concatenate([low[:, :2] + 4.5, 4.5 - high[:, :2]])
    assert ((gaps < 1e-9) | (gaps >= config.clearance_m - 1e-9)).all()


def test_same_seed_same_map_and_reload(small_map, tmp_path):
    again = generate_map(SMALL, seed=3, name="small")
    small_map.save(tmp_path / "a.json")
    again.save(tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert not np.array_equal(generate_map(SMALL, seed=4).points, small_map.points)
    ObstacleMap.load(tmp_path / "a.json").save(tmp_path / "c.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "c.json").read_bytes()


def test_routes_join_two_far_points(small_map):
    assert len(small_map.points) == 8
    assert len(small_map.pairs(SMALL.point_spacing_m)) == 8 * 7 / 2
    rng = np.random.default_rng(0)
    routes = [small_map.sample_route(rng, 10.0) for _ in range(500)]
    assert min(np.linalg.norm(goal - start) for start, goal in routes) >= 10.0
    # Every allowed pair is drawn, in both directions.
    assert len({(*start, *goal) for start, goal in routes}) == 2 * len(small_map.pairs(10.0))
    with pytest.raises(ValueError, match="no two points"):
        small_map.sample_route(rng, 100.0)


def test_a_sealed_point_is_unreachable(small_map):
    y, z = small_map.size_m[1:]
    wall = np.array([[0.0, 0.0, z / 2]]), np.array([[0.4, y, z]])
    points = np.array([[-5.0, 0, 5], [5.0, 0, 5]])
    empty = generate_map(replace(SMALL, density=0.0), seed=0)
    is_open = replace(empty, points=points)
    assert is_reachable(is_open)
    assert not is_reachable(replace(is_open, static_center=wall[0], static_size=wall[1]))


def test_empty_map_has_no_blocks():
    empty = generate_map(replace(SMALL, density=0.0), seed=0)
    assert len(empty.static_center) == len(empty.dynamic) == 0


@pytest.mark.parametrize("change, message", [
    ({"density": 0.2}, "full at density"), ({"point_spacing_m": 40.0}, "no space for the points"),
    ({"loop_s": 2.0}, "loop_s is too short")])
def test_impossible_settings_fail_with_a_reason(change, message):
    with pytest.raises(MapError, match=message):
        generate_map(replace(SMALL, **change), seed=0)


@pytest.mark.parametrize("change", [
    {"density": -0.1}, {"shrink": (0.3, 0.6)}, {"size_m": (40.0, 40.0, 4.0)},
    {"kind_odds": (0, 0, 0)}, {"num_points": 1}, {"clearance_m": -1.0}])
def test_bad_config_is_rejected(change):
    with pytest.raises(ValueError):
        replace(SMALL, **change)


def test_project_presets_are_valid():
    for name, config in Config.MAPS.items():
        assert isinstance(config, MapConfig), name
