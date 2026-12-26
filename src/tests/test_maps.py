"""Check that maps never overlap, stay reachable, repeat, reload and export unchanged."""

import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest

import config as Config
from src.maps.config import MapConfig
from src.maps.gazebo import write_gazebo
from src.maps.generate import MapError, box_gaps, generate_map, is_reachable
from src.maps.obstacle_map import ObstacleMap
from src.maps.style import wall_boxes
from src.maps.views import camera_poses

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


def test_walls_enclose_exactly_the_room_size():
    boxes = wall_boxes(np.array([40.0, 40.0, 40.0]))
    low = {name: center - size / 2 for name, (center, size) in boxes.items()}
    high = {name: center + size / 2 for name, (center, size) in boxes.items()}
    assert low["east"][0] - high["west"][0] == pytest.approx(40.0)
    assert low["north"][1] - high["south"][1] == pytest.approx(40.0)
    assert high["floor"][2] == pytest.approx(0.0) and low["ceiling"][2] == pytest.approx(40.0)
    # Floor and ceiling reach over the walls, so the corners are closed.
    for name in ("floor", "ceiling"):
        assert (low[name][:2] <= -20.2 + 1e-9).all() and (high[name][:2] >= 20.2 - 1e-9).all()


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


def test_preview_flight_hits_nothing(small_map):
    poses = camera_poses(small_map, "fly", num_frames=60, fps=10)
    assert len(poses) == 60
    eyes = np.array([eye for eye, _, _ in poses])
    for i, eye in enumerate(eyes):
        low, high = corners(*small_map.boxes(i / 10))
        assert box_gaps(eye[None], eye[None], low, high).min() > 0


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


def test_empty_map_exports(tmp_path):
    empty = generate_map(replace(SMALL, density=0.0), seed=0)
    assert len(empty.static_center) == len(empty.dynamic) == 0
    write_gazebo(empty, tmp_path / "empty.sdf")
    ET.parse(tmp_path / "empty.sdf")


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


def block_corners(low: np.ndarray, high: np.ndarray, owner: np.ndarray) -> tuple:
    """Corners of each block from the corners of its parts."""
    blocks = range(owner.max() + 1)
    return (np.array([low[owner == i].min(0) for i in blocks]),
            np.array([high[owner == i].max(0) for i in blocks]))


def test_parts_rebuild_each_block(small_map):
    blocks = small_map.dynamic
    owner, signs = blocks.parts()
    centers = blocks.part_centers(7.3, owner, signs)
    rebuilt = block_corners(*corners(centers, blocks.size_min[owner]), owner)
    for actual, expected in zip(rebuilt, corners(*blocks.state(7.3))):
        np.testing.assert_allclose(actual, expected, atol=1e-9)
    assert (blocks.size_max <= 2 * blocks.size_min + 1e-9).all()  # no hole between the parts


def test_gazebo_world_holds_every_block(small_map, tmp_path):
    write_gazebo(small_map, tmp_path / "small.sdf")
    world = ET.parse(tmp_path / "small.sdf").getroot().find("world")
    link = world.find("model[@name='map']/link")
    solid = [c.get("name") for c in link.findall("collision")]
    assert len(solid) == len(small_map.static_center) + 6  # floor, ceiling, four walls
    first = link.find("collision[@name='block_0_solid']")
    size = [float(v) for v in first.find("geometry/box/size").text.split()]
    np.testing.assert_allclose(size, small_map.static_size[0], atol=1e-4)


def test_isaac_stage_matches_the_map(small_map, tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    from src.maps.isaac import CODES_PER_S, ROOT, set_time, write_isaac
    path = tmp_path / "small.usd"
    write_isaac(small_map, path)
    write_isaac(small_map, path)  # overwriting must not leave anything behind
    stage = Usd.Stage.Open(str(path))

    def usd_corners(group: str, code: float) -> tuple[np.ndarray, np.ndarray]:
        cache = UsdGeom.XformCache(code)
        prims = stage.GetPrimAtPath(f"{ROOT}/{group}").GetChildren()
        matrices = np.array([cache.GetLocalToWorldTransform(p) for p in prims])
        assert all(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims)
        return corners(matrices[:, 3, :3], np.diagonal(matrices, axis1=1, axis2=2)[:, :3])

    def assert_matches(code: float, time_s: float) -> None:
        expected = corners(small_map.static_center, small_map.static_size)
        np.testing.assert_allclose(usd_corners("static", code), expected, atol=1e-5)
        actual = block_corners(*usd_corners("dynamic", code), small_map.dynamic.parts()[0])
        np.testing.assert_allclose(actual, corners(*small_map.dynamic.state(time_s)), atol=1e-5)

    for time_s in (0.0, 12.3, small_map.loop_s):
        assert_matches(time_s * CODES_PER_S, time_s)
    set_time(stage, small_map.dynamic, 5.55)
    assert_matches(0, 5.55)


def test_project_presets_are_valid():
    for name, config in Config.MAPS.items():
        assert isinstance(config, MapConfig), name
