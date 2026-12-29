"""Measured fixtures for the three independent HEI navigation map layers."""

import json
import math

import numpy as np
import pytest
import yaml

from examples.hei_rebot.navigation.maps import Shelf, ShelfMap, StaticMap, depth_clouds
from examples.hei_rebot.navigation.memory import retrieve_memory
from examples.hei_rebot.navigation.trial import controlled_map
from examples.hei_rebot.perception.spatial import Frame


def map_file(tmp_path, **overrides):
    # Top row black / unknown / white. Bottom row tests both inclusive thresholds.
    image = tmp_path / "aisle.pgm"
    image.write_bytes(b"P5\n# measured aisle\n3 2\n255\n" + bytes([0, 128, 255, 51, 204, 0]))
    path = tmp_path / "aisle.yaml"
    metadata = dict(image=image.name, resolution=0.5, origin=[-1, 2, 0], negate=0, free_thresh=0.2, occupied_thresh=0.8)
    path.write_text(yaml.safe_dump(metadata | overrides))
    return path


@pytest.mark.parametrize("negate, dark, light", [(0, "occupied", "free"), (True, "free", "occupied")])
def test_static_map_reads_nav2_rows_unknown_and_bounds(tmp_path, negate, dark, light):
    grid = StaticMap.load(map_file(tmp_path, negate=negate), name="store", revision="day1")
    assert (grid.width, grid.height, grid.resolution) == (3, 2, 0.5)
    assert grid.at(-1, 2) == dark
    assert grid.at(-0.5, 2.25) == light
    assert grid.at(0.25, 2.25) == dark
    assert grid.at(-0.25, 2.75) == "unknown"
    assert grid.at(0, 2.5) == light
    assert grid.at(-1.01, 2.25) == grid.at(0.5, 2.25) == grid.at(0, 3) == "outside"
    assert grid.summary()["revision"] == "day1"
    json.dumps(grid.summary(), allow_nan=False)


@pytest.mark.parametrize("resolution, width, column", [(0.2, 30, 14), (0.05, 120, 56)])
def test_static_samples_do_not_skip_a_wall_on_decimal_grid_lines(resolution, width, column):
    cells = np.zeros((width, width), np.int8)
    cells[:, column] = 100
    cells[column, :] = -1
    grid = StaticMap("aisle", "1", (-3, -3, 0), resolution, cells)
    rows = grid.neighborhood(0, 0)["rows"]
    assert rows[5] == "....#......"
    assert rows[6] == "???????????"
    assert grid.at(-0.2, 0) == "occupied"
    assert grid.at(-0.20001, 0) == "free"
    assert grid.neighborhood(-3, -3)["rows"][5] == "?????......"


@pytest.mark.parametrize("offset", range(4))
@pytest.mark.parametrize(("value", "symbol"), [(100, "#"), (-1, "?")])
def test_tiles_preserve_thin_barriers_even_between_point_samples(offset, value, symbol):
    cells = np.zeros((120, 120), np.int8)
    grid = StaticMap("aisle", "1", (-3, -3, 0), 0.05, cells)
    assert "area_rows" not in grid.neighborhood(0, 0)
    cells[:, 72 + offset] = value
    sample = grid.neighborhood(0, 0)
    assert sample["rows"][5].count(symbol) == int(offset == 0)
    tiles = sample.get("area_rows", sample["rows"])
    assert len(tiles) == 11 and all(row.count(symbol) == 1 for row in tiles)
    assert all(row.index(symbol) == (8 if offset < 2 else 9) for row in tiles)
    assert grid.at(0, 0) == "free"


def test_north_up_tiles_partition_midpoints_and_preserve_obstacles_at_map_edges():
    cells = np.zeros((120, 120), np.int8)
    cells[62, 60] = 100
    cells[1, 1] = 100
    cells[0, 1] = -1
    grid = StaticMap("aisle", "1", (-3, -3, 0), 0.05, cells)
    tiles = grid.neighborhood(0, 0)["area_rows"]
    assert tiles[4][5] == "#" and tiles[5][5] == "."
    edge = grid.neighborhood(-3, -3)["area_rows"]
    assert edge[5][5] == "#" and edge[5][6] == edge[6][5] == "?"


def test_static_map_uses_ros_cell_edges_without_changing_survey_metadata(tmp_path):
    origin = [-0.1, -0.05, 0]
    path = map_file(tmp_path, resolution=0.05, origin=origin)
    grid = StaticMap.load(path, name="store", revision="day1")
    assert grid.summary()["origin"] == origin
    assert grid.summary()["resolution"] == 0.05
    # Both coordinates are just below the corresponding float32 OccupancyGrid edges.
    assert grid.at(0, origin[1]) == "free"
    assert grid.neighborhood(0, origin[1])["rows"][5][5] == "."
    cell = float(np.float32(0.05))
    assert grid.at(0, 0) == "free"
    assert grid.at(0, origin[1] + cell) == "unknown"
    assert grid.at(origin[0] + 2 * cell, 0) == "occupied"
    assert grid.at(origin[0] + 3 * cell, 0) == "outside"


def test_static_map_respects_last_representable_point_before_ros_edge(tmp_path):
    grid = StaticMap.load(map_file(tmp_path, origin=[0, 0, 0]), name="store", revision="day1")
    assert grid.at(math.nextafter(0.5, 0), 0) == "occupied"
    assert grid.at(0.5, 0) == "free"


def test_static_trial_grid_aligns_to_ros_and_preserves_all_cell_centres(tmp_path):
    config = json.loads(controlled_map(tmp_path, layout="detour").read_text())
    grid = StaticMap.load(tmp_path / config["map"], name=config["name"], revision=config["revision"])
    cell = float(np.float32(0.05))
    assert grid.resolution == cell
    assert grid.origin == (-60 * cell, -50 * cell, 0)
    assert grid.revision == "detour-2"
    assert grid.at(18 * cell, 0) == "occupied"
    assert grid.at(18 * cell - 1e-8, 0) == "free"
    for row in range(100):
        for col in range(120):
            wall = row in (0, 99) or col in (0, 119) or (42 <= row < 58 and 78 <= col < 82)
            assert grid.at((col - 59.5) * 0.05, (row - 49.5) * 0.05) == ("occupied" if wall else "free")


@pytest.mark.parametrize(
    "invalid",
    [
        {"origin": [1, 2]},
        {"origin": [1, 2, math.pi / 2]},
        {"origin": [float("nan"), 0, 0]},
        {"resolution": 0},
        {"resolution": float("inf")},
        {"resolution": 1e-60},
        {"resolution": 1e50},
        {"occupied_thresh": 0.19},
        {"mode": "scale"},
        {"negate": 3},
        {"image": ""},
    ],
)
def test_reject_incompatible_or_unmeasured_map(tmp_path, invalid):
    with pytest.raises(ValueError):
        StaticMap.load(map_file(tmp_path, **invalid), name="shop", revision="2")


def test_missing_image_never_becomes_a_free_map(tmp_path):
    with pytest.raises(FileNotFoundError):
        StaticMap.load(map_file(tmp_path, image="missing.pgm"), name="shop", revision="2")
    with pytest.raises(ValueError):
        StaticMap.load(map_file(tmp_path), name="shop", revision="")


def rgbd(depth, tick=1, focal=300, source="rgbd"):
    depth = np.asarray(depth, np.float32)
    h, w = depth.shape
    intrinsic = [[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]]
    # A deliberately unrelated camera pose should have no effect on any navigation layer.
    return Frame(np.zeros((h, w, 3), np.uint8), tick, depth, intrinsic, np.eye(4), source)


def downward(x=0.2, y=0.1, z=1.5):
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [x, y, z]
    return pose


def test_optical_cloud_keeps_low_boxes_and_clears_only_visible_rays():
    frame = rgbd([[1, 0.95, 0.4, 0, np.nan], [-1, np.inf, 10, 0.05, 0.7]], focal=2)
    own = np.zeros((2, 5), bool)
    own[0, 2] = True
    mark, clear = depth_clouds(frame, downward(z=1), self_mask=own)
    assert mark.dtype == clear.dtype == np.float32
    np.testing.assert_allclose(mark, [[-0.475, -0.2375, 0.95], [0.7, 0.175, 0.7]])
    np.testing.assert_allclose(clear, [[-1, -0.25, 1], *mark])
    lifted, _ = depth_clouds(frame, downward(z=1.5), self_mask=own, stride=2)
    np.testing.assert_allclose(lifted, [[-1, -0.25, 1]])
    high, _ = depth_clouds(frame, downward(z=2), self_mask=own, max_height_m=1.1)
    assert len(high) == 2
    empty = depth_clouds(rgbd([[np.nan, 0]]), downward())
    assert [cloud.shape for cloud in empty] == [(0, 3), (0, 3)]


def test_cloud_rejects_uncalibrated_depth_pose_and_self_mask():
    with pytest.raises(ValueError):
        depth_clouds(rgbd([[1]], source="predicted"), downward())
    with pytest.raises(ValueError):
        depth_clouds(Frame(np.zeros((1, 1, 3), np.uint8), tick=0), downward())
    with pytest.raises(ValueError):
        depth_clouds(rgbd([[1]]), np.diag([-1, 1, 1, 1]))
    with pytest.raises(ValueError):
        depth_clouds(rgbd([[1]]), downward(), self_mask=np.zeros((1, 2), bool))


def shelf_memory():
    shelves = [
        Shelf("left", "low", (0, 0, 0.5), 0, 0.4, 0.2, 0.3, 0.1),
        Shelf("left", "high", (0.4, 0, 0.9), math.pi / 2, 0.2, 0.4, 0.3, 0.1),
        Shelf("right", "low", (1, 0, 0.5), 0, 0.4, 0.2, 0.3, 0.1),
    ]
    return ShelfMap("store", "day1", shelves)


@pytest.mark.parametrize(
    "x,z,occupied",
    [
        (0.385, 1.6, False),  # Optical X=0.015 projects exactly to the excluded right edge.
        (math.nextafter(0.385, 0), 1.6, True),
        (0.35, 1.505000001, True),  # Quiet return just above the deck tolerance.
        (0.35, 1.504999999, False),
    ],
)
def test_off_axis_depth_keeps_precision_until_shelf_classification(x, z, occupied):
    memory = shelf_memory()
    depth = np.full((60, 120), np.nan)
    depth[45, 64] = 1
    memory.observe(rgbd(depth), downward(x=x, z=z), stamp=1.0)
    expected = [[0.3, 0, 0.4, 0.1]] if occupied else []
    assert memory.summary()["shelves"][0]["occupied"] == expected


def test_visible_shelf_boundary_and_product_use_the_published_cell():
    memory = shelf_memory()
    depth = np.ones((121, 281))
    # X = 0.425 + (100.5 - 140.5) * 0.875 / 280 = 0.3 m, on the fourth column.
    depth[70:82, 100] = 0.875
    memory.observe(rgbd(depth, focal=280), downward(x=0.425), stamp=1.0)
    memory.record([dict(sku="soda", bottom_xyz=[0.3, 0.05, 0.5])], stamp=1.0)
    level = memory.summary()["shelves"][0]
    assert level["occupied"] == [[0.3, 0, 0.4, 0.1]]
    assert not any(x0 <= 0.3 < x1 and y0 <= 0.05 < y1 for x0, y0, x1, y1 in level["free"])
    assert [p["sku"] for p in level["products"]] == ["soda"]


@pytest.mark.parametrize("side", [0.0, 0.3, 0.4])
def test_shelf_interior_edges_are_half_open_in_both_axes(side):
    point = math.nextafter(0.3, side)
    shelf = Shelf("edge", 1, (0, 0, 0.5), 0, 0.4, 0.4, 0.3, 0.1)
    memory = ShelfMap("store", "trial", [shelf])
    memory.observe(rgbd([[0.875]]), downward(x=point, y=point), stamp=1.0)
    memory.record([dict(sku="soda", bottom_xyz=[0.3, 0.3, 0.5])], stamp=1.0)
    level = memory.summary()["shelves"][0]
    assert level["occupied"] == ([[0.2, 0.2, 0.3, 0.3]] if point < 0.3 else [[0.3, 0.3, 0.4, 0.4]])
    assert bool(level["products"]) == (point >= 0.3)


@pytest.mark.parametrize("source", ["depth", "detection"])
def test_last_representable_shelf_coordinate_stays_in_last_cell(source):
    shelf = Shelf("edge", 1, (0, 0, 0.5), 0, 0.85, 0.85, 0.3)
    memory = ShelfMap("store", "trial", [shelf])
    inner = math.nextafter(0.85, 0)
    # The point is in bounds but dividing by the cell size rounds up to 17.
    anchor = inner if source == "depth" else 0.825
    memory.observe(rgbd([[0.9]]), downward(x=anchor, y=anchor), stamp=1.0)
    if source == "detection":
        memory.record([dict(sku="spring", bottom_xyz=[inner, inner, 0.5])], stamp=1.0)
        memory.record([dict(sku="outside", bottom_xyz=[0.85, 0.85, 0.5])], stamp=1.0)
        assert [p["sku"] for p in memory.summary()["shelves"][0]["products"]] == ["spring"]
    assert memory.summary()["shelves"][0]["occupied"] == [[0.8, 0.8, 0.85, 0.85]]
    memory.observe(rgbd([[0.9]], tick=2), downward(x=0.85, y=0.85), stamp=2.0)
    assert memory.summary()["shelves"][0]["occupied"] == []


def test_support_and_obstacles_are_scoped_by_side_plane_and_lift():
    memory = shelf_memory()
    frame = rgbd(np.ones((60, 120)))
    memory.observe(frame, downward(), stamp=1.0)
    low, high, right = memory.summary()["shelves"]
    assert low["free"] == [[0, 0, 0.4, 0.2]]
    assert low["unknown_cells"] == 0
    assert high["unknown_cells"] == right["unknown_cells"] == 8

    memory.observe(rgbd(frame.depth_m, tick=2), downward(z=1.9), stamp=2.0)
    low, high, right = memory.summary()["shelves"]
    assert low["free"] == right["free"] == []
    assert high["free"] == [[0, 0, 0.2, 0.4]]
    memory.observe(rgbd(frame.depth_m, tick=3), downward(x=1.2), stamp=3.0)
    low, high, right = memory.summary()["shelves"]
    assert low["free"] == high["free"] == []
    assert right["free"] == [[0, 0, 0.4, 0.2]]
    json.dumps(memory.summary(), allow_nan=False)


@pytest.mark.parametrize("angle", [-math.pi / 2, 0, math.pi / 2, math.pi, 0.42])
def test_surveyed_front_edge_can_be_used_without_trigonometry_or_a_preselected_stance(angle):
    shelf = Shelf("A", 2, (-0.3, 1.2, 0.75), angle, 1.4, 0.3, 0.3)
    level = ShelfMap("store", "day1", [shelf]).summary()["shelves"][0]
    right = np.array([math.cos(angle), math.sin(angle)])
    inward = np.array([-right[1], right[0]])
    np.testing.assert_allclose(level["front_midpoint_xy"], [-0.3, 1.2] + 0.7 * right, atol=1e-6)
    np.testing.assert_allclose(level["front_left_half_midpoint_xy"], [-0.3, 1.2] + 0.35 * right, atol=1e-6)
    np.testing.assert_allclose(level["front_right_half_midpoint_xy"], [-0.3, 1.2] + 1.05 * right, atol=1e-6)
    np.testing.assert_allclose(level["right_xy"], right, atol=1e-6)
    np.testing.assert_allclose(level["inward_xy"], inward, atol=1e-6)
    assert abs(math.remainder(level["inward_yaw"] - angle - math.pi / 2, math.tau)) < 1e-6
    assert level["free"] == level["occupied"] == level["products"] == []
    assert not {"goal", "target", "stance", "standoff"}.intersection(level)


def test_adjacent_upper_deck_does_not_fill_lower_volume():
    shelves = [Shelf("left", level, (0, 0, z), 0, 0.4, 0.2, 0.3, 0.1) for level, z in enumerate((0.65, 0.95))]
    memory = ShelfMap("store", "day1", shelves)
    memory.observe(rgbd(np.ones((60, 120))), downward(z=1.95), stamp=1.0)
    low, high = memory.summary()["shelves"]
    assert low["occupied"] == [] and low["unknown_cells"] == 8
    assert high["free"] == [[0, 0, 0.4, 0.2]]

    # An actual return 1 cm below the upper boundary still belongs to the lower volume.
    memory.observe(rgbd(np.full((60, 120), 1.01), tick=2), downward(z=1.95), stamp=2.0)
    assert memory.summary()["shelves"][0]["occupied"] == [[0, 0, 0.4, 0.2]]


@pytest.mark.parametrize("sigma", [0.002, 0.003])
def test_noisy_deck_keeps_real_protrusions_and_rejects_cross_level_speckle(sigma):
    shelves = [Shelf("left", level, (0, 0, z), 0, 0.4, 0.2, 0.3, 0.1) for level, z in enumerate((0.65, 0.95))]
    memory = ShelfMap("store", "day1", shelves)
    depth = np.random.default_rng(3242).normal(1, sigma, (60, 120))
    depth[37:47, 34:52] -= 0.009  # A low, spatially continuous protrusion.
    depth[36, 16] = 0.96  # Large depth jumps are significant even if thin.
    depth[34, 68] = np.nan
    depth[4:9, 73:81] = 0.2  # Occluder outside the volume.
    mask = np.zeros_like(depth, dtype=bool)
    mask[18:20, 99:101] = True
    memory.observe(rgbd(depth), downward(z=1.95), stamp=0, self_mask=mask)
    low, high = memory.summary()["shelves"]
    assert low["unknown_cells"] == 8
    assert rasterize(high, (2, 4)).tolist() == [
        ["occupied", "occupied", "unknown", "free"],
        ["free", "free", "unknown", "unknown"],
    ]


def test_isolated_measurement_above_a_quiet_shelf_is_not_erased():
    memory = shelf_memory()
    depth = np.ones((60, 120))
    depth[39, 14] = 0.992
    memory.observe(rgbd(depth), downward(), stamp=0)
    low = memory.summary()["shelves"][0]
    assert low["occupied"] == [[0, 0, 0.1, 0.1]]


def test_denoising_preserves_the_edge_between_a_product_and_an_empty_cell():
    memory = shelf_memory()
    depth = 1 - np.random.default_rng(0).normal(0, 0.003, (60, 120))
    depth[30:, 30:60] -= 0.1
    memory.observe(rgbd(depth), downward(), stamp=0)
    low = memory.summary()["shelves"][0]
    assert low["occupied"] == [[0.1, 0, 0.2, 0.1]]
    assert low["unknown_cells"] == 0


def test_shelf_probe_on_rounded_right_image_edge_is_outside():
    shelf = Shelf("edge", 1, (0, 0, 0), 0, 0.1, 0.1, 0.3, 0.1)
    memory = ShelfMap("store", "trial", [shelf])
    # Homogeneous u is just inside 120*z while u/z rounds to the excluded pixel 120.
    camera = downward(x=-0.03335333333333333, y=0.05, z=0.2501)
    memory.observe(rgbd(np.ones((60, 120))), camera, stamp=1.0)
    assert memory.summary()["shelves"][0]["unknown_cells"] == 1


@pytest.mark.parametrize("x", [math.nextafter(0.1, 0), 0.1, math.nextafter(0.1, 1)])
@pytest.mark.parametrize("masked", [False, True])
def test_optical_axis_deck_gap_obeys_the_same_half_open_edges(x, masked):
    memory = shelf_memory()
    depth = np.ones((121, 121))
    mask = np.zeros_like(depth, dtype=bool)
    if masked:
        mask[75, 60] = True
    else:
        depth[75, 60] = np.nan
    memory.observe(rgbd(depth, focal=280), downward(x=x), stamp=1.0, self_mask=mask)
    # The centre column is exactly on the camera X line. The hole must
    # invalidate its own cell without removing evidence from the neighbour.
    free = memory.summary()["shelves"][0]["free"]
    assert not any(x0 <= x < x1 and y0 <= 0.046 < y1 for x0, y0, x1, y1 in free)
    other = 0.15 if x < 0.1 else 0.05
    assert any(x0 <= other < x1 and y0 <= 0.046 < y1 for x0, y0, x1, y1 in free)


def test_partial_field_of_view_cannot_establish_a_whole_free_cell():
    memory = shelf_memory()
    # Only the central 8 x 8 cm of a 10 x 10 cm cell is in view.
    memory.observe(rgbd(np.ones((24, 24))), downward(x=0.05, y=0.05), stamp=1.0)
    low = memory.summary()["shelves"][0]
    assert low["free"] == [] and low["unknown_cells"] == 8


@pytest.mark.parametrize("case", ["occluder", "self_mask", "sparse"])
def test_gaps_in_deck_evidence_invalidate_only_the_affected_cell(case):
    memory = shelf_memory()
    depth = np.ones((60, 120))
    mask = np.zeros_like(depth, dtype=bool)
    memory.observe(rgbd(depth), downward(), stamp=1.0)
    if case == "sparse":
        depth[30:, :30] = np.nan
        for y in (35, 45, 55):
            for x in (5, 15, 25):
                depth[y - 1 : y + 1, x - 1 : x + 1] = 1
    elif case == "occluder":
        depth[30:, 6:14] = 0.2
    else:
        mask[30:, 6:14] = True
    memory.observe(rgbd(depth, tick=2), downward(), stamp=2.0, self_mask=mask)
    low = memory.summary()["shelves"][0]
    assert low["free"] == [[0.1, 0, 0.4, 0.1], [0, 0.1, 0.4, 0.2]]
    assert low["unknown_cells"] == 1 and low["history"] == []


def test_multiview_local_invalidation_occlusion_refill_and_clearing():
    memory = shelf_memory()
    half = np.ones((60, 60))
    memory.observe(rgbd(half), downward(x=0.1), stamp=1.0, frame_id=10)
    memory.observe(rgbd(half, tick=2), downward(x=0.3), stamp=2.0, frame_id=11)
    low = memory.summary()["shelves"][0]
    assert low["free"] == [[0.2, 0, 0.4, 0.2]]
    assert low["history"][0]["free"] == [[0, 0, 0.2, 0.2]]
    assert low["history"][0]["view"]["frame_id"] == 10

    depth = np.ones((60, 120))
    depth[30:, 30:60] = 0.9  # one item in local x=[0.1,0.2], y=[0,0.1]
    depth[:30, 60:90] = np.nan
    depth[:30, :30] = 0.4  # occluder above the measured storage volume
    own = np.zeros(depth.shape, bool)
    own[:30, 90:] = True
    memory.observe(rgbd(depth, tick=3), downward(), stamp=3.0, self_mask=own)
    low = memory.summary()["shelves"][0]
    assert low["occupied"] == [[0.1, 0, 0.2, 0.1]]
    assert low["unknown_cells"] == 3
    assert low["free"] == [[0, 0, 0.1, 0.1], [0.2, 0, 0.4, 0.1], [0.1, 0.1, 0.2, 0.2]]
    assert low["history"] == []

    memory.observe(rgbd(np.full_like(depth, 0.9), tick=4), downward(), stamp=4.0)
    low = memory.summary()["shelves"][0]
    assert low["free"] == low["history"] == []
    assert low["occupied"] == [[0, 0, 0.4, 0.2]]
    memory.observe(rgbd(np.ones_like(depth), tick=5), downward(), stamp=5.0)
    low = memory.summary()["shelves"][0]
    assert low["free"] == [[0, 0, 0.4, 0.2]]
    assert low["occupied"] == low["history"] == []


def test_single_patch_and_stale_exposures_cannot_prove_a_free_cell():
    memory = shelf_memory()
    depth = np.zeros((60, 120))
    depth[14:16, 14:16] = 1
    memory.observe(rgbd(depth), downward(), stamp=1.0)
    assert memory.summary()["shelves"][0]["free"] == []
    memory.observe(rgbd(np.ones_like(depth), tick=2), downward(), stamp=2.0)
    assert memory.summary(stamp=3.0)["shelves"][0]["free"] == []
    with pytest.raises(ValueError):
        memory.observe(rgbd(depth), downward(), stamp=1.5)
    with pytest.raises(ValueError):
        memory.observe(rgbd(depth), downward(), stamp=3.0)
    memory.reset()
    assert memory.summary()["shelves"][0]["history"] == []
    assert memory.summary()["shelves"][0]["free"] == []
    memory.observe(rgbd(depth, tick=0), downward(), stamp=0.0)


def test_older_frame_at_the_same_tick_cannot_restore_a_vacancy():
    memory = shelf_memory()
    empty = rgbd(np.ones((60, 120)))
    memory.observe(empty, downward(), stamp=1.0, frame_id=13)
    memory.observe(rgbd(np.full((60, 120), 0.9)), downward(), stamp=1.0, frame_id=14)
    with pytest.raises(ValueError, match="stale"):
        memory.observe(empty, downward(), stamp=1.0, frame_id=13)
    bottle = dict(sku="spring", bottom_xyz=[0.05, 0.05, 0.5])
    with pytest.raises(ValueError, match="exposure"):
        memory.record([bottle], stamp=1.0)
    memory.record([bottle], stamp=1.0, frame_id=14)
    latest = memory.summary()
    assert latest["view"]["frame_id"] == 14
    assert latest["shelves"][0]["products"][0]["observations"] == 1
    assert latest["shelves"][0]["occupied"] == [[0, 0, 0.4, 0.2]]
    memory.reset()
    memory.observe(empty, downward(), stamp=1.0, frame_id=1)
    assert memory.summary()["shelves"][0]["free"] == [[0, 0, 0.4, 0.2]]


@pytest.mark.parametrize("other_view", [False, True])
def test_repeated_unidentified_exposure_accepts_inline_detections_only(other_view):
    memory = shelf_memory()
    bottle = dict(sku="spring", bottom_xyz=[0.05, 0.05, 0.5])
    earlier = rgbd(np.full((60, 120), 0.9))
    memory.observe(earlier, downward(), stamp=1.0)
    if other_view:
        memory.observe(earlier, downward(), stamp=1.0, camera="left_wrist")
    newer = rgbd(np.full((60, 120), 0.8))
    memory.observe(newer, downward(), stamp=1.0, detections=[bottle])
    with pytest.raises(ValueError, match="exposure"):
        memory.record([dict(bottle, sku="old")], stamp=1.0)
    assert [row["sku"] for row in memory.summary()["shelves"][0]["products"]] == ["spring"]
    memory.observe(rgbd(np.full((60, 120), 0.9), tick=2), downward(), stamp=2.0)
    memory.record([bottle], stamp=2.0)


def test_same_sku_records_are_spatial_and_require_the_right_exposure():
    memory = shelf_memory()
    frame = rgbd(np.full((60, 120), 0.9))
    memory.observe(frame, downward(), stamp=1.0, frame_id=13)
    detections = [
        dict(sku="spring", bottom_xyz=[0.05, 0.05, 0.5], uncertainty_mm=3),
        dict(sku="spring", bottom_xyz=[0.25, 0.05, 0.5], uncertainty_mm=5),
        dict(sku="spring", bottom_xyz=None),
        dict(sku="spring", bottom_xyz=[0.05, 0.05, 0.71]),
    ]
    with pytest.raises(ValueError):
        memory.record(detections, stamp=0.9)
    with pytest.raises(ValueError):
        memory.record(detections, stamp=1.0, frame_id=12)
    memory.record(detections, stamp=1.0, frame_id=13)
    memory.record(detections, stamp=1.0)
    low, high, right = memory.summary()["shelves"]
    assert [p["uncertainty_mm"] for p in low["products"]] == [3, 5]
    assert [p["bottom_xyz"] for p in low["products"]] == [d["bottom_xyz"] for d in detections[:2]]
    assert high["products"] == right["products"] == []

    memory.observe(frame, downward(), stamp=1.0, frame_id=14, detections=detections[:2])
    assert len(memory.summary()["shelves"][0]["products"]) == 2
    memory.observe(rgbd(np.ones((60, 60)), tick=2), downward(x=0.1), stamp=2.0)
    low = memory.summary()["shelves"][0]
    assert low["products"] == []
    assert [p["bottom_xyz"] for p in low["history"][0]["products"]] == [[0.25, 0.05, 0.5]]
    memory.reset()
    assert memory.summary()["shelves"][0]["history"] == []


@pytest.mark.parametrize("xs", [(0.062, 0.055), (0.055, 0.062)])
@pytest.mark.parametrize("separate", [False, True])
def test_same_exposure_duplicate_does_not_hide_a_nearer_history(xs, separate):
    memory = shelf_memory()

    def bottle(x):
        return dict(sku="spring", bottom_xyz=[x, 0.05, 0.5])

    for tick in (1, 2, 3):
        frame = rgbd(np.full((60, 120), 0.9), tick=tick)
        detections = [bottle(0.050)] if tick < 3 else [bottle(x) for x in xs]
        memory.observe(
            frame, downward(), stamp=float(tick), frame_id=tick, detections=detections[:1] if separate else detections
        )
    if separate:
        memory.record(detections[1:], stamp=3.0, frame_id=3)
    low = memory.summary()["shelves"][0]
    assert [(p["bottom_xyz"][0], p["observations"]) for p in low["products"]] == [(0.055, 3)]
    assert not any(h["products"] for h in low["history"])
    memory.observe(rgbd(np.full((60, 120), 0.9), tick=4), downward(x=1.2), stamp=4.0, frame_id=4)
    low = memory.summary()["shelves"][0]
    assert [p["observations"] for h in low["history"] for p in h["products"]] == [3]


def test_one_new_fit_can_update_only_one_nearby_sku_history():
    memory = shelf_memory()
    for tick, x in enumerate((0.050, 0.050, 0.050, 0.062, 0.055), start=1):
        bottle = dict(sku="spring", bottom_xyz=[x, 0.05, 0.5])
        frame = rgbd(np.full((60, 120), 0.9), tick=tick)
        memory.observe(frame, downward(), stamp=float(tick), frame_id=tick, detections=[bottle])
    low = memory.summary()["shelves"][0]
    assert [p["observations"] for p in low["products"]] == [4]
    assert [p["bottom_xyz"][0] for h in low["history"] for p in h["products"]] == [0.062]


def test_rotated_layer_fuses_repeated_fits_and_expires_candidates_on_relocalization():
    memory = shelf_memory()
    depth = np.full((60, 120), 0.9)
    first = dict(sku="spring", bottom_xyz=[0.25, 0.05, 0.9], fit_residual_mm=2.1)
    memory.observe(rgbd(depth), downward(z=1.9), stamp=1.0, frame_id=1, detections=[first])
    scene = memory.summary()
    product = scene["shelves"][1]["products"][0]
    np.testing.assert_allclose(product["local_xyz"], [0.05, 0.15, 0])
    assert product["uncertainty_mm"] is None and product["fit_residual_mm"] == 2.1
    # A model-side edit to the returned observation cannot rewrite spatial memory.
    product["bottom_xyz"][0] = 1.2
    next_fit = dict(sku="spring", bottom_xyz=[0.252, 0.05, 0.9])
    memory.observe(rgbd(depth, tick=2), downward(x=0.22, z=1.9), stamp=2.0, frame_id=2, detections=[next_fit])
    high = memory.summary()["shelves"][1]
    assert high["history"] == []
    assert len(high["products"]) == 1
    assert high["products"][0]["observations"] == 2
    assert high["products"][0]["bottom_xyz"] == next_fit["bottom_xyz"]
    memory.reset()
    with pytest.raises(ValueError):
        memory.record([next_fit], stamp=2.0, frame_id=2)
    assert memory.summary()["shelves"][1]["products"] == []


def test_self_mask_and_no_depth_do_not_admit_product_hints():
    memory = shelf_memory()
    frame = rgbd(np.full((60, 120), 0.9))
    detections = [dict(sku="spring", bottom_xyz=[0.25, 0.05, 0.5])]
    memory.observe(frame, downward(), stamp=1.0, detections=detections)
    assert len(memory.summary()["shelves"][0]["products"]) == 1
    own = np.ones(frame.depth_m.shape, bool)
    memory.observe(frame, downward(), stamp=1.0, self_mask=own, detections=detections)
    low = memory.summary()["shelves"][0]
    assert low["history"] == low["products"] == low["occupied"] == low["free"] == []
    with pytest.raises(ValueError):
        memory.record(detections, stamp=1.0, camera="wrist")


def test_retrieve_memory_finds_each_bottle_by_sku_or_shelf_without_modifying_the_snapshot():
    memory = shelf_memory()
    fits = [
        dict(sku="Coke375", bottom_xyz=[0.25, 0.125, 0.9]),
        dict(sku="Coke375", bottom_xyz=[0.125, 0.125, 0.9]),
        dict(sku="Coke375", bottom_xyz=[0.375, 0.125, 0.9]),
        dict(sku="spring", bottom_xyz=[0.10, 0.05, 0.9]),
    ]
    memory.observe(rgbd(np.full((60, 120), 0.9)), downward(z=1.9), stamp=1.0, frame_id=4, detections=fits)
    memory.record(fits, stamp=1.0, frame_id=4)
    snapshot = memory.summary(stamp=1.0)
    result = retrieve_memory(snapshot, sku="Coke375", shelf="left")
    assert result["map"] == {"name": "store", "revision": "day1"}
    assert result["hint_only"] and not result["history"]
    near, edge, far = sorted(result["current"], key=lambda p: p["bottom_xyz"])
    assert far["shelf"] == "left" and far["level"] == "high"
    assert near["bottom_xyz"] == [0.125, 0.125, 0.9]
    np.testing.assert_allclose(near["local_xyz"], [0.125, 0.275, 0])
    assert edge["view"]["frame_id"] == 4 and edge["observations"] == 1
    assert retrieve_memory(snapshot, shelf="right")["current"] == []
    assert len(retrieve_memory(snapshot, sku="Coke375")["current"]) == 3
    assert len(retrieve_memory(snapshot, shelf="left")["current"]) == 4
    near["bottom_xyz"][0] = 10
    edge["view"]["frame_id"] = 5
    assert snapshot == memory.summary(stamp=1.0)


def test_retrieve_memory_keeps_older_exposures_separate_and_does_not_survive_map_reset():
    memory = shelf_memory()
    depth = np.full((60, 120), 0.9)
    for tick, x in enumerate((0.2, 1.2), 1):
        fit = dict(sku="spring", bottom_xyz=[x, 0.05, 0.5])
        memory.observe(rgbd(depth, tick=tick), downward(x=x), stamp=float(tick), frame_id=tick, detections=[fit])
    snapshot = memory.summary(stamp=2.0)
    result = retrieve_memory(snapshot, sku="spring")
    assert [(p["shelf"], p["view"]["stamp"]) for p in result["current"]] == [("right", 2.0)]
    assert [(p["shelf"], p["view"]["stamp"]) for p in result["history"]] == [("left", 1.0)]
    assert retrieve_memory(snapshot, shelf="right")["history"] == []
    past = retrieve_memory(memory.summary(stamp=3.0), shelf="right")
    assert not past["current"] and past["history"][0]["view"]["frame_id"] == 2
    memory.reset()
    empty = retrieve_memory(memory.summary(stamp=3.0), sku="spring")
    assert empty["current"] == empty["history"] == []


@pytest.mark.parametrize("filters", [dict(shelf=""), dict(sku=123), dict(sku=" ")])
def test_retrieve_memory_rejects_invalid_filters_even_on_an_empty_map(filters):
    with pytest.raises(ValueError):
        retrieve_memory(shelf_memory().summary(stamp=0.0), **filters)


@pytest.mark.usefixtures("sku_packages")
def test_company_sku_search_keeps_measured_identity_and_does_not_merge_other_ids():
    shelves = shelf_memory()
    cn = dict(domain="beverage", sku_id="900001", sku_name="芬达零卡橙味瓶装500毫升", confidence=0.96)
    other = dict(cn, sku_id="900002", sku_name="常规包装芬达零卡橙味塑料瓶500ml")
    fit = dict(sku="REN2304-00381", bottom_xyz=[0.2, 0.05, 0.5], fit_residual_mm=1.2)
    for tick, label in enumerate((cn, cn, other), 1):
        shelves.observe(rgbd(np.full((60, 120), 0.9), tick=tick), downward(), stamp=float(tick), frame_id=tick)
        shelves.record([dict(fit, classification=label)], stamp=float(tick), frame_id=tick)
        snapshot = shelves.summary()
        (by_id,) = retrieve_memory(snapshot, sku=label["sku_id"], shelf="left")["current"]
        assert by_id["observations"] == (2 if tick == 2 else 1)
        assert by_id["classification"] == label
        assert by_id["sku"] == "REN2304-00381"
        assert retrieve_memory(snapshot, sku="REN2304-00381")["current"] == [by_id]
        by_id["classification"]["sku_id"] = "other"
        assert snapshot["shelves"][0]["products"][0]["classification"] == label
    old = retrieve_memory(snapshot, sku="900001")
    assert old["current"] == [] and old["history"][0]["view"]["frame_id"] == 2


@pytest.mark.usefixtures("sku_packages")
def test_mismatched_classification_cannot_enter_a_measured_shelf():
    shelves = shelf_memory()
    shelves.observe(rgbd(np.full((60, 120), 0.9)), downward(), stamp=1.0, frame_id=1)
    label = dict(domain="beverage", sku_id="900004", sku_name="可口可乐瓶装600毫升", confidence=0.99)
    shelves.record([dict(sku="Coke375", bottom_xyz=[0.2, 0.05, 0.5], classification=label)], stamp=1.0, frame_id=1)
    assert not retrieve_memory(shelves.summary())["current"]


def test_oblique_front_view_recovers_the_support_plane():
    # Camera looking forward and down. Axial depth varies with each row.
    memory = shelf_memory()
    pose = np.array([[1, 0, 0, 0.2], [0, -0.6, 0.8, -0.7], [0, -0.8, -0.6, 1.1], [0, 0, 0, 1]])
    v = np.arange(120, dtype=float) + 0.5
    depth = 0.6 / (0.6 + 0.8 * (v - 60) / 300)
    memory.observe(rgbd(np.tile(depth[:, None], (1, 180))), pose, stamp=1.0)
    assert memory.summary()["shelves"][0]["free"] == [[0, 0, 0.4, 0.2]]


def rasterize(level, shape):
    """Read the exposed metric rectangles at known 10 cm cell centres."""
    y, x = (np.indices(shape) + 0.5) / 10
    state = np.full(shape, "unknown", dtype="U8")
    for label in ("free", "occupied"):
        for x0, y0, x1, y1 in level[label]:
            cells = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
            assert (state[cells] == "unknown").all()
            state[cells] = label
    return state


@pytest.mark.parametrize("target, x, z", [(0, 0.2, 1.5), (1, 0.2, 1.9), (2, 1.2, 1.5)])
def test_per_level_metrics_for_single_item_occlusion_packing_and_emptying(target, x, z):
    """Score all cells, including physically unchanged contents behind an occluder."""
    memory = shelf_memory()
    estimates, truth, visible = [], [], []
    wrong_layer = 0
    for tick, case in enumerate(("empty", "single", "occluded", "packed", "cleared")):
        depth = np.ones((60, 120))
        contents = np.full((2, 4), "free", dtype="U8")
        seen = np.ones((2, 4), bool)
        if case in ("single", "occluded"):
            depth[30:, 30:60] = 0.9
            contents[0, 1] = "occupied"
        if case == "occluded":
            # An occluder outside both deck volumes hides the item and one free square.
            depth[30:, 30:90] = 0.2
            seen[0, 1:3] = False
        if case == "packed":
            depth[:] = 0.9
            contents[:] = "occupied"
        if target == 1:
            contents, seen = np.rot90(contents), np.rot90(seen)

        memory.observe(rgbd(depth, tick=tick), downward(x=x, z=z), stamp=float(tick))
        shelves = memory.summary()["shelves"]
        for index, level in enumerate(shelves):
            if index != target:
                wrong_layer += 8 - level["unknown_cells"]
        estimates.append(rasterize(shelves[target], contents.shape))
        truth.append(contents)
        visible.append(seen)

    prediction, expected, observed = map(np.asarray, (estimates, truth, visible))
    free, vacant = prediction == "free", expected == "free"
    occupied, item = prediction == "occupied", expected == "occupied"
    changed = expected[1:] != expected[:-1]
    metrics = dict(
        free_missed=int((vacant & ~free).sum()),
        free_false=int((free & ~vacant).sum()),
        occupied_missed=int((item & ~occupied).sum()),
        occupied_false=int((occupied & ~item).sum()),
        wrong_layer_cells=wrong_layer,
        delayed_changes=int((changed & (prediction[1:] != expected[1:])).sum()),
        changed_cells=int(changed.sum()),
        free_iou=float((free & vacant).sum() / (free | vacant).sum()),
        visible_free_iou=float((free & vacant & observed).sum() / ((free | vacant) & observed).sum()),
        coverage=float((prediction != "unknown").mean()),
    )
    print(shelves[target]["name"], shelves[target]["level"], json.dumps(metrics))
    assert metrics == dict(
        free_missed=1,
        free_false=0,
        occupied_missed=1,
        occupied_false=0,
        wrong_layer_cells=0,
        delayed_changes=0,
        changed_cells=16,
        free_iou=29 / 30,
        visible_free_iou=1,
        coverage=38 / 40,
    )
    np.testing.assert_array_equal(prediction[observed], expected[observed])
    assert (prediction[~observed] == "unknown").all()


def test_trinary_to_ros_retains_unknown_cells(tmp_path):
    path = map_file(tmp_path)
    source = StaticMap.load(path, name="shop", revision="1")
    (tmp_path / "aisle.pgm").write_bytes(b"P5\n3 2\n255\n" + source.pixels())
    metadata = yaml.safe_load(path.read_text())
    metadata.update(free_thresh=0.25, occupied_thresh=0.65)
    path.write_text(yaml.safe_dump(metadata))
    ros = StaticMap.load(path, name="shop", revision="1")
    for x in (-0.75, -0.25, 0.25):
        for y in (2.25, 2.75):
            assert source.at(x, y) == ros.at(x, y)


@pytest.mark.parametrize("barrier", [100, -1])
def test_static_standoff_splits_at_obstacles_and_unknown_cells(barrier):
    cells = np.zeros((30, 60), np.int8)
    cells[:, 30] = barrier
    grid = StaticMap("aisle", "test", (0, 0, 0), 0.1, cells)
    spans = grid.standoff_intervals([5.0, 1.5], [1, 0], 0.5)
    assert len(spans) == 2
    assert spans[0][0] == 0.0 and 1.35 < spans[0][1] < 1.4
    assert 2.5 < spans[1][0] < 2.55 and 4.48 <= spans[1][1] < 4.5
    assert grid.standoff_intervals([5, 0.2], [1, 0], 0.5) == []
    assert grid.standoff_intervals([0, 1.5], [1, 0], 0.5) == []
    assert grid.standoff_intervals([5, 1.5], [1, 0], 1.51) == []


def test_static_standoff_conservatively_bounds_oblique_and_dynamic_envelopes():
    cells = np.zeros((50, 50), np.int8)
    cells[23:26, 25:29] = 100
    grid = StaticMap("aisle", "test", (-2.5, -2.5, 0), 0.1, cells)
    point, direction = [1.6, 1.6], [0.7071068, 0.7071068]
    small = grid.standoff_intervals(point, direction, 0.34)
    large = grid.standoff_intervals(point, direction, 0.70)
    assert len(small) == len(large) == 2
    assert large[0][1] < small[0][1] and large[1][0] > small[1][0]
    for low, high in large:
        for d in np.linspace(low, high, 41):
            center = point - d * np.asarray(direction)
            nearest = np.clip(center, [0, -0.2], [0.4, 0.1])
            assert np.linalg.norm(center - nearest) > 0.70
            assert max(abs(center)) + 0.70 < 2.5
