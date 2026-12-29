"""Metric camera observations independent of scene identities and robot state."""

from types import SimpleNamespace

import numpy as np
import pytest

from examples.hei_rebot.perception import spatial


def snapshot(**patch):
    args = dict(
        rgb=np.zeros((5, 7, 3), np.uint8),
        tick=24,
        depth_m=np.full((5, 7), 2.0),
        K=np.array([[4.0, 0, 3.5], [0, 8, 2.5], [0, 0, 1]]),
        world_from_camera=np.array([[0, 0, 1, 3], [-1, 0, 0, 2], [0, -1, 0, 1], [0, 0, 0, 1.0]]),
        source="rgbd",
    )
    return spatial.Frame(**(args | patch))


@pytest.mark.parametrize("source", ["rgbd", "predicted", "sim_rgbd"])
def test_pixel_center_projection_uses_axial_depth_and_rotated_translated_camera(source):
    frame = snapshot(source=source)
    result = frame.point([4, 1])
    assert result["camera_xyz"] == pytest.approx([0.5, -0.25, 2])
    assert result["world_xyz"] == pytest.approx([5, 1.5, 1.25])
    assert result["status"] == "completed"
    assert frame.point([3, 2])["world_xyz"] == [5, 2, 1]
    assert result["uncertainty_mm"] is None


@pytest.mark.parametrize("degrees", [0, 32, 90])
def test_surface_tilt_uses_world_up_not_the_optical_axis(degrees):
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    pose = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])
    frame = snapshot(
        rgb=np.zeros((15, 15, 3), np.uint8),
        depth_m=np.full((15, 15), 0.6),
        K=[[500, 0, 7.5], [0, 500, 7.5], [0, 0, 1]],
        world_from_camera=pose,
    )
    assert frame.point([7, 7])["surface_tilt_deg"] == degrees
    assert "surface_tilt_deg" not in frame.point([0, 0])
    frame.depth_m[:, :7] += 0.08
    assert "surface_tilt_deg" not in frame.point([7, 7])
    assert frame.point([7, 7])["status"] == "completed"
    frame.depth_m[:, :7] = np.nan
    assert "surface_tilt_deg" not in frame.point([7, 7])
    frame.depth_m[:] = np.where(np.indices((15, 15))[0] % 2, 0.6, 0.605)
    assert "surface_tilt_deg" not in frame.point([7, 7])


def test_frame_owns_data_and_cannot_promote_camera_point_to_world():
    z = np.ones((5, 7))
    frame = snapshot(depth_m=z, world_from_camera=None)
    z[:] = 0
    result = frame.point([3, 2])
    assert result["reason"] == "uncalibrated_view"
    assert "surface_tilt_deg" not in result
    assert result["world_xyz"] is None
    assert result["camera_xyz"] == [0, 0, 1]


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_invalid_pixel_cannot_borrow_depth_from_neighbor(bad):
    z = np.ones((5, 7))
    z[0, 0] = bad
    result = snapshot(depth_m=z).point([0, 0])
    assert result["world_xyz"] is result["camera_xyz"] is None
    assert result["reason"] == "invalid_depth"


def test_missing_depth_and_out_of_image_are_different():
    frame = spatial.Frame(rgb=np.zeros((5, 7, 3), np.uint8), tick=2)
    assert frame.point([0, 0])["reason"] == "no_depth"
    for pixel in ([-1, 0], [7, 1], [5, 5]):
        with pytest.raises(ValueError, match="outside"):
            frame.point(pixel)


@pytest.mark.parametrize(
    "bad",
    [
        dict(depth_m=np.zeros((7, 5))),
        dict(depth_m=np.ones((5, 7), np.uint16)),
        dict(K=np.zeros((3, 3))),
        dict(K=np.full((3, 3), np.nan)),
        dict(world_from_camera=np.diag([1, 1, -1, 1])),
        dict(world_from_camera=np.eye(3)),
        dict(source="unknown"),
        dict(source="none"),
        dict(K=None),
    ],
)
def test_bad_depth_units_alignment_and_calibration_fail_explicitly(bad):
    with pytest.raises(ValueError):
        snapshot(**bad)


def test_renderer_restores_rgb_and_does_not_read_scene_targets():
    class Renderer:
        depth = False

        def enable_depth_rendering(self):
            self.depth = True

        def disable_depth_rendering(self):
            self.depth = False

        def render(self):
            assert self.depth
            depth = np.ones((5, 7))
            depth[1, 1] = 10.0
            return depth

    renderer = Renderer()
    sim = SimpleNamespace(
        renderer=renderer,
        ticks=30,
        rgb=lambda _: np.zeros((5, 7, 3), np.uint8),
        model=SimpleNamespace(
            camera=lambda _: SimpleNamespace(id=0),
            cam_fovy=[90],
            stat=SimpleNamespace(extent=2.0),
            vis=SimpleNamespace(map=SimpleNamespace(zfar=5.0)),
        ),
        data=SimpleNamespace(cam_xpos=np.array([[1, 2, 3.0]]), cam_xmat=np.eye(3).reshape(1, 9)),
    )
    frame = spatial.capture_sim_rgbd(sim, "front")
    assert frame.tick == 30 and frame.source == "sim_rgbd"
    assert frame.point([3, 2])["world_xyz"] == [1, 2, 2]
    assert frame.point([4, 3])["world_xyz"] == pytest.approx([1.4, 1.6, 2])
    assert frame.point([1, 1])["reason"] == "invalid_depth"
    assert not renderer.depth

    # The controlled map fixture cannot consult simulator world transforms.
    del sim.data
    bare = spatial.capture_sim_rgbd(sim, "front", include_world_pose=False)
    assert bare.world_from_camera is None
    np.testing.assert_array_equal(bare.depth_m, frame.depth_m)
    np.testing.assert_array_equal(bare.K, frame.K)
    np.testing.assert_array_equal(bare.rgb, frame.rgb)
    assert not renderer.depth

    def fail():
        raise RuntimeError("no depth")

    renderer.render = fail
    with pytest.raises(RuntimeError, match="no depth"):
        spatial.capture_sim_rgbd(sim, "front")
    assert not renderer.depth


@pytest.mark.parametrize("camera", ["left_wrist", "right_wrist"])
def test_wrist_capture_never_reads_depth(camera):
    rgb = np.full((5, 7, 3), 42, np.uint8)
    model = SimpleNamespace(camera=lambda _: SimpleNamespace(id=0), cam_fovy=[70])
    sim = SimpleNamespace(ticks=30, rgb={camera: rgb}.__getitem__, model=model)
    frame = spatial.capture_sim_rgbd(sim, camera)
    assert frame.source == "none" and frame.tick == 30
    np.testing.assert_array_equal(frame.rgb, rgb)
    assert frame.point([3, 2])["reason"] == "no_depth"
    assert frame.locate_bottle({"pixel_xy": [3, 2], "box_xyxy": [0, 0, 6, 4]}, "Coke375")["reason"] == "no_depth"


def test_sensor_exposure_is_independent_of_the_previous_view():
    import mujoco as mj

    # MuJoCo centres the rendered infinite plane on a camera-aligned grid.
    model = mj.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom type="plane" size="0 0 0.05"/>
        <camera name="front" pos="18 0 1"/>
        <camera name="left_wrist" pos="-17 0 0.5"/>
        </worldbody></mujoco>""")
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    scene = mj.MjvScene(model, maxgeom=8)
    sim = SimpleNamespace(model=model, data=d, renderer=None, ticks=0, optical_backend="mujoco")

    def prepare(camera):
        sim.renderer = SimpleNamespace(scene=scene)
        cam = mj.MjvCamera()
        cam.type = mj.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = model.camera(camera).id
        mj.mjv_updateScene(model, d, mj.MjvOption(), None, cam, mj.mjtCatBit.mjCAT_ALL, scene)

    def rgb(camera):
        prepare(camera)
        return np.zeros((2, 3, 3), np.uint8)

    sim.prepare_camera = prepare
    sim.rgb = rgb
    first = spatial.capture_station_sensor(sim, "left_wrist")
    at_start = scene.geoms[0].pos.copy()
    prepare("left_wrist")
    reference = scene.geoms[0].pos.copy()
    prepare("front")
    switched = spatial.capture_station_sensor(sim, "left_wrist")
    np.testing.assert_array_equal(scene.geoms[0].pos, reference)
    np.testing.assert_array_equal(at_start, reference)
    np.testing.assert_array_equal(d.geom_xpos[0], np.zeros(3))
    assert first.tick == switched.tick == 0 and first.world_from_camera is switched.world_from_camera is None


def test_depth_fit_uses_local_mask_and_full_frame_pixel_coordinates(monkeypatch):
    rgb = np.zeros((50, 73, 3), np.uint8)
    z = np.full(rgb.shape[:2], 5.0)
    u, v = np.mgrid[-15:16, -15:16]
    z[19:, 42:] = np.where(u**2 + v**2 <= 14**2, 1.0, np.nan)
    box = dict(pixel_xy=[57, 34], box_xyxy=[42, 19, 73, 50], polygon_xy=[[42, 19], [72, 19], [72, 49], [42, 49]])
    K = np.array([[1000, 0, 25.5], [0, 1000, 24.5], [0, 0, 1.0]])
    fill = spatial.cv2.fillPoly
    sizes = []

    def mask(image, *args, **kwargs):
        sizes.append(image.shape)
        return fill(image, *args, **kwargs)

    monkeypatch.setattr(spatial.cv2, "fillPoly", mask)
    item = spatial.Frame(rgb, 7, z, K, np.eye(4), "rgbd").locate_bottle(box, "Coke375")
    assert item["cap_patch_xyz"] == pytest.approx([0.032, 0.010, 1.0])
    assert sizes == [(31, 31)]


def test_concave_sam_region_uses_foreground_pixel_instead_of_background():
    from examples.hei_rebot.perception.client import product_hint

    outline = [[25, 30], [85, 30], [85, 45], [40, 45], [40, 100], [85, 100], [85, 115], [25, 115]]
    rgb = np.zeros((120, 100, 3), np.uint8)
    depth = np.full((120, 100), 2.0)
    spatial.cv2.fillPoly(depth, [np.array(outline, np.int32)], 0.75)
    (region,) = product_hint(lambda rgb, prompt: dict(prompt=prompt, outlines=[outline]), rgb, "bottle")
    assert region["box_xyxy"] == [25, 30, 86, 116] and depth[73, 55] == 2.0
    u, v = region["pixel_xy"]
    assert depth[v, u] == 0.75
    depth[v, u] = np.nan
    frame = spatial.Frame(rgb, 7, depth, np.eye(3), np.eye(4), "rgbd")
    item = frame.locate_bottle(region, "Coke375")
    u, v = item["pixel_xy"]
    assert depth[v, u] == 0.75
    assert np.isnan(depth[region["pixel_xy"][1], region["pixel_xy"][0]])


def test_partial_cap_requires_calibrated_metric_depth_and_keeps_missing_geometry():
    rgb = np.zeros((31, 31, 3), dtype=np.uint8)
    u, v = np.mgrid[-15:16, -15:16]
    z = np.where(u**2 + v**2 <= 14**2, 1.0, np.nan)
    K = np.array([[1000, 0, 15.5], [0, 1000, 15.5], [0, 0, 1.0]])
    pose = np.eye(4)
    pose[:3, 3] = [0.2, -0.3, 0.5]
    box = dict(pixel_xy=[15, 15], box_xyxy=[0, 0, 31, 31], polygon_xy=[[0, 0], [30, 0], [30, 30], [0, 30]])
    for source in ("predicted", "sim_rgbd", "rgbd"):
        item = spatial.Frame(rgb, 2, z, K, pose, source).locate_bottle(box, "Coke375")
        assert item["cap_patch_xyz"] == pytest.approx([0.2, -0.3, 1.5])
        assert item["status"] == "unlocated" and item["reason"] == "insufficient_geometry"
        assert item["bottom_xyz"] is item["center_xyz"] is item["fit_residual_mm"] is None
    assert "cap_patch_xyz" not in spatial.Frame(rgb, 2).locate_bottle(box, "Coke375")


@pytest.mark.parametrize(
    "height, hint",
    [
        (0.01, "possible_floor_carton"),
        (0.05, "unknown"),
        (0.09, "likely_shelf"),
        (0.7, "likely_shelf"),
        (-0.2, "unknown"),
    ],
)
def test_source_is_a_geometric_hint_not_an_instance_label(height, hint):
    assert spatial.support_hint([0.6, -0.5, height], None) == hint
    assert spatial.support_hint(None, None) == "unknown"
    assert spatial.support_hint(None, [0.58, 0.7]) == "elevated"
    assert spatial.support_hint(None, [0.01, 0.18]) == "unknown"


def test_floor_geometry_uses_optical_axis_height_and_real_depth_without_leaking_xy():
    frame = snapshot()
    # Last row v=4 is two pixels below centre at fy=8. A 1m-high level camera
    # intersects the ground 4m away, but the measured surface is only 2m away.
    floor = frame.camera_info()["floor_view"]
    assert floor["forward_xy"] == [1, 0]
    assert floor["height_m"] == 1
    assert floor["bottom_ray_m"] == 4
    assert floor["low_surface_m"] == 0.5
    t = frame.world_from_camera.copy()
    t[:2, 3] = [1234, 5678]
    assert snapshot(world_from_camera=t).camera_info()["floor_view"] == floor
    missing = snapshot(depth_m=np.full((5, 7), np.nan))
    assert missing.camera_info()["floor_view"]["low_surface_m"] is None
    assert "floor_view" not in snapshot(world_from_camera=None).camera_info()


def test_partial_fov_with_no_floor_intersection_is_explicit():
    frame = snapshot(world_from_camera=np.eye(4))
    frame.world_from_camera[2, 3] = 1
    assert frame.camera_info()["floor_view"]["bottom_ray_m"] is None
    assert frame.camera_info()["floor_view"]["forward_xy"] is None
