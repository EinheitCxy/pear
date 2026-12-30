"""Raycast a product without passing any scene or SKU to the proposal code."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("hei_robot_mujoco_physics_scene")
from examples.hei_rebot.perception.spatial import Frame
from examples.hei_rebot.sim import DEFAULT_ARM_Q

MEASURED = [*DEFAULT_ARM_Q.tolist(), -4.5] * 2 + [0.0] * 4
CENTER = np.array([0.535, 0.155, 0.755])


def view(tilt=0, radius=0.028, center=CENTER, yaw=0, capped=False, cap_radius=None, scale=1):
    # HEI front optical frame at -100 mm lift. The wall is the only object in the test crop.
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("ZX", [-90, -125], degrees=True).as_matrix()
    pose[:3, 3] = [0.1177, -0.0004, 1.2117]
    f = 310 * scale
    cx, cy = 160 * scale, 120 * scale
    k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    y, x = np.indices((2 * cy, 2 * cx))
    rays = np.stack([(x + 0.5 - cx) / f, (y + 0.5 - cy) / f, np.ones_like(y)], axis=-1) @ pose[:3, :3].T
    axis = Rotation.from_euler("ZX", [yaw, -tilt], degrees=True).apply([0, 0, 1])
    delta = pose[:3, 3] - center
    normal = rays - (rays @ axis)[..., None] * axis
    a = (normal**2).sum(axis=-1)
    b = normal @ delta
    walls = [(radius, -0.09, 0.09)] if cap_radius is None else [(radius, -0.09, 0.06), (cap_radius, 0.06, 0.09)]
    depth = np.full(x.shape, 2.5)
    for r, low, high in walls:
        c = delta @ delta - (delta @ axis) ** 2 - r**2
        discriminant = b * b - a * c
        z = (-b - np.sqrt(discriminant.clip(min=0))) / a
        height = delta @ axis + z * (rays @ axis)
        hit = (discriminant > 0) & (height > low) & (height < high) & (z > 0)
        depth[hit] = np.minimum(depth[hit], z[hit])
    if capped:
        top = (0.09 - delta @ axis) / (rays @ axis)
        cap = (top > 0) & (np.linalg.norm(delta + top[..., None] * rays - axis * 0.09, axis=-1) <= walls[-1][0])
        depth = np.where(cap, np.minimum(depth, top), depth)
    hit = depth < 2.5
    u, v = x[hit], y[hit]
    box = [int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1]
    return Frame(np.zeros((*depth.shape, 3), np.uint8), 42, depth, k, pose, "rgbd"), box, axis


@pytest.mark.parametrize("angle", [0, 32, 90])
def test_horizontal_regrasp_crosses_the_bottle_axis(angle):
    from examples.hei_rebot.robot.grasps import observed_grasps

    frame, box, axis = view(angle, capped=True, center=CENTER + [0, 0, 0.2])
    out = observed_grasps(frame, box, MEASURED, horizontal_only=True)
    assert out["count"] > 0, out
    for g in out["candidates"]:
        approach = Rotation.from_quat(g["quaternion_xyzw"]).as_matrix()[:, 2]
        assert g["approach"] == "side" and abs(approach[2]) < 1e-8
        assert abs(approach @ axis) < 0.025
        np.testing.assert_allclose(g["xyz"] - 0.070 * approach, g["pre_xyz"], atol=1e-8)


@pytest.mark.parametrize("angle", [0, 32, 90])
def test_unknown_package_tracks_axis_and_tcp(angle):
    from examples.hei_rebot.robot.grasps import observed_grasps

    frame, box, axis = view(angle)
    out = observed_grasps(frame, box, MEASURED, arm="left", top_k=2)
    json.dumps(out, allow_nan=False)
    assert 1 <= out["count"] <= 2, out
    assert abs(np.dot(out["axis_xyz"], axis)) > 0.999
    for g in out["candidates"]:
        assert g["arm"] == "left"
        assert g["width_m"] == pytest.approx(0.056, abs=0.002)
        rot = Rotation.from_quat(g["quaternion_xyzw"]).as_matrix()
        assert abs(rot[:, 0] @ axis) < 0.03
        assert np.linalg.norm(np.cross(g["contact_xyz"] - CENTER, axis)) < 0.002
        assert np.subtract(g["xyz"], g["pre_xyz"]) == pytest.approx(0.07 * rot[:, 2])
        assert np.linalg.norm(np.cross(np.subtract(g["contact_xyz"], g["xyz"]), rot[:, 2])) < 1e-5
        assert "passed" not in g


def test_rejects_oversize_flat_and_invalid_surfaces():
    from examples.hei_rebot.robot.grasps import observed_grasps

    frame, box, _ = view(radius=0.044)
    assert observed_grasps(frame, box, MEASURED)["reason"] == "too_wide"
    for z in [0.65, np.nan, 0]:
        frame.depth_m.fill(z)
        assert observed_grasps(frame, box, MEASURED)["count"] == 0


def test_blockers_and_joint_limits_are_distinct():
    from examples.hei_rebot.robot.grasps import observed_grasps

    frame, box, _ = view()
    y, x = np.indices(frame.depth_m.shape)
    bg = frame.depth_m > 2
    # A visible wall just behind the package fills the open finger path.
    t = frame.world_from_camera
    direction = frame._camera(x, y, np.ones_like(x)) @ t[:3, :3].T
    wall = (CENTER[0] + 0.012 - t[0, 3]) / direction[..., 0]
    frame.depth_m[bg] = wall[bg]
    assert observed_grasps(frame, box, MEASURED)["reason"] == "blocked"
    far, box, _ = view(center=np.array([1.35, 0.155, 0.4]))
    assert observed_grasps(far, box, MEASURED)["reason"] == "unreachable"


@pytest.mark.parametrize("angle", [0, 32, 90])
def test_live_cell_uses_only_selected_frame_and_replays_measurements(angle):
    pytest.importorskip("pyrualean")
    pytest.importorskip("rpent")
    from test_hei_restock_observation_on_cpu import Inputs, fixture_observation

    from examples.hei_rebot.agent import Agent
    from examples.hei_rebot.restocking.samples import _check_measurement, _student_payload

    frame, box, _ = view(angle, center=CENTER + [0, 0, 0.2])
    sim = Inputs()
    original = sim.state()
    sim.state = lambda: dict(original, measured=MEASURED.copy())
    captures = []

    def capture(camera):
        captures.append(camera)
        return frame if camera == "front" else Frame(sim.rgb(camera), sim.ticks)

    agent = Agent(sim, capture=capture)
    body = fixture_observation(agent)
    assert "execute_grasp" not in agent.cells.tools
    pixel = [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2]
    cmd = f'p=robo.propose_grasps(frame_id=f["frame_id"],box_xyxy={box},arm="right",top_k=1)'
    receipt = agent.execute(f'f=robo.pixel_to_world(camera="front",pixel_xy={pixel})\n{cmd}')
    assert not receipt["exception"], receipt
    assert "box_xyxy" in body["messages"][0]["content"].split("robo.propose_grasps")[-1]
    call = receipt["call_results"][-1]
    p = call["result"]
    assert p["count"] == 1 and p["capture_tick"] == 42 and p["depth_source"] == "rgbd"
    assert p["candidates"][0]["arm"] == "right"
    assert p["candidates"][0]["approach"] == "side"
    assert captures == ["front", "left_wrist", "right_wrist"]
    assert not agent.bridge.ledger.records[-1].stateful and sim.ticks == 42
    assert sim.secret not in json.dumps(receipt, allow_nan=False)
    report = dict(steps=42, depth_sources={"front": "rgbd"})
    frames = {"front": (1, 42)}
    _check_measurement(call, report, frames)
    for patch in ({"frame_id": 2}, {"count": 0}, {"candidates": [p["candidates"][0] | {"slot_xyz": [1, 2, 3]}]}):
        with pytest.raises(ValueError):
            _check_measurement(dict(call, result=p | patch), report, frames)
    _student_payload(fixture_observation(agent), agent.bridge.student.order, agent.history)
    assert "expired" in agent.execute(cmd)["exception"]["message"]


def test_student_grasp_modes_are_disjoint_and_missing_depth_is_explicit():
    pytest.importorskip("pyrualean")
    pytest.importorskip("rpent")
    from test_hei_restock_observation_on_cpu import Inputs, fixture_observation

    from examples.hei_rebot.agent import Agent

    agent = Agent(Inputs())
    fixture_observation(agent)
    args = dict(frame_id=1, box_xyxy=[0, 0, 5, 5])
    assert agent.bridge.call("propose_grasps", args)["reason"] == "no_depth"
    for extra in (
        dict(sku="cola", bottom_xyz=[0, 0, 1]),
        dict(arm="both"),
        dict(top_k=4),
        dict(frame_id=2),
        dict(box_xyxy=[0, 0, 9, 9]),
        dict(yaw_rad=1.0),
        dict(obstacles=[]),
    ):
        with pytest.raises(ValueError):
            agent.bridge.call("propose_grasps", args | extra)
    frame, box, _ = view()
    frame.world_from_camera = None
    agent = Agent(Inputs(), capture=lambda camera: frame)
    fixture_observation(agent)
    assert agent.bridge.call("propose_grasps", dict(frame_id=1, box_xyxy=box))["reason"] == "uncalibrated_view"


def test_visible_end_disk_cannot_shrink_the_grasp_width():
    from examples.hei_rebot.perception.grasp import fit_band

    frame, box, axis = view(45, center=np.array([0.585, 0.095, 0.795]), yaw=60, capped=True)
    band = fit_band(frame, box)
    assert band and band.radius == pytest.approx(0.028, abs=0.001)
    assert abs(axis @ band.axis) > 0.999


@pytest.mark.parametrize("edge", [1, 3])
def test_one_pixel_box_error_does_not_make_the_same_cylinder_block_its_side_grasp(edge):
    from examples.hei_rebot.robot.grasps import observed_grasps

    frame, box, _ = view(90)
    box[edge] += 1 if edge == 1 else -1
    result = observed_grasps(frame, box, MEASURED, top_k=1)
    assert result["count"] == 1, result
    assert result["candidates"][0]["width_m"] == pytest.approx(0.056, abs=0.001)
    # A distinct foreground strip just outside the same selection remains an obstacle.
    y = box[1] - 1 if edge == 1 else box[3]
    strip = frame.depth_m[y]
    strip[strip < 2] -= 0.022
    assert observed_grasps(frame, box, MEASURED, top_k=1)["reason"] == "blocked"


@pytest.mark.parametrize(
    "center,scale,distance,std",
    [
        (CENTER, 2, 0.0365, 0),
        (CENTER, 2, 0.0385, 0),
        (np.array([0.635, -0.04, 0.71]), 1, 0.0365, 0),
        (CENTER, 1, 0.0365, 0.002),
        (CENTER, 2, 0.0365, 0.002),
    ],
)
def test_connected_visible_protrusion_reaches_open_finger_path(monkeypatch, center, scale, distance, std):
    from examples.hei_rebot.robot import arm_fk
    from examples.hei_rebot.robot.grasps import observed_grasps

    monkeypatch.setattr(arm_fk, "reachable", lambda *_: True)
    frame, box, _ = view(90, center=center, radius=0.0335, scale=scale)
    y, x = np.indices(frame.depth_m.shape)
    pose = frame.world_from_camera
    direction = frame._camera(x, y, np.ones_like(x)) @ pose[:3, :3].T
    plane = (center[0] - distance - pose[0, 3]) / direction[..., 0]
    xyz = direction * plane[..., None] + pose[:3, 3] - center
    visible = (abs(xyz[..., 1]) <= 0.020) & (abs(xyz[..., 2]) <= 0.003) & (plane < frame.depth_m)
    assert visible.sum() >= 18
    noise = np.random.default_rng(4).normal(0, std, frame.depth_m.shape)
    wall = frame.depth_m < 2
    frame.depth_m[wall] += noise[wall]
    assert observed_grasps(frame, box, MEASURED, arm="left", top_k=1)["count"] == 1
    frame.depth_m[visible] = plane[visible] + noise[visible]
    result = observed_grasps(frame, box, MEASURED, arm="left", top_k=1)
    assert result.get("reason") == "blocked", result


def test_one_noisy_wall_pixel_is_not_a_neighbouring_product():
    from examples.hei_rebot.robot.grasps import observed_grasps

    frame, box, _ = view(90)
    # A single depth spike belongs to the curved wall, ringed by valid inliers.
    y, x = np.nonzero(frame.depth_m < 2)
    pick = np.argmin((x - (box[0] + box[2]) / 2) ** 2 + (y - (box[1] + box[3]) / 2) ** 2)
    frame.depth_m[y[pick], x[pick]] -= 0.006
    assert observed_grasps(frame, box, MEASURED, top_k=1)["count"] == 1


@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("crop", ["full", "missing", "occluded", "truncated"])
def test_top_grasp_requires_measured_end_not_just_last_visible_wall(capped, crop):
    from examples.hei_rebot.perception.grasp import fit_band
    from examples.hei_rebot.robot.grasps import _insertions

    frame, box, _ = view(capped=capped)
    cut = box[1] + int(0.4 * (box[3] - box[1]))
    if crop == "missing":
        frame.depth_m[:cut] = np.nan
    elif crop == "occluded":
        frame.depth_m[:cut] = 0.5
    elif crop == "truncated":
        box[1] = cut
    band = fit_band(frame, box)
    assert band is not None and band.radius == pytest.approx(0.028, abs=0.001)
    options = {name for name, *_ in _insertions(band, frame.world_from_camera)}
    assert "side" in options
    assert ("top" in options) == (crop == "full")


def test_end_band_requires_clear_entry_over_the_lip():
    from examples.hei_rebot.perception.grasp import _end_band

    along = np.repeat(np.linspace(0.06, 0.09, 31), 8)
    radii = np.full_like(along, 0.015)
    assert _end_band(along, radii) == pytest.approx((0.078, 0.015))
    radii[along > 0.088] = 0.022
    assert _end_band(along, radii) is None


@pytest.mark.parametrize("cap_radius", [0.020, 0.026])
def test_resolved_cap_uses_its_own_width_and_keeps_separate_blockers(monkeypatch, cap_radius):
    from examples.hei_rebot.robot import arm_fk
    from examples.hei_rebot.robot.grasps import observed_grasps

    monkeypatch.setattr(arm_fk, "reachable", lambda *_: True)
    frame, box, axis = view(radius=0.020, cap_radius=cap_radius, capped=True, scale=2)
    result = observed_grasps(frame, box, MEASURED, arm="left")
    assert result["count"] == 3
    for candidate in result["candidates"]:
        assert candidate["approach"] == "top"
        assert candidate["width_m"] == pytest.approx(2 * cap_radius, abs=0.001)

    # A disconnected patch 22 mm closer than the visible end is a real obstruction.
    pose = frame.world_from_camera
    u, v, z = frame.K @ pose[:3, :3].T @ (CENTER + axis * 0.09 - pose[:3, 3])
    i, j = int(v / z), int(u / z)
    frame.depth_m[i - 2 : i + 3, j - 2 : j + 3] -= 0.022
    result = observed_grasps(frame, box, MEASURED, arm="left")
    assert result["count"] == 3
    assert all(candidate["approach"] == "side" for candidate in result["candidates"])


def test_wide_body_can_have_a_narrow_graspable_end(monkeypatch):
    from examples.hei_rebot.perception import grasp
    from examples.hei_rebot.robot.grasps import observed_grasps

    frame, box, axis = view()
    band = grasp.Band(CENTER, axis, 0.05, 0.5, np.empty((0, 3)), (0.078, 0.015))
    monkeypatch.setattr(grasp, "fit_band", lambda *_: band)
    result = observed_grasps(frame, box, MEASURED, top_k=1)
    assert result["count"] == 1, result
    assert result["candidates"][0]["approach"] == "top"


def test_catalog_receipt_rejects_extra_state_inside_candidates():
    pytest.importorskip("pyrualean")
    pytest.importorskip("rpent")
    from examples.hei_rebot.restocking.samples import _check_measurement
    from examples.hei_rebot.robot.grasps import propose_grasps

    args = dict(sku="Coke375", bottom_xyz=[0.5, 0.1, 0.7])
    call = dict(tool="propose_grasps", arguments=args, result=propose_grasps(**args))
    _check_measurement(call, {}, {})
    call["result"]["candidates"][0]["slot_xyz"] = [0, 0, 0]
    with pytest.raises(ValueError):
        _check_measurement(call, {}, {})


def test_sparse_wall_pixels_and_real_obstruction_remain_distinct():
    from examples.hei_rebot.robot.grasps import observed_grasps

    frame, box, _ = view(90)
    rng = np.random.default_rng(2)
    mask = rng.random(frame.depth_m.shape) < 0.5
    frame.depth_m[mask] = np.nan
    result = observed_grasps(frame, box, MEASURED, top_k=1)
    assert result["count"] == 1, result
    assert result["candidates"][0]["width_m"] == pytest.approx(0.056, abs=0.002)
    y, x = np.indices(frame.depth_m.shape)
    t = frame.world_from_camera
    direction = frame._camera(x, y, np.ones_like(x)) @ t[:3, :3].T
    wall = (CENTER[0] + 0.012 - t[0, 3]) / direction[..., 0]
    bg = frame.depth_m > 2
    frame.depth_m[bg] = wall[bg]
    assert observed_grasps(frame, box, MEASURED)["reason"] == "blocked"
