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


def view(tilt=0, radius=0.028, center=CENTER, yaw=0, capped=False):
    # HEI front optical frame at -100 mm lift. The wall is the only object in the test crop.
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("ZX", [-90, -125], degrees=True).as_matrix()
    pose[:3, 3] = [0.1177, -0.0004, 1.2117]
    f = 310
    k = np.array([[f, 0, 160], [0, f, 120], [0, 0, 1]])
    y, x = np.indices((240, 320))
    rays = np.stack([(x + 0.5 - 160) / f, (y + 0.5 - 120) / f, np.ones_like(y)], axis=-1) @ pose[:3, :3].T
    axis = Rotation.from_euler("ZX", [yaw, -tilt], degrees=True).apply([0, 0, 1])
    delta = pose[:3, 3] - center
    normal = rays - (rays @ axis)[..., None] * axis
    a = (normal**2).sum(axis=-1)
    b = normal @ delta
    c = delta @ delta - (delta @ axis) ** 2 - radius**2
    discriminant = b * b - a * c
    z = (-b - np.sqrt(discriminant.clip(min=0))) / a
    hit = (discriminant > 0) & (abs(delta @ axis + z * (rays @ axis)) < 0.09) & (z > 0)
    depth = np.where(hit, z, 2.5)
    if capped:
        top = (0.09 - delta @ axis) / (rays @ axis)
        cap = (top > 0) & (np.linalg.norm(delta + top[..., None] * rays - axis * 0.09, axis=-1) <= radius)
        depth = np.where(cap, np.minimum(depth, top), depth)
        hit |= cap
    u, v = x[hit], y[hit]
    box = [int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1]
    return Frame(np.zeros((*depth.shape, 3), np.uint8), 42, depth, k, pose, "rgbd"), box, axis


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
    from test_hei_restock_observation_on_cpu import Inputs

    from examples.hei_rebot.agent import Agent
    from examples.hei_rebot.restocking.samples import _check_measurement, _student_payload

    frame, box, _ = view(angle)
    sim = Inputs()
    original = sim.state()
    sim.state = lambda: dict(original, measured=MEASURED.copy())
    captures = []

    def capture(camera):
        captures.append(camera)
        return frame if camera == "front" else Frame(sim.rgb(camera), sim.ticks)

    agent = Agent(sim, capture=capture)
    body = agent.request()
    assert "execute_grasp" not in agent.cells.tools
    pixel = [(box[0] + box[2]) // 2, (box[1] + box[3]) // 2]
    cmd = f'p=robo.propose_grasps(frame_id=f["frame_id"],box_xyxy={box},arm="left",top_k=1)'
    receipt = agent.execute(f'f=robo.pixel_to_world(camera="front",pixel_xy={pixel})\n{cmd}')
    assert not receipt["exception"], receipt
    assert "box_xyxy" in body["messages"][0]["content"].split("robo.propose_grasps")[-1]
    call = receipt["call_results"][-1]
    p = call["result"]
    assert p["count"] == 1 and p["capture_tick"] == 42 and p["depth_source"] == "rgbd"
    assert p["candidates"][0]["arm"] == "left"
    assert captures == ["front", "left_wrist", "right_wrist"]
    assert not agent.bridge.ledger.records[-1].stateful and sim.ticks == 42
    assert sim.secret not in json.dumps(receipt, allow_nan=False)
    report = dict(steps=42, depth_sources={"front": "rgbd"})
    frames = {"front": (1, 42)}
    _check_measurement(call, report, frames)
    for patch in ({"frame_id": 2}, {"count": 0}, {"candidates": [p["candidates"][0] | {"slot_xyz": [1, 2, 3]}]}):
        with pytest.raises(ValueError):
            _check_measurement(dict(call, result=p | patch), report, frames)
    _student_payload(agent.request(), agent.bridge.student.order, agent.history)
    assert "expired" in agent.execute(cmd)["exception"]["message"]


def test_student_grasp_modes_are_disjoint_and_missing_depth_is_explicit():
    pytest.importorskip("pyrualean")
    pytest.importorskip("rpent")
    from test_hei_restock_observation_on_cpu import Inputs

    from examples.hei_rebot.agent import Agent

    agent = Agent(Inputs())
    agent.request()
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
    agent.request()
    assert agent.bridge.call("propose_grasps", dict(frame_id=1, box_xyxy=box))["reason"] == "uncalibrated_view"


def test_visible_end_disk_cannot_shrink_the_grasp_width():
    from examples.hei_rebot.perception.grasp import fit_band

    frame, box, axis = view(45, center=np.array([0.585, 0.095, 0.795]), yaw=60, capped=True)
    band = fit_band(frame, box)
    assert band and band.radius == pytest.approx(0.028, abs=0.001)
    assert abs(axis @ band.axis) > 0.999


def test_one_noisy_wall_pixel_is_not_a_neighbouring_product():
    from examples.hei_rebot.robot.grasps import observed_grasps

    frame, box, _ = view(90)
    # A single depth spike belongs to the curved wall, ringed by valid inliers.
    y, x = np.nonzero(frame.depth_m < 2)
    pick = np.argmin((x - (box[0] + box[2]) / 2) ** 2 + (y - (box[1] + box[3]) / 2) ** 2)
    frame.depth_m[y[pick], x[pick]] -= 0.006
    assert observed_grasps(frame, box, MEASURED, top_k=1)["count"] == 1


def test_end_band_requires_clear_entry_over_the_lip():
    from examples.hei_rebot.perception.grasp import _end_band

    along = np.repeat(np.linspace(0.06, 0.09, 31), 8)
    radii = np.full_like(along, 0.015)
    assert _end_band(along, radii) == pytest.approx((0.078, 0.015))
    radii[along > 0.088] = 0.022
    assert _end_band(along, radii) is None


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
