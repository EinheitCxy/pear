"""Bottle estimates use motor feedback and camera exposures, with no scene object handles."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.hei_rebot.robot.retail_cad import envelope


def visible_wall(axis, bottom, *, top=1.0, low=0.0):
    # An oblique view of the near half of a Coke375, without a visible bottom disk.
    package = envelope("Coke375")
    levels, radii = np.array(package.profile).T
    z, angle = np.meshgrid(np.linspace(low, top, 90), np.linspace(-1.2, 1.2, 24))
    r = np.interp(z, levels, radii) * package.radius - 0.00015
    x = np.cross(axis, [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    return (
        bottom
        + (z * package.height)[..., None] * axis
        + (r * np.cos(angle))[..., None] * x
        + (r * np.sin(angle))[..., None] * y
    ).reshape(-1, 3)


def test_radius_matches_direct_distance_for_strided_points():
    from examples.hei_rebot.perception.in_hand import _radius

    delta = np.random.default_rng(7).normal(size=(5000, 3))[::3]
    axis = np.array([0.6, 0, 0.8])
    along = delta @ axis
    expected = np.linalg.norm(delta - along[:, None] * axis, axis=1)
    np.testing.assert_array_equal(_radius(delta, along, axis), expected)


@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("tilt", [0, 67, 115])
def test_current_depth_recovers_axis_and_slip_without_assuming_vertical_or_a_known_end(tilt, signed):
    from examples.hei_rebot.perception.in_hand import fit_profile

    axis = Rotation.from_euler("y", tilt, degrees=True).apply([0, 0, 1])
    prior = Rotation.from_euler("y", tilt + 7, degrees=True).apply([0, 0, 1])
    base = np.array([0.33, -0.025, 0.401])
    contact = base + 0.122 * axis
    points = visible_wall(axis, base)
    distractors = np.random.default_rng(14).uniform(-0.14, 0.14, (1200, 3)) + contact
    fit = fit_profile(
        np.vstack((points, distractors)),
        contact,
        prior if signed else -prior,
        envelope("Coke375"),
        0.110 if signed else None,
    )
    assert fit is not None
    assert np.linalg.norm(np.subtract(fit["bottom_xyz"], base)) < 0.003
    assert np.dot(axis, fit["axis_xyz"]) > 0.999
    assert fit["residual_mm"] < 2


def test_flat_surface_ambiguous_middle_and_remote_bottle_do_not_create_a_base():
    from examples.hei_rebot.perception.in_hand import fit_profile

    package = envelope("Coke375")
    axis = np.array([0, 0, 1.0])
    contact = np.array([0.0, 0.0, 0.1])
    wall = visible_wall(axis, [0, 0, 0])
    plane = wall.copy()
    plane[:, 0] = 0.027
    for points in (plane, wall[::250], wall + [0.085, 0, 0], visible_wall(axis, [0, 0, 0], top=0.6, low=0.22)):
        assert fit_profile(points, contact, axis, package, None) is None


def grasp(mode="cad", arm="right"):
    from examples.hei_rebot.robot.grasps import propose_grasps

    args = dict(sku="Coke375", bottom_xyz=[0.1, 0.02, 0.4])
    g = propose_grasps(**args, top_k=1)["candidates"][0]
    result = dict(status="completed", count=1, candidates=[g])
    if mode == "rgbd":
        g["arm"] = arm
        args = dict(frame_id=1, box_xyxy=[250, 20, 330, 160])
        result.update(frame_id=1, axis_xyz=[0, 0, -1])
    return dict(tool="propose_grasps", arguments=args, result=result), g


def measured_hand(g, tilt=0.0, position=None):
    rotation = Rotation.from_euler("y", tilt, degrees=True) * Rotation.from_quat(g["quaternion_xyzw"])
    return dict(
        pad_xyz=position if position is not None else g["xyz"],
        closing_axis=rotation.apply([1, 0, 0]).tolist(),
        approach_axis=rotation.apply([0, 0, 1]).tolist(),
    )


def frame_at(tick, base=None, axis=None):
    from examples.hei_rebot.perception.spatial import Frame

    # Optical +Z along map -X, optical +Y points down.
    t = np.array([[0, 0, -1, 0.66], [1, 0, 0, 0.02], [0, -1, 0, 0.50], [0, 0, 0, 1.0]])
    k = np.array([[420, 0, 320], [0, 420, 240], [0, 0, 1.0]])
    depth = np.full((480, 640), np.nan)
    if base is not None:
        cloud = visible_wall(axis, base)
        camera = (cloud - t[:3, 3]) @ t[:3, :3]
        u, v = ((camera @ k.T)[:, :2] / camera[:, 2:]).astype(int).T
        depth[v, u] = camera[:, 2]
    return Frame(np.zeros((480, 640, 3), np.uint8), tick, depth, k, t, "rgbd")


def wrist_image(seed):
    from examples.hei_rebot.perception.camera import png

    pixels = np.zeros((480, 640, 3), np.uint8)
    pixels[355:, 230:410] = np.random.default_rng(seed).integers(0, 255, (125, 180, 3), np.uint8)
    return png(pixels)


def close(ctx, mode, side, *, match=True):
    query, g = grasp(mode, side)
    pose = dict(arm=side, xyz=g["xyz"], quaternion_xyzw=g["quaternion_xyzw"] if match else [0, 0, 0, 1])
    commands = [
        query,
        dict(tool="move_pose", arguments=pose, result=dict(status="moved")),
        dict(tool="set_gripper", arguments=dict(arm=side, gripper=1), result=dict(status="moved")),
    ]
    ctx.record(dict(code="pass", feedback=dict(exception=None, call_results=commands)))
    return g


def measure(ctx, side, hand, frame, *, gap=56.5, wrist=None, mask=None, recorded=None):
    from examples.hei_rebot.perception.camera import CAMERAS
    from examples.hei_rebot.restocking.order import work_order

    robot = dict(ticks=frame.tick, measured=[0] * 18, target=[0] * 18)
    cameras = {c: dict(width=640, height=480, fov_deg=[75.18, 60.0]) for c in CAMERAS}
    images = [wrist or wrist_image(4) if c == side + "_wrist" else "static" for c in CAMERAS]
    sensors = dict(
        operation_frame="map",
        navigation=dict(pose=[0, 0, 0] if hand else None),
        cameras=cameras,
        arm_fk={side: hand} if hand else None,
        base_from_start_m_rad=None,
        gripper_gap_mm={side: dict(measured=gap, target=0)},
    )
    if recorded is not None:
        sensors["bottle_pose"] = recorded
    data, _ = ctx.student_observation(
        work_order("Coke375"),
        robot,
        sensors,
        [],
        images,
        dict(front="rgbd"),
        front=frame if recorded is None else None,
        self_mask=mask,
    )
    return data["sensors"].get("bottle_pose", {})


def idle(ctx):
    ctx.record(dict(code="pass", feedback=dict(exception=None, call_results=[])))


@pytest.mark.parametrize("mode", ["cad", "rgbd"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_measurement_corrects_grasp_offset_and_wrist_drift_suppresses_extrapolation(side, mode):
    from examples.hei_rebot.restocking.context import EpisodeContext

    ctx = EpisodeContext()
    g = close(ctx, mode, side)
    axis = np.array([0, 0, 1.0])
    base = np.array(g["contact_xyz"]) - 0.124 * axis
    frame = frame_at(50, base, axis)
    hand = measured_hand(g)
    current = measure(ctx, side, hand, frame)
    pose = current[side]
    assert pose["source"] == "front_rgbd"
    assert pose["bottom_xyz"] == pytest.approx(base, abs=0.003)
    assert pose["reference_tick"] == 50
    assert measure(ctx, side, hand, frame) == current
    replay = EpisodeContext()
    close(replay, mode, side)
    assert measure(replay, side, hand, frame, recorded=current) == current
    idle(ctx)
    pad = [0.25, 0.10, 0.6]
    lifted = measured_hand(g, 25, pad)
    expected = Rotation.from_euler("y", 25, degrees=True).apply(base - g["xyz"]) + pad
    pose = measure(ctx, side, lifted, frame_at(60))[side]
    assert pose["source"] == "rigid_prediction" and pose["wrist"] == "similar"
    assert pose["reference_tick"] == 50 and pose["bottom_xyz"] == pytest.approx(expected, abs=0.003)
    assert pose["tilt_deg"] == pytest.approx(25, abs=1)
    assert pose["bottom_xyz"][2] - 0.015 < pose["lowest_z_m"] < pose["bottom_xyz"][2] - 0.004
    idle(ctx)
    lost = measure(ctx, side, lifted, frame_at(80), wrist=wrist_image(18))[side]
    assert lost["bottom_xyz"] is None and lost["wrist"] == "changed"
    idle(ctx)
    assert measure(ctx, side, lifted, frame_at(90))[side]["bottom_xyz"] is None
    ctx.record(
        dict(
            code="pass",
            feedback=dict(
                exception=None,
                call_results=[
                    dict(tool="set_gripper", arguments=dict(arm=side, gripper=-1), result=dict(status="moved"))
                ],
            ),
        )
    )
    assert not measure(ctx, side, lifted, frame_at(100))


def test_empty_gap_unlocalized_masked_and_unmatched_never_claim_a_current_fit():
    from examples.hei_rebot.restocking.context import EpisodeContext

    ctx = EpisodeContext()
    g = close(ctx, "rgbd", "right")
    hand = measured_hand(g)
    frame = frame_at(80, [0.1, 0.02, 0.4], np.array([0.0, 0.0, 1.0]))
    full = np.ones(frame.depth_m.shape, bool)
    hidden = measure(ctx, "right", hand, frame, mask=full)["right"]
    assert hidden["bottom_xyz"] is None and hidden["source"] == "unavailable"
    assert measure(ctx, "right", hand, frame, gap=0.03)["right"]["bottom_xyz"] is None
    assert measure(ctx, "right", None, frame)["right"]["bottom_xyz"] is None
    ctx = EpisodeContext()
    close(ctx, "cad", "right", match=False)
    assert not measure(ctx, "right", hand, frame)


def test_blind_interval_has_no_chained_or_stale_predictions():
    from examples.hei_rebot.restocking.context import EpisodeContext

    ctx = EpisodeContext()
    hand = measured_hand(close(ctx, "cad", "left"))
    for t in (10, 2020):
        fit = measure(ctx, "left", hand, frame_at(t, [0.1, 0.02, 0.4], np.array([0.0, 0.0, 1.0])))["left"]
        assert fit["source"] == "front_rgbd"
        idle(ctx)
        if t == 10:
            assert measure(ctx, "left", hand, frame_at(11))["left"]["source"] == "rigid_prediction"
            idle(ctx)
            blind = measure(ctx, "left", hand, frame_at(12))["left"]
        else:
            blind = measure(ctx, "left", hand, frame_at(t + 1001))["left"]
        assert blind["source"] == "unavailable" and blind["bottom_xyz"] is None
        idle(ctx)


def test_sft_pose_rejects_hidden_or_inconsistent_fields():
    from examples.hei_rebot.training.sensor_orders import _public_bottle_poses

    pose = dict(
        source="front_rgbd",
        profile_sku="Coke375",
        bottom_xyz=[0.1, 0.1, 0.4],
        lowest_z_m=0.4,
        axis_xyz=[0.0, 0.0, 1.0],
        reference_tick=30,
        wrist="unavailable",
        residual_mm=0.3,
        tilt_deg=0.0,
    )
    assert _public_bottle_poses({"right": pose}, 30)
    for corrupt in (
        dict(oracle=True),
        dict(bottom_xyz=None),
        dict(lowest_z_m=0.435),
        dict(reference_tick=31),
        dict(axis_xyz=[0, 0, 0]),
        dict(tilt_deg=42),
        dict(residual_mm=-0.1),
        dict(wrist="confirmed"),
        dict(source="rigid_prediction"),
    ):
        assert not _public_bottle_poses({"right": dict(pose, **corrupt)}, 30)
    assert not _public_bottle_poses({"other": pose}, 30)


def test_dominant_shelf_plane_does_not_hide_a_nearby_visible_bottle():
    from examples.hei_rebot.perception.in_hand import fit_profile

    axis = Rotation.from_euler("y", 9, degrees=True).apply([0, 0, 1])
    base = np.array([0.41, 0.03, 0.509])
    contact = base + axis * 0.12
    rng = np.random.default_rng(41)
    shelf = np.column_stack((base[:2] + rng.uniform(-0.082, 0.082, (12000, 2)), rng.normal(0.50, 0.0004, 12000)))
    package = envelope("Coke375")
    fit = fit_profile(np.vstack((shelf, visible_wall(axis, base))), contact, axis, package, 0.11)
    assert fit is not None and np.linalg.norm(fit["bottom_xyz"] - base) < 0.003
    assert fit_profile(shelf, contact, axis, package, 0.11) is None


def test_agent_uses_one_exposure_and_never_projects_an_old_self_mask(monkeypatch):
    import json
    from types import SimpleNamespace

    from examples.hei_rebot.agent import Agent
    from examples.hei_rebot.navigation.hei import StationNavigation
    from examples.hei_rebot.perception.spatial import Frame
    from examples.hei_rebot.restocking.context import EpisodeContext
    from examples.hei_rebot.restocking.decision import student_prompt
    from examples.hei_rebot.restocking.order import work_order
    from examples.hei_rebot.robot import arm_fk
    from examples.hei_rebot.robot.channels import GRIPPER_INDEX

    agent = Agent.__new__(Agent)
    agent.history = []
    agent.system = student_prompt(grasps=True, navigation=True, sensor_map=True, sku="Coke375")
    agent.episode_context = EpisodeContext()
    hand = measured_hand(close(agent.episode_context, "rgbd", "right"))
    front = frame_at(50, [0.1, 0.02, 0.4], np.array([0.0, 0.0, 1.0]))
    wrist = Frame(front.rgb, 50, K=front.K)
    monkeypatch.setattr(arm_fk, "arm_fk", lambda *_: {"right": hand})
    nav = StationNavigation.__new__(StationNavigation)
    mask = np.ones(front.depth_m.shape, bool)
    nav.session = SimpleNamespace(view=(front, 1, None, mask, 0.1))
    nav.observe = lambda *a, **kw: dict(pose=[0, 0, 0])
    assert nav.arm_mask(frame_at(50)) is None
    rig = SimpleNamespace(displacement=lambda: [0, 0, 0], odometry=SimpleNamespace(last_tick=50), fine_motion=None)
    views = SimpleNamespace(
        frames={"front": (1, front), "left_wrist": (2, wrist), "right_wrist": (3, wrist)},
        depth_sources=dict(front="rgbd", left_wrist="none", right_wrist="none"),
        attach=lambda *a, **kw: None,
    )
    agent.bridge = SimpleNamespace(student=SimpleNamespace(sensors=rig, navigation=nav), views=views)
    robot = dict(measured=[0.0] * 18, target=[0.0] * 18, ticks=50)
    robot["measured"][GRIPPER_INDEX["right"]] = -3.5

    def observation():
        body = agent._encode_observation(work_order("Coke375"), robot, [wrist_image(3)] * 3)
        assert "bottle_pose" in body["messages"][0]["content"]
        blocks = body["messages"][1]["content"]
        assert len([b for b in blocks if b["type"] == "image"]) == 3
        return json.loads(blocks[0]["text"])["sensors"]["bottle_pose"]["right"]

    assert observation()["source"] == "unavailable"
    mask[:] = False
    assert observation()["source"] == "front_rgbd"


def test_first_blind_view_requires_stable_gap_and_wrist_then_depth_can_reacquire():
    from examples.hei_rebot.restocking.context import EpisodeContext

    ctx = EpisodeContext()
    hand = measured_hand(close(ctx, "rgbd", "right"))
    axis = np.array([0.0, 0.0, 1.0])
    fit = measure(ctx, "right", hand, frame_at(10, [0.1, 0.02, 0.4], axis))["right"]
    assert fit["source"] == "front_rgbd"
    idle(ctx)
    for kwargs in [dict(wrist=wrist_image(21)), dict(gap=53.0)]:
        pose = measure(ctx, "right", hand, frame_at(20), **kwargs)["right"]
        assert pose["reason"] == "unconfirmed_grip" and pose["bottom_xyz"] is None
    idle(ctx)
    lower = measure(ctx, "right", hand, frame_at(30, [0.1, 0.02, 0.388], axis))["right"]
    assert lower["source"] == "front_rgbd" and lower["bottom_xyz"][2] == pytest.approx(0.388, abs=0.003)
