"""The live adapter has motor and camera inputs, but no world pose or simulator state."""

import json
from math import pi
from types import SimpleNamespace

import numpy as np
import pytest

from examples.hei_rebot.navigation._mapped import SensorRig
from examples.hei_rebot.perception.spatial import Frame
from examples.hei_rebot.robot.channels import CHANNELS


def station():
    def forbidden(*args, **kwargs):
        pytest.fail("A live sensor read touched simulator state or a hidden pose")

    def joint(name):
        assert name == "lift_joint"
        return SimpleNamespace(qpos=[-0.25])

    q = np.array([0, -0.6, -0.6, 0.6, 0, 0] * 2, dtype=float)
    return SimpleNamespace(
        dt=0.002,
        ticks=0,
        state=forbidden,
        pose=forbidden,
        move_pose=forbidden,
        move_base=forbidden,
        chassis=SimpleNamespace(wheels=SimpleNamespace(speed=np.array([-0.9, -0.9, 0.9, 0.9]))),
        bus=object(),
        height_mm=-250,
        arms={"left": np.arange(6, 12), "right": np.arange(6)},
        model=SimpleNamespace(jnt_qposadr=np.arange(12)),
        data=SimpleNamespace(qpos=q, joint=joint),
        _measured_opening=lambda arm: 0.01,
        opening={"right": 1, "left": 0},
        goals={"right": q[:6], "left": q[6:]},
        base_velocity=np.zeros(3),
        decisions=SimpleNamespace(order_score=None),
    )


def camera(tick=0, ideal=None):
    return Frame(np.zeros((8, 8, 3), np.uint8), tick, np.ones((8, 8)), np.eye(3), ideal, "sim_rgbd")


def test_sensor_motor_snapshot_does_not_touch_the_world():
    s = station()
    rig = SensorRig(s, lambda camera: None)
    state = rig.state()
    assert set(state) == {"ticks", "names", "measured", "target"}
    assert tuple(state["names"]) == CHANNELS
    assert state["measured"][-4:] == pytest.approx([0.1, 0, 0, -250])
    assert state["target"][6] < 0 and state["target"][13] == 0
    assert json.loads(json.dumps(state, allow_nan=False)) == state


def test_station_drive_takes_camera_and_motion_from_the_same_sensor_rig():
    from examples.hei_rebot.navigation.hei import StationDrive

    sim = station()
    sim.capture_frame = sim.state
    rig = SensorRig(sim, lambda name: camera())
    rig.initial = [1, 2, 0]
    frame = StationDrive(sim, sensors=rig).capture()
    np.testing.assert_allclose(frame.world_from_camera, rig.capture("front").world_from_camera)
    with pytest.raises(ValueError, match="capture"):
        StationDrive(sim, capture=sim.capture_frame, sensors=rig)


def test_front_fit_and_grasp_share_the_request_motor_sample():
    from examples.hei_rebot.agent import Agent

    sim = station()
    sim.sim = sim
    sim.restock = sim.mobile = True
    sim.tabletop = False
    sim.sku = "Coke375"
    sim.trajectory_history = None
    sim.restock_plan = {"side": "left"}
    sim.rgb = sim.state

    def read(camera_name):
        return camera() if camera_name == "front" else Frame(np.zeros((8, 8, 3), np.uint8), 0)

    rig = SensorRig(sim, read)
    rig.initial = [0.0, 0.0, 0.0]
    samples = []
    read_state = rig.state

    def motors():
        motor = read_state()
        # A driver can receive a second sample before the published clock advances.
        motor["measured"][-1] -= len(samples)
        samples.append(motor)
        return motor

    rig.state = motors
    nav = SimpleNamespace(
        sensors=rig, candidates=None, session=SimpleNamespace(view=None), observe=lambda *a, **k: dict(pose=rig.initial)
    )
    agent = Agent(sim, navigation=nav)
    obs = json.loads(agent.request()["messages"][1]["content"][0]["text"])
    views = agent.bridge.views
    front, meta, joints = views.grasp_observation(1)
    assert meta["capture_tick"] == obs["robot"]["ticks"] == 0
    assert joints == obs["robot"]["measured"]
    np.testing.assert_array_equal(front.world_from_camera, rig.extrinsics(joints))
    assert len(samples) == 1

    # An explicit new image has its own pose, even at the same clock value.
    image = views.image("front")
    front, _, joints = views.grasp_observation(image["frame_id"])
    assert len(samples) == 2 and joints == samples[1]["measured"]
    np.testing.assert_array_equal(front.world_from_camera, rig.extrinsics(joints))


@pytest.mark.parametrize("tool", ["move_delta", "move_pose"])
def test_cartesian_ik_and_receipt_share_the_start_sample(tool):
    from examples.hei_rebot.backend import StudentControls
    from examples.hei_rebot.robot.arm_fk import _chains, _pose

    sim = station()
    sim.sku, sim.trajectory_history, sim.restock_plan = "Coke375", None, {}
    rig = SensorRig(sim, None)
    rig.initial = [0, 0, 0]
    controls = StudentControls(sim, navigation=SimpleNamespace(sensors=rig))
    state = rig.state
    start = state()["measured"]
    mount, links, pad = _chains()["left"]
    xyz = _pose(rig.extrinsics(start) @ mount, links, pad, start[7:13])[:3, 3]
    samples = []

    def read():
        robot = state()
        if sim.ticks == 0 and samples:
            # Another driver update arrived inside the same controller tick.
            robot["measured"][7] += 0.01
            robot["measured"][-1] += 2.0
        samples.append(robot["ticks"])
        return robot

    def drive(arm, joints, gripper, steps):
        sim.goals[arm] = joints
        sim.ticks += 1
        rig.odometry.sample({"ticks": sim.ticks}, sim.dt)
        return dict(status="moved", executed_steps=1, receipt_id=1, stage="move_arm")

    sim._drive, rig.state = drive, read
    args = dict(dxyz=[0, 0, 0]) if tool == "move_delta" else dict(xyz=xyz.tolist())
    result = getattr(controls, tool)(arm="left", **args)
    assert result["tracking"]["requested"][:6] == pytest.approx([0] * 6, abs=1e-7)
    assert samples == [0, 1]


@pytest.mark.parametrize("operation", ["move", "proposal", "exposure"])
def test_cartesian_geometry_requires_current_arm_encoders(operation):
    from examples.hei_rebot.backend import StudentControls

    sim = station()
    sim.sku, sim.trajectory_history, sim.restock_plan = "Coke375", None, {}
    rig = SensorRig(sim, lambda _: camera())
    rig.initial = [0, 0, 0]
    old = dict(rig.state(), ticks=-1)
    rig.state = lambda: old
    sim._drive = lambda *args: pytest.fail("Sent an arm command from an expired measurement")
    with pytest.raises(ValueError, match="encoder"):
        if operation == "move":
            rig.move_arm("left", dxyz=[0, 0, 0])
        elif operation == "proposal":
            controls = StudentControls(sim, navigation=SimpleNamespace(sensors=rig))
            controls.propose_grasps(sku="Coke375", bottom_xyz=[0.3, 0.1, 0.01])
        else:
            rig._exposure()


def test_synchronized_camera_uses_only_estimated_base_and_lift():
    s = station()
    rig = SensorRig(s, lambda name: camera())
    rig.initial = [1, 2, pi / 2]
    first = rig.capture("front")
    assert first.world_from_camera is not None and first.tick == 0
    assert first.source == "rgbd" and rig.raw_sources["front"] == "sim_rgbd"
    rig.initial = [2, 3, 0.0]
    second = rig.capture("front")
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    a, b = first.world_from_camera, second.world_from_camera
    np.testing.assert_allclose(a[:3, :3], rot @ b[:3, :3], atol=1e-9)
    np.testing.assert_allclose(a[:3, 3] - [1, 2, 0], rot @ (b[:3, 3] - [2, 3, 0]), atol=1e-9)
    s.data.joint = lambda name: SimpleNamespace(qpos=[-0.3])
    third = rig.capture("front").world_from_camera
    # URDF mount angles are rounded to microradians.
    np.testing.assert_allclose(third[:3, 3] - b[:3, 3], [0, 0, -0.05], atol=3e-7)


@pytest.mark.parametrize("frame", [camera(1), camera(ideal=np.eye(4))])
def test_ideal_or_stale_camera_is_rejected(frame):
    rig = SensorRig(station(), lambda name: frame)
    rig.initial = [1, 2, 0]
    with pytest.raises(ValueError):
        rig.capture("front")


def test_no_localization_or_wheel_feedback_cannot_be_filled_with_truth():
    s = station()
    rig = SensorRig(s, lambda name: camera(s.ticks))
    with pytest.raises(ValueError, match="localization"):
        rig.capture("front")
    rig.initial = [0, 0, 0]
    s.ticks = 5
    with pytest.raises(ValueError, match="unavailable"):
        rig.state()
    with pytest.raises(ValueError, match="unavailable"):
        rig.move_arm("left", dxyz=[0, 0, -0.05])


def test_sampling_only_touches_encoder_callback_and_map_displacement():
    from examples.hei_rebot.restocking.motion import observed_step

    s = station()
    rig = SensorRig(s, lambda name: camera(s.ticks))
    s.decisions.odometry = rig.odometry
    rig.initial = [4, 5, pi / 2]
    s._step = lambda: setattr(s, "ticks", s.ticks + 1)
    for _ in range(50):
        observed_step(s)
    assert rig.displacement() == pytest.approx([0, 0.01, 0], abs=1e-8)
    assert rig.pose() == pytest.approx([4, 5.01, pi / 2])


def test_live_wrists_accept_rgb_only():
    wrist = SensorRig(station(), lambda _: Frame(np.zeros((8, 8, 3), np.uint8), 0))
    assert wrist.capture("left_wrist").source == "none"
    depth_wrist = SensorRig(station(), lambda _: camera())
    with pytest.raises(ValueError, match="RGB only"):
        depth_wrist.capture("right_wrist")


@pytest.mark.parametrize("name", ["front", "left_wrist", "right_wrist"])
def test_first_invalid_camera_modality_cannot_pin_the_source(name):
    rgb = Frame(np.zeros((8, 8, 3), np.uint8), 0)
    bad, good = (rgb, camera()) if name == "front" else (camera(), rgb)
    source = iter([bad, good])
    rig = SensorRig(station(), lambda _: next(source))
    rig.initial = [0, 0, 0]
    with pytest.raises(ValueError):
        rig.capture(name)
    assert name not in rig.raw_sources
    assert rig.capture(name).source == ("rgbd" if name == "front" else "none")


def test_public_map_heading_and_exploration_share_one_frame():
    from examples.hei_rebot.restocking.context import _view
    from examples.hei_rebot.restocking.decision import student_prompt

    prompt = student_prompt(grasps=True, navigation=True, sensor_map=True)
    assert "simulated" not in prompt.lower()
    assert "heading in degrees from start" not in prompt
    assert "absolute bearings relative to your start" not in prompt
    assert "map positions and headings" in prompt
    assert "robo.recall" not in prompt
    sensors = dict(
        navigation={"pose": [1.2, -0.1, -pi / 2]},
        cameras={"front": {"fov_deg": [60, 30]}},
        operation_frame="map",
        base_from_start_m_rad=[0.2, 0.1, 0.0],
    )
    _, view = _view({"measured": [0.0]}, sensors)
    assert view["xy_m"] == [1.2, -0.1] and view["yaw_deg"] == 270
    assert _view({"measured": [0.0]}, dict(sensors, navigation={"pose": None})) == (None, None)


def test_navigation_reports_opening_trend_without_declaring_grasp_success():
    from examples.hei_rebot.restocking.context import _base_travel

    gap = dict(gap_then=30.02, gap_now=25.03, pad_travel=[200, 25, 340])
    payload = dict(
        task=dict(package_height_m=0.2105),
        episode_context=dict(since_close_mm={"left": gap}),
    )
    history = [dict(feedback=dict(call_results=[dict(tool="navigate", result=dict(status="reached"))]))]
    note = _base_travel(payload, history)["text"]
    assert "left opening 30.02 to 25.03 mm" in note
    assert "Recent chassis motions" not in note
    assert "pad travel XYZ [200, 25, 340]" in note
    assert "holding" not in note
    payload["episode_context"]["since_close_mm"] = {}
    assert _base_travel(payload, history) is None


def test_static_clearance_uses_current_outline_without_a_selected_goal():
    from examples.hei_rebot.navigation.maps import StaticMap
    from examples.hei_rebot.navigation.session import _static_clearance
    from examples.hei_rebot.restocking.context import clearance_note

    grid = StaticMap("demo", "1", (0, 0, 0), 0.1, np.zeros((60, 60), np.int8))
    shelf = dict(
        name="display",
        inward_xy=[1.0, 0.0],
        front_midpoint_xy=[5, 3],
        front_left_half_midpoint_xy=[5, 4],
        front_right_half_midpoint_xy=[5, 2],
    )
    nav = dict(footprint_radius_m=0.47, shelf_map=dict(shelves=[shelf.copy(), shelf.copy()]))
    _static_clearance(nav, grid, [[0.1, 0.1], [0.60, 0.0], [0.0, -0.4]])
    assert nav["static_envelope_m"] >= 0.61
    assert set(nav["shelf_map"]["shelves"][0]["static_standoff_m"]) == {"left", "whole", "right"}
    assert nav["shelf_map"]["shelves"][0]["static_standoff_m"]["left"][0][1] < 4.4
    assert "target" not in nav and "order" not in nav
    note = clearance_note(nav)
    assert note["text"].count("display right front midpoint at XY [5, 2]") == 1
    assert "whole front midpoint at XY [5, 3]" in note["text"]
    assert "left front midpoint at XY [5, 4]" in note["text"]
    right = nav["shelf_map"]["shelves"][0]["static_standoff_m"]["right"]
    line = next(line for line in note["text"].splitlines() if "right front" in line)
    assert right and all(f"{a:.2f} <= distance <= {b:.2f}" in line for a, b in right)
    assert "robo.navigate(" not in note["text"]
    assert "x=mx - d*(nx), y=my - d*(ny), yaw=a" in note["text"]
    assert "first distance explicitly requested" in note["text"]
    assert "your choice after a failed receipt" in note["text"]
    assert clearance_note({}) is None


def test_primitive_never_reads_perfect_tcp_even_while_logging(monkeypatch):
    from examples.hei_rebot.restocking import motion

    s = station()
    s.base_goal = np.zeros(3)
    monkeypatch.setattr(motion, "observed_step", lambda sim: None)
    command = motion.Motion("arm", np.ones((2, 6)), 0, "move_arm", "right")
    motion.run_motion(s, command)
    np.testing.assert_equal(s.goals["right"], command.points[-1])


@pytest.mark.parametrize(
    ("status", "steps", "active"),
    [("moved", 1, False), ("execution_failed", 4, False), ("execution_failed", 0, True)],
)
def test_close_and_lift_in_one_cell_keep_the_close_sample(status, steps, active):
    from examples.hei_rebot.backend import StudentControls
    from examples.hei_rebot.restocking.context import EpisodeContext

    s = station()
    s.sku, s.trajectory_history, s.restock_plan = "Coke375", None, {"side": "left"}
    s.set_gripper = lambda **kwargs: dict(status="moved")
    rig = SensorRig(s, None)
    rig.initial = [0.1, -0.05, pi / 2]
    controls = StudentControls(s, navigation=SimpleNamespace(sensors=rig))
    close = controls.set_gripper(arm="left", gripper=1)
    sample = close["close_sample"]
    assert set(sample) == {"tick", "gap_mm", "pad_xyz", "approach_axis"}
    assert np.linalg.norm(sample["approach_axis"]) == pytest.approx(1.0, abs=1e-5)
    assert sample["tick"] == 0 and sample["gap_mm"] == pytest.approx(20)
    assert "close_sample" not in controls.set_gripper(arm="left", gripper=-1)
    context = EpisodeContext()

    def grip(target, result):
        return dict(tool="set_gripper", arguments=dict(arm="left", gripper=target), result=result)

    def cell(*calls):
        context.record(dict(code="action", feedback=dict(exception=None, call_results=calls)))

    def observe(tick, height):
        pad = np.add(sample["pad_xyz"], [0, 0, height]).tolist()
        sensors = dict(
            arm_fk={"left": {"pad_xyz": pad}}, gripper_gap_mm=dict(left=dict(measured=18.1)), base_from_start_m_rad=None
        )
        state = dict(ticks=tick, measured=[0], target=[0])
        return context.observe(["f", "l", "r"], state, sensors)["since_close_mm"]

    cell(grip(1, close), dict(tool="set_lift", arguments=dict(height_mm=-100), result=dict(status="moved")))
    held = observe(2000, 0.16)["left"]
    assert (held["from_tick"], held["to_tick"], held["gap_then"], held["gap_now"]) == (0, 2000, 20, 18.1)
    assert held["pad_travel"] == [0, 0, 160]
    cell(grip(1, dict(status="moved", close_sample=dict(sample, tick=2001, gap_mm=18))))
    assert observe(2400, 0.20)["left"]["from_tick"] == 0
    cell(grip(-1, dict(status=status, executed_steps=steps, reason="motor_feedback_unavailable")))
    assert ("left" in observe(3000, 0.20)) == active
    if status == "execution_failed" and steps:
        assert "4 executed steps" in context.recent[-1]["feedback"]


@pytest.mark.parametrize("lost_before_close", [False, True])
def test_no_map_pose_keeps_encoder_gap_without_fabricating_a_hand_position(lost_before_close):
    from examples.hei_rebot.backend import StudentControls
    from examples.hei_rebot.restocking.context import EpisodeContext, grip_note, measurement_note

    sim = station()
    sim.sku, sim.trajectory_history, sim.restock_plan = "Coke375", None, {"side": "left"}
    sim.set_gripper = lambda **kwargs: dict(status="moved")
    rig = SensorRig(sim, None)
    rig.initial = [0.1, -0.05, pi / 2]
    controls = StudentControls(sim, navigation=SimpleNamespace(sensors=rig))
    if lost_before_close:
        rig._wheel_origin = None
    close = controls.set_gripper(arm="left", gripper=1)
    assert (close["close_sample"]["pad_xyz"] is None) == lost_before_close
    assert (close["close_sample"]["approach_axis"] is None) == lost_before_close
    rig._wheel_origin = None
    ctx = EpisodeContext()
    call = dict(tool="set_gripper", arguments=dict(arm="left", gripper=1), result=close)
    ctx.record(dict(code="close", feedback=dict(exception=None, call_results=[call])))
    state = dict(ticks=100, measured=[0], target=[0])
    sensors = dict(
        arm_fk=None,
        operation_frame="map",
        gripper_gap_mm=dict(left=dict(measured=16.5, target=0)),
        navigation=dict(pose=None, localization="unavailable"),
        last_fine_motion=dict(visual_reason="disputed_depth"),
    )
    observation = ctx.observe(["f", "l", "r"], state, sensors)
    grip = observation["since_close_mm"]["left"]
    assert grip["pad_travel"] is None and grip["gap_then"] == pytest.approx(20) and grip["gap_now"] == 16.5
    grip["proposal_before_close"] = dict(arm="left", index=1, approach="top", width_mm=32)
    payload = dict(sensors=sensors, robot=state, prior=[], episode_context=observation, task=dict(sku="Coke375"))
    assert grip_note(payload) is None
    note = measurement_note(payload, [])["text"]
    assert "disputed_depth" in note and "16.5" in note and "20" in note and "32" in note
    assert "pad Z" not in note and "held" not in note
    grip["gap_now"] = 0.0
    assert "zero gap" in grip_note(payload)["text"]
    sensors.update(arm_fk=dict(left=dict(pad_xyz=[0.21, 0, 0.45])), cameras=dict(front=dict(fov_deg=[85, 65])))
    sensors["navigation"].update(pose=[0, 0, 0], localization="front_rgbd_survey_wheel_odometry")
    restored = ctx.observe(["f", "l", "r"], state, sensors)["since_close_mm"]["left"]
    assert (restored["pad_travel"] is None) == lost_before_close


def moving_station(monkeypatch):
    from examples.hei_rebot.navigation import _mapped

    s = station()
    s.timeline, s.events_log = [], []
    s._guard = lambda: None
    s._step = lambda: setattr(s, "ticks", s.ticks + 1)
    s.sku, s.restock_plan, s.trajectory_history = "Coke375", {"side": "left"}, None
    rig = SensorRig(s, lambda _: camera(s.ticks))
    rig.initial = [2, 3, pi / 2]
    s.decisions.odometry = rig.odometry
    monkeypatch.setattr(_mapped, "base_path", lambda *args: np.zeros((21, 3)))
    return rig


@pytest.mark.parametrize("cycles, angle", [(1, 0.0), (-1, 0.0), (1, -pi + 0.05), (-2, pi - 0.02)])
def test_alignment_preserves_encoder_winding_and_reports_principal_visual_angle(monkeypatch, cycles, angle):
    from examples.hei_rebot.navigation._rgbd import RelativeMotion

    rig = moving_station(monkeypatch)
    yaw = cycles * 2 * pi + angle
    monkeypatch.setattr(rig.odometry, "at_exposure", lambda t: np.array([0.0, 0.0, yaw + 0.01]))
    # Deliberately ask for a different turn so the command cannot supply the winding.
    report = rig._correct([0.0, 0.0, 0.0], pi / 2, RelativeMotion((0.0, 0.0, angle), None), [0.0, 0.0, 0.0])
    assert report["measured"][2] == pytest.approx(yaw)
    assert report["wheel"][2] == pytest.approx(yaw + 0.01)
    assert report["visual"][2] == pytest.approx(angle)
    assert report["error"][2] == pytest.approx(-yaw)
    assert report["yaw_cycles_from_wheels"] == rig.fine_motion["yaw_cycles_from_wheels"] == cycles
    assert rig.displacement()[2] == pytest.approx(yaw)


@pytest.mark.parametrize("yaw", [pi - 0.005, pi + 0.005, -pi + 0.005, -pi - 0.005])
def test_symmetric_views_half_a_turn_apart_keep_both_readings_without_a_map_fix(monkeypatch, yaw):
    from examples.hei_rebot.navigation._rgbd import RelativeMotion

    rig = moving_station(monkeypatch)
    monkeypatch.setattr(rig.odometry, "at_exposure", lambda t: np.array([0, 0, yaw]))
    report = rig._correct([0, 0, 0], pi / 2, RelativeMotion((0.0, 0.0, 0.0), None), [0.0, 0.0, 0.0])
    assert report["source"] == "unavailable" and report["measured"] is None
    assert report["wheel"][2] == pytest.approx(yaw) and report["visual"][2] == 0
    assert report["visual_reason"] == rig.fine_motion["visual_reason"] == "ambiguous_winding"
    assert "yaw_cycles_from_wheels" not in report
    assert rig.displacement() is None and rig.capture("front").world_from_camera is None


@pytest.mark.parametrize("exposure_tick", [1, 9, 16])
@pytest.mark.parametrize("angle", [0, pi / 2])
def test_next_wheel_read_after_visual_fix_only_integrates_unseen_interval(exposure_tick, angle):
    from examples.hei_rebot.navigation._rgbd import RelativeMotion
    from examples.hei_rebot.restocking.motion import observed_step

    sim = station()
    rig = SensorRig(sim, lambda name: camera(sim.ticks))
    rig.initial = [0, 0, pi / 2]
    sim.decisions.odometry = rig.odometry
    sim._step = lambda: setattr(sim, "ticks", sim.ticks + 1)
    for _ in range(exposure_tick):
        observed_step(sim)
    change = RelativeMotion((0.0017, 0.0, angle), None)
    result = rig._correct([0.0, 0.0, 0.0], pi / 2, change, [0, 0.002, angle])
    assert result["wheel"] == pytest.approx([0, exposure_tick * 0.0002, 0])
    assert rig.displacement() == pytest.approx([0, 0.0017, angle])
    sim.chassis.wheels.speed[:] = 0
    for _ in range(17 - exposure_tick):
        observed_step(sim)
    # Trapezoidal raw integration, 0.1 m/s to zero in 17 ticks. Only the final interval follows the fix.
    tail = 0.0017 * ((17 - exposure_tick) / 17) ** 2
    assert rig.odometry.read(17) == pytest.approx([0.0017, 0.0, 0.0])
    assert rig.displacement() == pytest.approx([-np.sin(angle) * tail, 0.0017 + np.cos(angle) * tail, angle])
    for _ in range(17):
        observed_step(sim)
    assert rig.displacement() == pytest.approx([-np.sin(angle) * tail, 0.0017 + np.cos(angle) * tail, angle])


@pytest.mark.parametrize("mode", ["mapped", "lost", "capture_error", "visual"])
def test_wheel_receipt_excludes_precommand_extrapolation_even_across_a_fix(monkeypatch, mode):
    from examples.hei_rebot.navigation import _mapped
    from examples.hei_rebot.navigation._encoders import WheelOdometry
    from examples.hei_rebot.navigation._rgbd import RelativeMotion

    rig = moving_station(monkeypatch)
    sim = rig.sim
    # A decelerating yaw interval straddles a verified map fix and the next action.
    samples = iter((0.0, 0.03, 0.0, 0.0))
    monkeypatch.setattr(WheelOdometry, "_measure", lambda self: np.array([0, 0, next(samples)]))
    rig.odometry = sim.decisions.odometry = WheelOdometry(0, sim.dt, None)
    for tick in range(1, 34):
        sim.ticks = tick
        rig.odometry.sample(dict(ticks=tick), sim.dt)
        if tick == 31:
            rig._anchor([0, 0, 0.4], rig.odometry.at_exposure(tick))
    if mode == "lost":
        rig._wheel_origin = None
        rig.survey = SimpleNamespace(locate=lambda _: None)
    if mode == "capture_error":
        rig.raw = lambda _: camera(33)
    change = RelativeMotion((0.0, 0.0, 0.01), None) if mode == "visual" else RelativeMotion(None, "too_few_features")
    monkeypatch.setattr(_mapped, "relative_motion", lambda *a, **kw: change)
    result = rig.move_base(0, 0, 0.1)
    track = result["tracking"]
    # The last 2 ms is 1/17 of the interval in time and 1/289 of its integrated yaw.
    tail = 0.03 * 0.034 / 2 / 17**2
    assert sim.ticks == 54
    assert rig.odometry.read(sim.ticks)[2] == pytest.approx(0.00102)
    if mode == "lost":
        assert track["measured"] is None
        assert track["wheel_start_frame"][2] == pytest.approx(tail, abs=5e-8)
    else:
        assert track["wheel"][2] == pytest.approx(tail, abs=5e-8)
        assert (result["status"] == "execution_failed") == (mode == "capture_error")
        # The independent fix occurred 6 ms before the sample at tick 34.
        progress = 0.01 if mode == "visual" else tail
        assert rig.displacement()[2] == pytest.approx(0.4 + 8 * tail + progress)


@pytest.mark.parametrize("start, steps", [(32, 1), (30, 3)])
def test_relative_fixes_within_one_wheel_interval_keep_the_corrected_start(monkeypatch, start, steps):
    from examples.hei_rebot.navigation import _mapped
    from examples.hei_rebot.navigation._encoders import WheelOdometry
    from examples.hei_rebot.navigation._rgbd import RelativeMotion
    from examples.hei_rebot.restocking.motion import observed_step

    rig = moving_station(monkeypatch)
    sim = rig.sim
    samples = iter((0.0, 0.03, 0.0, 0.0))
    monkeypatch.setattr(WheelOdometry, "_measure", lambda self: np.array([0, 0, next(samples)]))
    rig.odometry = sim.decisions.odometry = WheelOdometry(0, sim.dt, None)
    monkeypatch.setattr(_mapped, "base_path", lambda *args: np.zeros((1, 3)))
    for _ in range(start):
        observed_step(sim)

    # Trapezoidal integration of a linear deceleration over ticks 17 through 34.
    tail = 0.03 * 0.034 / 2 / 17**2
    yaw = 0.00102 - (34 - start) ** 2 * tail
    expected = np.zeros(3)
    for _ in range(steps):
        # An independent camera translation tests rotation by the corrected heading.
        angle = (2 * (34 - sim.ticks) - 1) * tail
        change = RelativeMotion((0.001, 0, angle), None)
        monkeypatch.setattr(_mapped, "relative_motion", lambda *a, change=change, **kw: change)
        receipt = rig.move_base(0, 0, 1e-8)["tracking"]
        assert receipt["source"] == "front_rgbd_map"
        expected += [-np.sin(yaw) * 0.001, np.cos(yaw) * 0.001, 0]
        yaw += angle
    assert sim.ticks == 33
    expected[2] = yaw + tail
    observed_step(sim)
    assert rig.odometry.read(34)[2] == pytest.approx(0.00102)
    assert rig.displacement() == pytest.approx(expected, abs=1e-11)
    for _ in range(17):
        observed_step(sim)
    assert rig.displacement() == pytest.approx(expected, abs=1e-11)


def test_verified_correction_is_visible_to_the_very_next_action(monkeypatch):
    from examples.hei_rebot.navigation import _mapped
    from examples.hei_rebot.navigation._rgbd import RelativeMotion
    from examples.hei_rebot.navigation.hei import StationDrive

    rig = moving_station(monkeypatch)
    fixes = iter([RelativeMotion((0.0, 0.0, pi / 2), None), RelativeMotion(None, "too_few_features")])
    monkeypatch.setattr(_mapped, "relative_motion", lambda a, b, *, intermediate: next(fixes))
    before = rig.capture("front").world_from_camera
    r = rig.move_base(0.0, 0.1, 0.0)["tracking"]
    assert r["wheel"] == pytest.approx([0, 0.0042, 0])
    assert r["measured"] == r["visual"] == pytest.approx([0, 0, pi / 2])
    assert r["source"] == "front_rgbd_map"
    assert rig.pose() == pytest.approx([2, 3, pi])
    assert not np.array_equal(before, rig.capture("front").world_from_camera)
    assert rig.odometry.read(21)[0] == pytest.approx(0.0034)
    other = rig.move_base(-0.1, 0, 0)["tracking"]
    assert other["source"] == "wheel_odometry_map"
    assert other["visual"] is None and other["visual_reason"] == "too_few_features"
    assert other["measured"] == other["wheel"] == pytest.approx([-0.0042, 0, 0])
    assert rig.pose() == pytest.approx([1.9958, 3, pi])
    delta, twist = StationDrive(rig.sim, sensors=rig).read()
    assert delta == pytest.approx([0, 0.0042, pi / 2])
    assert twist == pytest.approx([0.1, 0, 0])


def test_simultaneous_translation_and_turn_adds_two_synchronized_exposures_without_extra_steps(monkeypatch):
    from examples.hei_rebot.navigation import _mapped
    from examples.hei_rebot.navigation._rgbd import RelativeMotion

    rig = moving_station(monkeypatch)
    monkeypatch.setattr(_mapped, "base_path", lambda *args: np.zeros((450, 3)))
    stamps = []

    def sample():
        stamps.append(rig.sim.ticks)
        return rig.sim.ticks

    def check(before, after, *, intermediate):
        assert (before, *intermediate, after) == tuple(stamps)
        return RelativeMotion(None, "no_bidirectional_match")

    monkeypatch.setattr(rig, "_exposure", sample)
    monkeypatch.setattr(_mapped, "relative_motion", check)
    result = rig.move_base(0.5, 0, pi / 2)
    assert stamps == [0, 150, 300, 450] and result["executed_steps"] == 450
    assert rig.sim.events_log[-1]["rgbd"]["intermediate_ticks"] == [150, 300]
    assert result["tracking"]["source"] == "wheel_odometry_map"
    stamps.clear()
    rig.move_base(0.4, 0.0, 0.0)
    assert stamps == [450, 675, 900]


@pytest.mark.parametrize("at", [225, 450])
def test_exposure_failure_preserves_real_fine_motion(monkeypatch, at):
    from examples.hei_rebot.navigation import _mapped

    rig = moving_station(monkeypatch)
    monkeypatch.setattr(_mapped, "base_path", lambda *args: np.zeros((450, 3)))
    rig.raw = lambda _: camera(rig.sim.ticks - int(rig.sim.ticks == at))
    result = rig.move_base(0.4, 0, 0)
    assert result["status"] == "execution_failed"
    assert result["executed_steps"] == rig.sim.ticks == at
    assert not rig.sim.base_velocity.any()
    track = result["tracking"]
    assert track["wheel"] == track["measured"] == pytest.approx([0.0, 0.1 * at * rig.sim.dt, 0.0])
    assert track["source"] == "wheel_odometry_map" and track["visual"] is None
    assert track["visual_reason"] == result["reason"] == "front_capture_failed"
    assert rig.fine_motion == dict(tick=at, source=track["source"], visual_reason=result["reason"])
    (event,) = rig.sim.events_log
    assert event["start"] == 0 and event["end"] == at and event["tracking"] == track
    assert "synchronized raw frame" in event["detail"] and "detail" not in result


@pytest.mark.parametrize("at", [225, 450])
@pytest.mark.parametrize("fault", ["invalid", "stale"])
def test_encoder_failure_during_fine_motion_preserves_the_wheel_measurement(monkeypatch, at, fault):
    from examples.hei_rebot.navigation import _mapped

    rig = moving_station(monkeypatch)
    monkeypatch.setattr(_mapped, "base_path", lambda *args: np.zeros((450, 3)))

    state = rig.state

    def read():
        if rig.sim.ticks == at:
            if fault == "stale":
                return dict(state(), ticks=at - 1)
            rig.sim.data.qpos[0] = np.nan
        return state()

    rig.state = read
    result = rig.move_base(0.4, 0, 0)
    assert result["status"] == "execution_failed"
    assert result["executed_steps"] == rig.sim.ticks == at
    assert not rig.sim.base_velocity.any()
    track = result["tracking"]
    assert result["reason"] == track["visual_reason"] == "motor_feedback_unavailable"
    assert rig.fine_motion == dict(tick=at, source="wheel_odometry_map", visual_reason=result["reason"])
    assert track["wheel"] == track["measured"] == pytest.approx([0.0, 0.1 * at * rig.sim.dt, 0.0])
    assert track["visual"] is None and "detail" not in result
    message = "Stale encoder readings" if fault == "stale" else "Motor feedback unavailable"
    assert rig.sim.events_log[-1]["detail"] == message


def test_capture_error_during_unlocalized_rotation_does_not_invent_a_fix(monkeypatch):
    rig = moving_station(monkeypatch)
    rig._wheel_origin = None
    rig.survey = SimpleNamespace(locate=lambda _: pytest.fail("No valid exposure"))
    rig.raw = lambda _: camera(0)
    result = rig.move_base(0, 0, 0.5)
    assert result["status"] == "execution_failed" and result["executed_steps"] == 21
    assert rig.displacement() is None and result["tracking"]["measured"] is None
    assert result["tracking"]["source"] == "unavailable"
    assert result["tracking"]["wheel_start_frame"] == pytest.approx([0.0042, 0, 0])
    assert rig.fine_motion["visual_reason"] == "front_capture_failed"


@pytest.mark.parametrize("lost", [False, True])
def test_registration_failure_keeps_executed_motion_private_diagnostics(monkeypatch, lost):
    from examples.hei_rebot.navigation import _mapped

    def mismatch(*args, **kwargs):
        raise ValueError("Camera and survey calibration differ /private/survey")

    rig = moving_station(monkeypatch)
    if lost:
        rig._wheel_origin = None
        rig.survey = SimpleNamespace(locate=mismatch)
    else:
        monkeypatch.setattr(_mapped, "relative_motion", mismatch)
    result = rig.move_base(0, 0, 0.5)
    assert result["status"] == "execution_failed"
    assert result["executed_steps"] == rig.sim.ticks == 21
    assert result["reason"] == "front_registration_failed"
    assert not rig.sim.base_velocity.any() and "/private" not in str(result)
    assert len(rig.sim.events_log) == 1 and "/private" in rig.sim.events_log[0]["detail"]
    assert result["tracking"]["source"] == ("unavailable" if lost else "wheel_odometry_map")
    assert (result["tracking"]["measured"] is None) == lost
    assert (rig.displacement() is None) == lost


@pytest.mark.parametrize(
    "fault, reason",
    [
        (OSError, "front_capture_failed"),
        (ValueError, "front_capture_failed"),
        ("stale", "motor_feedback_unavailable"),
        ("motor_io", "motor_feedback_unavailable"),
    ],
)
def test_agent_can_retry_failed_first_exposure_without_leaking_diagnostics(tmp_path, monkeypatch, fault, reason):
    from contextlib import closing

    from examples.hei_rebot.agent import Agent
    from examples.hei_rebot.navigation.hei import StationNavigation
    from examples.hei_rebot.navigation.trial import controlled_map

    rig = moving_station(monkeypatch)
    sim = rig.sim
    sim.sim, sim.claim, sim.rgb = sim, None, sim.state
    sim.restock = sim.mobile = True
    sim.tabletop = False

    def capture(name):
        return camera(sim.ticks) if name == "front" else Frame(np.zeros((8, 8, 3), np.uint8), sim.ticks)

    def failed_capture(name):
        raise fault("/private/front/rgbd")

    def failed_state():
        raise OSError("/private/motors")

    rig.raw = capture
    nav = StationNavigation(sim, controlled_map(tmp_path, initial=rig.initial), tmp_path, sensors=rig)
    with closing(nav.session):
        agent = Agent(sim, navigation=nav)
        sim.decisions.order_score = None  # This sensor fixture has no physics scene.
        agent.request()
        with monkeypatch.context() as patch:
            if fault == "stale":
                state = rig.state
                patch.setattr(rig, "state", lambda: dict(state(), ticks=-1))
            elif fault == "motor_io":
                patch.setattr(rig, "state", failed_state)
            else:
                patch.setattr(rig, "raw", failed_capture)
            feedback = agent.execute("robo.move_base(dx=0.1)")
        assert feedback["exception"] is None
        result = feedback["call_results"][0]["result"]
        assert result["status"] == "execution_failed" and result["reason"] == reason
        assert result["executed_steps"] == sim.ticks == 0 and not sim.base_velocity.any()
        assert result["tracking"]["wheel"] == [0, 0, 0] and result["tracking"]["visual"] is None
        assert not sim.timeline
        (event,) = sim.events_log
        assert event["start"] == event["end"] == 0
        detail = {"stale": "Stale encoder readings", "motor_io": "/private/motors"}.get(fault, "/private/front/rgbd")
        assert event["detail"] == detail
        request = agent.request()
        assert detail not in str(feedback) and detail not in str(request)
        payload = json.loads(request["messages"][1]["content"][0]["text"])
        assert payload["prior"][-1]["result"]["reason"] == reason
        assert payload["sensors"]["last_fine_motion"]["visual_reason"] == reason
        retry = agent.execute("robo.move_base(dx=0.1)")
        assert retry["call_results"][0]["result"]["status"] == "moved" and sim.ticks == 21


def test_lost_wheel_sample_preserves_partial_motion_without_a_pose(monkeypatch):
    rig = moving_station(monkeypatch)
    rig.sim.chassis.wheels.speed[:] = np.nan
    report = rig.move_base(0.4, 0.0, 0.0)
    assert report["executed_steps"] == rig.sim.ticks
    assert 0 < rig.sim.ticks < 21 and not rig.sim.base_velocity.any()
    assert report["status"] == "execution_failed" and report["reason"] == "wheel_feedback_unavailable"
    track = report["tracking"]
    assert track["source"] == "unavailable" and track["wheel"] is track["measured"] is None
    assert rig.sim.events_log[-1]["end"] == rig.sim.ticks and rig.displacement() is None


def test_disputed_measurement_never_restores_a_hidden_pose(monkeypatch):
    from examples.hei_rebot.navigation import _mapped
    from examples.hei_rebot.navigation._rgbd import RelativeMotion

    rig = moving_station(monkeypatch)
    monkeypatch.setattr(
        _mapped, "relative_motion", lambda a, b, *, intermediate: RelativeMotion(None, "disputed_depth")
    )
    r = rig.move_base(0.0, 0.1, 0.0)["tracking"]
    assert r["wheel"][1] > 0 and r["visual"] is None
    assert r["source"] == "unavailable" and r["measured"] is None and r["error"] is None
    assert rig.displacement() is None and rig.capture("front").world_from_camera is None
    assert len(rig.state()["measured"]) == 18
    with pytest.raises(ValueError, match="localization"):
        rig.move_base(0, 0.1, 0)
    with pytest.raises(ValueError, match="localization"):
        rig.move_arm("left", dxyz=[0.01, 0, 0])
    assert rig.sim.ticks == 21


def test_wheel_and_visual_receipts_can_be_used_inside_a_cell(monkeypatch):
    from examples.hei_rebot.cells import Cells
    from examples.hei_rebot.navigation import _mapped
    from examples.hei_rebot.navigation._rgbd import RelativeMotion

    rig = moving_station(monkeypatch)
    cells = Cells(("move_base",))
    fixes = iter([RelativeMotion(None, "too_few_features"), RelativeMotion((0.0, 0.001, 0), None)])
    monkeypatch.setattr(_mapped, "relative_motion", lambda a, b, *, intermediate: next(fixes))
    cells.execute(
        'a = robo.move_base(dx=0.02)\nb = robo.move_base(dy=0.01)\nx = b["tracking"]["measured"][0]',
        lambda name, args: rig.move_base(args.get("dx", 0), args.get("dy", 0), 0),
    )
    assert cells._locals["x"] == pytest.approx(-0.001)


@pytest.mark.parametrize("angle", [0.6, -1.3])
def test_relocalization_uses_only_requested_rotation_and_endpoint_survey(monkeypatch, angle):
    from examples.hei_rebot.navigation import _mapped
    from examples.hei_rebot.navigation._rgbd import Fix, RelativeMotion
    from examples.hei_rebot.navigation.hei import StationDrive
    from examples.hei_rebot.navigation.session import map_displacement

    rig = moving_station(monkeypatch)
    rig._wheel_origin = None
    rig.initial = [0.58, -0.2, pi - 0.01]
    rig.odometry._pose = np.array([0.6, 0.7, 2 * pi + 0.1])
    goal = (0.52, -0.18, -pi + 0.04)
    commands = []
    sim = rig.sim
    advance = sim._step

    def take():
        commands.append(sim.base_velocity.copy())
        advance()

    sim._step = take

    def match(view):
        assert sim.ticks == 21 and not sim.base_velocity.any()
        assert view.depth_m.shape == (8, 8)
        return Fix(goal, None, 64, 8, 6, 0.18, 3, 2.0)

    rig.survey = SimpleNamespace(locate=match)
    monkeypatch.setattr(_mapped, "base_path", lambda start, delta, dt: np.linspace(start, delta, 22)[1:])
    # A relative displacement cannot be used as a missing absolute pose.
    monkeypatch.setattr(_mapped, "relative_motion", lambda *a, **kw: RelativeMotion((0.05, -0.1, 0.3), None))
    r = rig.move_base(0.0, 0.0, angle)["tracking"]
    assert r["measured"] is r["error"] is r["visual"] is r["wheel"] is None
    assert r["wheel_start_frame"] == pytest.approx([0.004179, 0.0004193, 0], abs=1e-6)
    assert r["source"] == "front_rgbd_relocalized"
    assert r["visual_start_body"] == [0.05, -0.1, 0.3] and r["local_reason"] is None
    assert not np.asarray(commands)[:, :2].any()
    assert np.sum(np.asarray(commands)[:, 2]) * sim.dt == pytest.approx(angle)
    assert sim.events_log[-1]["relocalization"]["pose"] == goal
    assert rig.fine_motion["source"] == "front_rgbd_relocalized"
    assert rig.pose() == pytest.approx(goal)
    assert rig.displacement() == pytest.approx([-0.06, 0.02, 0.05])
    assert rig.capture("front").world_from_camera is not None
    delta, _ = StationDrive(sim, sensors=rig).read()
    assert map_displacement(rig.initial[2], delta) == pytest.approx(rig.displacement())
    monkeypatch.setattr(_mapped, "relative_motion", lambda *a, **kw: RelativeMotion(None, "too_few_features"))
    wheel = rig.move_base(0.01, 0, 0)["tracking"]
    assert wheel["measured"] == pytest.approx([0.0042 * np.cos(goal[2]), 0.0042 * np.sin(goal[2]), 0], abs=1e-6)


@pytest.mark.parametrize("missing", ["ambiguous", "no_depth", "no_survey"])
def test_lost_pose_cannot_drive_xy_or_invent_a_fix(monkeypatch, missing):
    from examples.hei_rebot.navigation._rgbd import Fix

    rig = moving_station(monkeypatch)
    rig._wheel_origin = None
    if missing != "no_survey":
        rig.survey = SimpleNamespace(locate=lambda frame: Fix(None, "ambiguous", 60, 4, 2, 0.1, 2, 1.0))
    if missing == "no_depth":
        monkeypatch.setattr(rig, "_exposure", lambda: None)
    for x, y, yaw in ((0.01, 0, 1.0), (0, -0.01, 0.1), (0, 0, 0)):
        with pytest.raises(ValueError, match="localization"):
            rig.move_base(x, y, yaw)
    assert rig.sim.ticks == 0
    if missing == "no_survey":
        with pytest.raises(ValueError, match="localization"):
            rig.move_base(0, 0, 0.5)
        return
    answer = rig.move_base(0, 0, 0.5)["tracking"]
    assert answer["source"] == "unavailable" and answer["measured"] is None
    assert answer["visual_reason"] == ("ambiguous" if missing == "ambiguous" else "no_front_depth")
    assert rig.displacement() is None and rig.capture("front").world_from_camera is None
    with pytest.raises(ValueError, match="localization"):
        rig.move_arm("right", dxyz=[0.0, 0.1, 0.0])
    assert rig.sim.ticks == 21


@pytest.mark.parametrize("reason", [None, "disputed_depth"])
def test_lost_map_can_show_local_rotation_without_recovering_a_pose(monkeypatch, reason):
    from examples.hei_rebot.navigation import _mapped
    from examples.hei_rebot.navigation._rgbd import Fix, RelativeMotion
    from examples.hei_rebot.restocking.context import _outcome

    rig = moving_station(monkeypatch)
    rig.initial = [0, 0, 0]
    rig._wheel_origin = None
    rig.survey = SimpleNamespace(locate=lambda _: Fix(None, "insufficient_views", 20, 1, 0, 0.2, 0, None))
    change = None if reason else (0.0001, -0.0001, 0.0002)
    monkeypatch.setattr(_mapped, "relative_motion", lambda *a, **kw: RelativeMotion(change, reason))
    receipt = rig.move_base(0, 0, 0.5)
    track = receipt["tracking"]
    assert track["source"] == "unavailable" and track["visual_reason"] == "insufficient_views"
    assert track["map_pose"] is track["measured"] is track["error"] is track["visual"] is None
    assert rig.displacement() is None and rig.capture("front").world_from_camera is None
    assert track["local_reason"] == reason
    assert track["visual_start_body"] == (list(change) if change else None)
    assert rig.sim.events_log[-1]["rgbd"]["pose"] == change
    text = _outcome(dict(tool="move_base", result=receipt, arguments=dict(dyaw=0.5)))
    assert "map travel unknown" in text
    if reason:
        assert "disputed_depth" in text
    else:
        assert "0.5" in text and "0.0002" in text and "RGB-D" in text


def test_sensor_move_and_nav_share_rotated_measured_shelf_before_first_step(tmp_path, monkeypatch):
    from contextlib import closing

    from examples.hei_rebot.navigation.control import PredictedCollision
    from examples.hei_rebot.navigation.hei import StationNavigation
    from examples.hei_rebot.navigation.trial import controlled_map

    rig = moving_station(monkeypatch)
    path = controlled_map(tmp_path, initial=rig.initial)
    config = json.loads(path.read_text())
    # At yaw +pi/2 the left fingertips project to map Y=3.317 m, X near 1.77 m.
    config["shelves"][0].update(origin=[1.71, 3.355, 0.917], width=0.11, depth=0.04, yaw=0)
    path.write_text(json.dumps(config))
    nav = StationNavigation(rig.sim, path, tmp_path, sensors=rig)
    with closing(nav.session):
        blocked = rig.move_base(0, 0.12, 0)
        assert blocked["reason"].startswith("shelf_collision")
        assert blocked["executed_steps"] == rig.sim.ticks == 0
        with pytest.raises(PredictedCollision, match="shelf_collision"):
            nav.session.drive.prepare((0.30, 0, 0))
        assert rig.sim.ticks == 0 and not rig.sim.base_velocity.any()
