import json

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")

from examples.hei_rebot.agent import Agent


@pytest.fixture(scope="module")
def model():
    from examples.hei_rebot.restocking import RestockStation

    scene = RestockStation(optical_backend="mujoco")
    scene.close()
    assert not scene.model.vis.global_.bvactive
    return scene.model


@pytest.fixture
def station(model):
    from examples.hei_rebot.restocking import RestockStation

    sim = RestockStation(optical_backend="mujoco", model=model, episode_seed=0, slot_y=0.13)
    yield sim
    sim.close()


def test_supermarket_robot_contact_coverage(station):
    """A disabled wrist, finger or link must fail even without a particular trajectory."""
    m = station.model
    solid = (m.geom_contype | m.geom_conaffinity) != 0
    robot = np.flatnonzero(solid & (m.geom_bodyid > 0) & (m.geom_bodyid < station.fixture_body))
    assert len(robot) >= 30
    for arm in ("left", "right"):
        assert set(station.pads[arm]) <= set(robot)
        assert m.body(arm + "_wrist_camera_link").id in m.geom_bodyid[robot]
    for i in robot:
        accepts = (m.geom_contype[i] & m.geom_conaffinity) | (m.geom_conaffinity[i] & m.geom_contype)
        blocked = np.flatnonzero(solid & (accepts == 0))
        assert not blocked.size, (m.body(m.geom_bodyid[i]).name, blocked[:10])
        body = m.geom_bodyid[i]
        assert m.body_contype[body] & m.geom_contype[i]
        assert m.body_conaffinity[body] & m.geom_conaffinity[i] == m.geom_conaffinity[i]
    assert not m.nexclude
    ids = set(robot)
    assert not any(set(c.geom) <= ids and c.dist < 0 for c in station.data.contact)


def test_supermarket_collision_extents_match_hei_meshes(model):
    """Compare local bounds after undoing MuJoCo's mesh recentering."""
    from scipy.spatial.transform import Rotation

    m = model
    for b in range(1, m.body("retail_fixture").id):
        geoms = np.flatnonzero(m.geom_bodyid == b)
        if not len(geoms):
            continue
        clouds = {True: [], False: []}
        for g in geoms:
            mesh = m.geom_dataid[g]
            assert mesh >= 0
            start = m.mesh_vertadr[mesh]
            vertices = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
            rot = Rotation.from_quat(np.roll(m.geom_quat[g], -1))
            clouds[bool(m.geom_contype[g])].append(rot.apply(vertices) + m.geom_pos[g])
        solid, visual = (np.vstack(group) for group in clouds.values())
        for bound in (np.min, np.max):
            np.testing.assert_allclose(bound(solid, axis=0), bound(visual, axis=0), atol=1e-6, err_msg=m.body(b).name)


def test_supermarket_self_contacts_generate_force(station):
    import mujoco as mj

    m, d = station.model, station.data
    # Two commanded poses from the archived A order. Static probes only.
    d.qpos[m.jnt_qposadr[station.arms["right"]]] = [0.549, -2.291, -1.549, 0.846, -0.009, 1.171]
    for left, pair in [
        ([-0.806, -2.038, -0.701, -0.585, -0.688, -0.511], ("a_right_link6", "b_left_link6")),
        ([-1.102, -2.586, -0.748, -1.037, -0.940, -0.695], ("lift_carriage_link", "b_left_link4")),
    ]:
        d.qpos[m.jnt_qposadr[station.arms["left"]]] = left
        for arm in station.arms.values():
            for j in arm:
                d.actuator("hei_physics_" + m.joint(j).name).ctrl[0] = d.qpos[m.jnt_qposadr[j]]
        mj.mj_forward(m, d)
        assert _max_normal_force(m, d, *(m.body(name).id for name in pair)) > 0


@pytest.mark.parametrize("link", ["left_wrist_camera_link", "right_wrist_camera_link", "a_right_link6", "b_left_link6"])
def test_supermarket_product_contact_generates_force(station, link):
    import mujoco as mj

    # Place the free stock bottle across the housing surface for one static solve.
    m, d = station.model, station.data
    b = m.body(link).id
    geom = np.flatnonzero((m.geom_bodyid == b) & (m.geom_contype != 0))[0]
    d.joint(station.objects[station.obj] + "_free").qpos[:3] = d.geom_xpos[geom] + [0.025, 0, 0]
    mj.mj_forward(m, d)
    assert _max_normal_force(m, d, b, station.obj) > 0


def _max_normal_force(model, data, first, second):
    import mujoco as mj

    wrench = np.empty(6)
    peak = 0.0
    for i, contact in enumerate(data.contact):
        if contact.efc_address >= 0 and set(model.geom_bodyid[contact.geom]) == {first, second}:
            mj.mj_contactForce(model, data, i, wrench)
            peak = max(peak, wrench[0])
    return peak


def test_restock_reuses_collision_pass_and_scores_integrated_pose(station):
    from copy import copy

    import mujoco as mj

    m, d = station.model, station.data
    assert station.display_broadphase is None  # the fixture shares its model between episodes
    # Drop the designated bottle onto the carton floor during the test.
    d.joint(station.objects[station.obj] + "_free").qpos[2] += 0.012
    mj.mj_forward(m, d)
    reference = copy(d)
    station.opening["left"] = 1.0
    station.base_velocity[0] = 0.03
    timer = mj.mjtTimer.mjTIMER_POS_COLLISION
    contacts = set()
    for tick in range(40):
        before = d.timer[timer].number
        station._step()
        passes = d.timer[timer].number - before
        reference.ctrl[station.chassis.motors] = station.base_controls[-1]
        reference.ctrl[station.arm_act] = station.controls[-1]
        reference.ctrl[station.grip_act] = station.grip_controls[-1]
        reference.ctrl[station.right_act] = station.right_controls[-1]
        mj.mj_step(m, reference)
        np.testing.assert_array_equal(station.base_forces[-1], reference.actuator_force[station.chassis.motors])
        mj.mj_forward(m, reference)
        np.testing.assert_array_equal(d.qpos, reference.qpos)
        np.testing.assert_array_equal(d.qvel, reference.qvel)
        np.testing.assert_array_equal(d.xpos, reference.xpos)
        np.testing.assert_array_equal(d.contact.geom, reference.contact.geom)
        np.testing.assert_array_equal(d.contact.efc_address, reference.contact.efc_address)
        contacts.add(station.in_carton)
        if tick:
            assert passes == 1
    assert contacts == {False, True}


def test_aisle_matches_coke375_tour(station):
    assert station.objects[station.obj] == "hei_object_stock_Coke375_7"
    assert station.model.body_mass[station.obj] == pytest.approx(0.398)
    assert len(station.objects) == 18 + 2893
    assert sum(s.startswith("hei_object_stock_") for s in station.objects.values()) == 12
    assert sum(station.model.geom(i).name.startswith("store_product_") for i in range(station.model.ngeom)) == 2893
    station.start_decisions()
    assert station.state()["restock"]["slot_mm"] == [535, 130, 605.25]


def test_offline_segment_tools_keep_receipts_and_images_out_of_model_requests(station):
    agent = Agent(station, privileged=True)
    tools = set(agent.cells.tools)
    assert {"state", "tune_segment", "execute_segment", "recall", "move_delta", "set_lift"} <= tools
    assert not tools & {"recover", "progress", "verify_segment", "pick", "place"}
    agent.execute('p=robo.tune_segment(segment="settle")\nr=robo.execute_segment(plan_id=p["plan_id"])')
    assert station.ticks == 150
    assert agent.bridge.ledger.records[-1].env_steps == 150
    assert agent.cells._locals["r"]["verified"] is True
    assert "remaining_steps" not in station.state()["restock"]
    assert station.state()["restock"]["stage"] == "base_x"
    assert agent.cells._locals["r"]["executed_steps"] == 150
    assert len(agent.observe_cameras()) == 3
    with pytest.raises(ValueError, match="offline"):
        agent.request()


def test_claim_is_recorded_without_a_score_and_plans_expire(station):
    agent = Agent(station, privileged=True)
    agent.execute('p=robo.tune_segment(segment="settle")\nrobo.execute_segment(plan_id=p["plan_id"])')
    agent.execute('robo.execute_segment(plan_id=p["plan_id"])')
    assert station.ticks == 150
    assert agent.bridge.ledger.records[-1].env_steps == 0
    agent.execute('robo.finish(status="success",summary="not yet")')
    assert station.claim == "success" and not agent.success
    assert station.tune_segment("release")["reason"] == "episode_ended"


def test_mid_segment_stop_charged_and_latched(station, monkeypatch):
    step = station._step

    def interrupt():
        step()
        if station.ticks == 5:
            raise ValueError("simulator_error")

    monkeypatch.setattr(station, "_step", interrupt)
    agent = Agent(station, privileged=True)
    agent.execute('p=robo.tune_segment(segment="settle")\nrobo.execute_segment(plan_id=p["plan_id"])')
    assert station.ticks == agent.bridge.ledger.records[-1].env_steps == 5
    assert station.events_log[-1]["reason"] == "simulator_error"
    assert station.tune_segment("settle")["status"] == "rejected"
    assert station.move_base(dx=0.01)["status"] == "execution_failed"
    assert station.ticks == 5


@pytest.mark.parametrize(
    "method,kwargs",
    [
        ("move_delta", dict(arm="left", dxyz=[0, 0, 0], gripper=-1)),
        ("move_pose", dict(arm="left", xyz=[0.30659, 0.23, 1.174], gripper=-1)),
        ("set_gripper", dict(arm="left", gripper=-1)),
        ("home", dict(arm="left")),
    ],
)
def test_primitives_do_not_use_the_segment_as_an_interlock(station, method, kwargs):
    station.stage = "insert"
    result = getattr(station, method)(**kwargs)
    assert result["status"] == "completed" and station.ticks > 0
    assert station.opening["left"] == (0 if method == "home" else 1)


def test_snapshot_invalidation_after_old_step_limit(station):
    agent = Agent(station, privileged=True)
    agent.bridge.views.frames["front"] = 1, np.zeros((1, 1, 3))
    station.ticks = 23900
    agent.execute('p=robo.tune_segment(segment="settle")\nr=robo.execute_segment(plan_id=p["plan_id"])')
    assert station.ticks == 24050
    assert not agent.bridge.views.frames


def test_episode_records_unverified_claim_and_stops(station, tmp_path):
    from examples.hei_rebot.restock import run

    out = tmp_path / "episode"
    report = run(
        station,
        out,
        cells=['robo.finish(status="success",summary="premature")', 'robo.finish(status="stuck",summary="stopped")'],
    )
    assert not report["success"]
    assert report["claim"] == "success" and report["steps"] == 0
    assert len(json.loads((out / "ledger.json").read_text())) == 1
    with pytest.raises(FileExistsError):
        run(station, out, cells=[])


def test_transfer_rejects_unsafe_demo(station):
    from examples.hei_rebot.restocking.motion import anchor, pose
    from examples.hei_rebot.stt import Segment

    station.stage = "insert"
    station.pad_count = 2
    start = pose(station)
    station.demos["insert"] = Segment([0, 1], [start, start], anchor(station, "insert"), [0, 1])
    assert station.tune_segment("insert", reference="demo")["status"] == "rejected"
    assert station.ticks == 0


def test_release_plan_available_without_grasp_or_support(station):
    assert station.tune_segment("release")["status"] == "ready"
    assert station.ticks == 0 and not station.samples


def test_every_sample_counts_at_fixed_threshold(station):
    station.samples.extend([(True, True, True, True, 0.001, 0.01)] * 249)
    with pytest.raises(ValueError):
        station.score()
    station.samples.append((True, True, True, True, 0.01, 0.01))
    assert not station.score()
    assert not station.checks["stable"]


def test_new_plan_expires_old_id(station):
    first = station.tune_segment("settle")
    second = station.tune_segment("settle")
    assert station.execute_segment(first["plan_id"])["reason"] == "stale_plan"
    assert station.execute_segment(second["plan_id"])["verified"]
    assert station.ticks == 150


def test_free_moves_do_not_inherit_alignment_retries(station):
    initial_x = station.measured_base[0]
    agent = Agent(station, privileged=True)
    for _ in range(3):
        agent.execute("robo.move_base(dx=-0.001)")
    assert not station.failure and not station.corrections
    assert station.ticks == agent.bridge.ledger.env_steps()
    assert len(station.events_log) == 3
    assert station.measured_base[0] == pytest.approx(initial_x - 0.003, abs=0.001)


def test_demo_can_leave_old_stage_corridor(station):
    from examples.hei_rebot.restocking.motion import anchor, pose
    from examples.hei_rebot.stt import Segment

    station.stage = "insert"
    station.pad_count = 2
    start = pose(station)
    excursion = start.copy()
    excursion[1] += 0.12
    station.demos["insert"] = Segment([0, 2, 4], [start, excursion, start], anchor(station, "insert"), [0, 0, 0])
    assert station.tune_segment("insert", reference="demo")["status"] == "ready"
    assert station.ticks == 0


def test_calibration_offset_does_not_first_pull_away(station):
    from examples.hei_rebot.restocking.motion import transfer

    station.base_goal[:2] = [-0.2, -0.1]
    station.initialize_base()
    station._apply_pose()
    motion = transfer(station, "insert", [-0.021, 0.0, 0.0], 1.0, "script")
    assert np.min(motion.points[:, 0]) >= -0.20
    # Check the corrected tool endpoint, independent of the offline reference's stance.
    assert motion.points[-1, :2] + station.script_reach_xy == pytest.approx(station.slot + [-0.021, 0.0])


def test_short_retry_has_distinct_record_and_slow_speed(station):
    from examples.hei_rebot.restocking.motion import transfer

    goal = station.slot - station.script_reach_xy
    station.base_goal[:2] = goal + [0.020, 0.0]
    station.initialize_base()
    station._apply_pose()
    station.retries["insert"] = 1
    motion = transfer(station, "insert", [0.0, 0.0, 0.0], 1.0, "script")
    assert np.max(np.abs(np.diff(motion.points[:, 0]))) / station.dt <= 0.040001
    assert motion.points[-1, :2] == pytest.approx(goal)
    assert motion.points[-1, 0] - station.base_goal[0] == pytest.approx(-0.020)
    assert np.all(np.diff(motion.points[:, 0]) <= 0)


def test_right_grip_log_uses_right_opening_and_tracks_each_hand_separately(station, monkeypatch):
    # Keep the two contact sequences distinct without relying on a particular initial grasp.
    station.set_gripper("left", -1, steps=55)
    start = station.ticks

    def contacts():
        station.pad_count = 0
        station.right_pad_count = 0 if 8 <= station.ticks - start <= 11 else 2

    monkeypatch.setattr(station, "_contacts", contacts)
    station.set_gripper("right", 1, steps=15)
    event = station.events_log[-1]
    actual = station._measured_opening("right")
    assert actual + 0.02 < station._measured_opening("left")
    assert event["opening_m"] == event["measurements"]["opening_m"] == pytest.approx(actual)
    assert event["max_zero_pad_steps"] == 4
    hands = event["measurements"]["hands"]
    assert hands["left"]["max_zero_pad_steps"] == 150
    assert hands["right"]["max_zero_pad_steps"] == 4
    assert hands["right"]["gap_m"] == pytest.approx(2 * actual)
    assert event["measurements"]["object"] == station.objects[station.obj]

    station.set_gripper("left", -1, steps=2)
    second = station.events_log[-1]
    assert second["max_zero_pad_steps"] == 20
    assert second["measurements"]["hands"]["right"]["max_zero_pad_steps"] == 0
    assert hands["right"]["max_zero_pad_steps"] == 4


def test_host_log_distinguishes_unsampled_gripper_pulse_from_delivery(station):
    from examples.hei_rebot.restocking.realism import MotorBus

    station.bus = MotorBus(station._packet(), seed=5)
    station.set_gripper("right", 1, steps=57)
    station.set_gripper("right", -1, steps=1)
    station.set_gripper("right", 1, steps=55)
    close, pulse, reclose = station.events_log
    assert close["command_bus"]["sampled"] > 0 and close["command_bus"]["applied_by_end"]
    assert pulse["command_bus"] == dict(sampled=0, applied_by_end=False)
    assert reclose["command_bus"]["applied_by_end"]
    assert not any(570 * station.dt <= t < 580 * station.dt for t in station.bus.history)
    assert station.ticks == 1130


def test_free_opening_does_not_require_a_failed_close(station):
    result = station.set_gripper("left", -1, steps=5)
    assert result["executed_steps"] == 50
    assert station.opening["left"] > 0 and station.stage == "set_gripper"


def test_observations_do_not_consume_motion_or_prevent_finish(station):
    agent = Agent(station, privileged=True)
    for _ in range(25):
        agent.execute("robo.state()")
    agent.execute('robo.finish(status="stuck",summary="over")')
    assert station.claim == "stuck" and not station.ticks


@pytest.mark.parametrize("yaw", [0.0, 0.8])
def test_world_diagonal_with_yaw_obeys_all_wheel_limits(station, yaw):
    from examples.hei_rebot.restocking.motion import Motion, base_path, preflight
    from examples.hei_rebot.robot.driver import wheel_speeds

    station.base_goal[2] = yaw
    station.initialize_base()
    delta = np.array([0.1, 0.2, 0.4])
    path = base_path(station.base_goal, delta, station.dt)
    motion = Motion("base", path, 0, "move_base")
    preflight(station, [motion])
    np.testing.assert_allclose(motion.points[-1], station.base_goal + delta)
    w = wheel_speeds(station.base_goal, motion.points, station.dt)
    assert abs(w).max() <= 9.0
    assert abs(np.diff(np.vstack((np.zeros(4), w, np.zeros(4))), axis=0)).max() <= 8 * station.dt + 1e-8


def test_feedback_reports_actual_opening_and_usage(station, tmp_path):
    from examples.hei_rebot.restock import run

    out = tmp_path / "partial"
    run(
        station,
        out,
        replay_teacher=True,
        cells=['p=robo.tune_segment(segment="settle")\nr=robo.execute_segment(plan_id=p["plan_id"])'],
    )
    record = json.loads((out / "events.json").read_text())[0]
    assert record["opening_m"] == pytest.approx(station._measured_opening("left"))
    assert record["executed_steps"] == 150
    with np.load(out / "controls.npz") as data:
        assert data["arm_lift"].shape == (150, 7)
        assert data["verification"].shape == (150, 6)
        assert data["right_arm_gripper"].shape == (150, 8)
        assert data["gripper"].shape == (150, 2)
        # Closed HEI pads now meet under load. Both racks receive equal and opposite commands.
        force = data["gripper"]
        np.testing.assert_allclose(force[:, 0], -force[:, 1], atol=1e-10)
        assert force[0] == pytest.approx([-0.7, 0.7])
        assert np.max(abs(force)) <= station.drive.pad_force(station.drive.current_limit)
        assert not station.other_pad_steps


def test_raw_lift_has_no_stage_target_or_dwell(station):
    assert station.set_lift(-2)["executed_steps"] > 0
    assert abs(station.height_mm + 2) < 1
    assert [m["phase"] for m in station.timeline] == ["set_lift"]


def test_recording_separates_finger_motion_from_carriage(station):
    from examples.hei_rebot.restocking.motion import Motion, run_motion

    station.opening["left"] = 0.3
    left, right = station.fingers["left"]
    station.data.joint(left).qpos[0] = 0.01
    station.data.joint(right).qpos[0] = -0.02
    station._apply_pose()
    points = station.base_goal + np.array([[0.0002, 0.0, 0.0], [0.0004, 0.0, 0.0]])
    move = Motion("base", points, 0, "align")
    run_motion(station, move)
    commanded = station.recorded["align"].poses
    np.testing.assert_allclose(commanded[-1, :3] - commanded[0, :3], [0.0004, 0, 0], atol=1e-12)
    station.retries["align"] = 1
    run_motion(station, move)
    assert len(station.attempts) == 2
    assert "align" not in station.recorded


def test_unassisted_cola_requires_verified_transfer(high_bay_model, tmp_path):
    from examples.hei_rebot.restock import run
    from examples.hei_rebot.restocking import RestockStation

    station = RestockStation(optical_backend="mujoco", model=high_bay_model, upper_z=1.20, episode_seed=0, slot_y=0.13)
    out = tmp_path / "unassisted"
    result = run(station, out, script=True)
    assert not result["grasp_assist"]
    assert result["peak_external_force_n"] == 0
    assert result["fixture_contact_steps"] == 0
    assert result["min_clearance_m"] > 0
    assert result["steps"] == result["ledger_steps"]
    assert result["success"] and all(result["checks"].values())
    assert result["contact_steps"] > 0
    assert result["peak_downward_n"] < 0.01
    assert (out / "contacts.csv").is_file()
    assert result["max_lift_m"] > 0.50
    assert result["contact_counts"][:2] == [0, 0]
    with np.load(out / "controls.npz") as data:
        sample = data["verification"]
        assert sample.shape == (250, 6)
        assert sample[:, :4].all()
        assert sample[:, 4].max() < 0.01
        assert sample[:, 5].max() < 0.10


def test_display_screen_rechecks_motion_and_restores_masks(monkeypatch):
    from copy import copy

    import mujoco as mj

    from examples.hei_rebot.restocking.physics import DisplayBroadphase

    spec = mj.MjSpec.from_string("""
    <mujoco>
      <option gravity="0 0 0"><flag sleep="enable"/></option>
      <worldbody>
        <body name="stock" pos="-2 0 0" sleep="never"><freejoint/><geom size=".05"/></body>
        <body name="front" sleep="init"><freejoint/><geom size=".05"/></body>
        <body name="back" pos=".1 0 0" sleep="init"><freejoint/><geom size=".05"/></body>
        <body name="far" pos="3 0 0" sleep="init"><freejoint/><geom size=".05"/></body>
      </worldbody>
    </mujoco>""")
    m = spec.compile()
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    ref = copy(d)
    display = [m.body(name).id for name in ("front", "back", "far")]
    screen = DisplayBroadphase(m, display)
    original = m.body_contype.copy(), m.body_conaffinity.copy()
    step1 = mj.mj_step1
    seen = []

    def record(model, data):
        seen.append((model.body_contype[display] | model.body_conaffinity[display]).tolist())
        step1(model, data)

    monkeypatch.setattr(mj, "mj_step1", record)
    screen.step1(m, d)
    assert seen[-1] == [0, 0, 0]
    # Change the free joint without a prior forward pass. The old xpos is stale.
    for state in (d, ref):
        state.qpos[0] = -0.101
        state.qvel[0] = 1.5
    for _ in range(16):
        step1(m, ref)
        screen.step1(m, d)
        assert seen[-1] == [1, 1, 0]
        np.testing.assert_array_equal(d.body_awake, ref.body_awake)
        np.testing.assert_array_equal(d.contact.geom, ref.contact.geom)
        np.testing.assert_array_equal(m.body_contype, original[0])
        np.testing.assert_array_equal(m.body_conaffinity, original[1])
        mj.mj_step2(m, d)
        mj.mj_step2(m, ref)
        np.testing.assert_array_equal(d.qpos, ref.qpos)
        np.testing.assert_array_equal(d.qvel, ref.qvel)
    assert d.body_awake[display].tolist() == [1, 1, 0]

    def fail(model, data):
        assert model.body_contype[display[-1]] == 0
        raise RuntimeError("step failed")

    monkeypatch.setattr(mj, "mj_step1", fail)
    with pytest.raises(RuntimeError, match="step failed"):
        screen.step1(m, d)
    np.testing.assert_array_equal(m.body_contype, original[0])
    np.testing.assert_array_equal(m.body_conaffinity, original[1])


def test_display_screen_limits_sleeping_padding_until_wake():
    from copy import copy

    import mujoco as mj

    from examples.hei_rebot.restocking.physics import DisplayBroadphase

    m = mj.MjModel.from_xml_string("""
    <mujoco>
      <option gravity="0 0 0"><flag sleep="enable"/></option>
      <worldbody>
        <body name="door" sleep="init"><joint type="slide" axis="1 0 0"/><geom size=".05"/></body>
        <body name="bottle" pos=".11 0 0" sleep="init"><freejoint/><geom size=".05"/></body>
      </worldbody>
    </mujoco>""")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    bottle = m.body("bottle").id
    screen = DisplayBroadphase(m, [bottle])
    screen.step1(m, d)
    # A 10 mm gap between sleeping objects is clear. Motion of 11 mm is
    # inside the usual 25 mm cache budget but must invalidate these bounds.
    assert bottle in screen.far
    ref = copy(d)
    for state in (d, ref):
        state.qpos[0] = 0.011
        state.qvel[0] = 0.1
    mj.mj_step1(m, ref)
    screen.step1(m, d)
    assert bottle not in screen.far
    assert d.ncon == ref.ncon == 1
    np.testing.assert_array_equal(d.contact.geom, ref.contact.geom)
    np.testing.assert_array_equal(d.contact.frame, ref.contact.frame)
    np.testing.assert_array_equal(d.body_awake, ref.body_awake)
    for state in (d, ref):
        mj.mj_step2(m, state)
    np.testing.assert_array_equal(d.efc_force, ref.efc_force)
    np.testing.assert_array_equal(d.qvel, ref.qvel)


def test_display_screen_tracks_rotating_door_with_fixed_hinge():
    import mujoco as mj

    from examples.hei_rebot.restocking.physics import DisplayBroadphase

    m = mj.MjModel.from_xml_string("""
    <mujoco>
      <option gravity="0 0 0"><flag sleep="enable"/></option>
      <worldbody>
        <body sleep="never">
          <joint name="hinge" axis="0 0 1"/>
          <geom type="box" size=".01 .2 .2" pos=".2 0 0" euler="0 0 90"/>
        </body>
        <body name="bottle" pos="0 .43 0" sleep="init"><freejoint/><geom size=".05"/></body>
      </worldbody>
    </mujoco>""")
    d = mj.MjData(m)
    bottle = m.body("bottle").id
    screen = DisplayBroadphase(m, [bottle])
    screen.step1(m, d)
    assert not d.body_awake[bottle] and not d.ncon
    d.joint("hinge").qpos[0] = np.pi / 2
    screen.step1(m, d)
    assert d.body_awake[bottle] and d.ncon == 1


def test_display_contact_wakes_neighboring_pet(station):
    """Launch a stock bottle into the promo row with only initial velocity."""
    import mujoco as mj

    m, d = station.model, station.data
    front = min(
        (i for i, n in station.objects.items() if n.startswith("hei_object_store_product_Coke375_")),
        key=lambda i: np.linalg.norm(d.xpos[i, :2] - [0.2495, 3.02]),
    )
    start = d.xpos[front].copy()
    assert start[:2] == pytest.approx([0.2495, 3.02])
    assert m.body_mass[front] == pytest.approx(m.body_mass[station.obj])
    assert not d.body_awake[front]
    assert np.count_nonzero((m.geom_bodyid == front) & (m.geom_contype == 4)) == 32
    launch = d.joint(station.objects[station.obj] + "_free")
    launch.qpos[:3] = start - [0, 0.08, 0]
    launch.qvel[1] = 1.6
    touched = set()
    for _ in range(60):
        mj.mj_step(m, d)
        for a, b in m.geom_bodyid[d.contact.geom]:
            if front in (a, b):
                touched.add(b if a == front else a)
    assert station.obj in touched and m.body("retail_fixture").id in touched
    assert any(station.objects.get(i, "").startswith("hei_object_store_product_") for i in touched)
    assert d.xpos[front, 1] - start[1] > 0.01
    assert not d.warning.number.any()


def test_cooler_and_chassis_contacts(station):
    import mujoco as mj

    m, d = station.model, station.data
    door = d.joint("cooler_door_0_1")
    mj.mj_step(m, d, nstep=60)
    assert abs(door.qpos[0]) < 1e-6
    door.qvel[0] = 1
    mj.mj_step(m, d, nstep=100)
    assert 0.1 < door.qpos[0] < 0.21
    # A deliberate overlap probes the contact masks independently of the planner.
    d.joint("base_x").qpos[0] = 0.32
    mj.mj_forward(m, d)
    pair = {m.body("retail_fixture").id, m.body("base_link").id}
    assert any(set(m.geom_bodyid[c.geom]) == pair and c.dist < 0 for c in d.contact)


def test_random_sku_replays_with_explicit_product(model):
    from examples.hei_rebot.restocking import RestockStation

    draw = RestockStation(optical_backend="mujoco", model=model, episode_seed=42, sku="random")
    replay = RestockStation(optical_backend="mujoco", model=model, episode_seed=42, sku=draw.sku)
    assert draw.episode == replay.episode


def test_standard_bay_intersects_nominal_insert_path(station):
    """Static contact probe at the known obstruction, without stepping through it."""
    import mujoco as mj

    from examples.hei_rebot.restocking.motion import plan

    # Keep the original single-arm obstruction independent of the high-bay reference.
    model, data = station.model, station.data
    data.joint("base_x").qpos[0], data.joint("base_y").qpos[0] = station.initial[:2] - [0.50, 0.23]
    data.joint("lift_joint").qpos[0] = -0.480
    mj.mj_forward(model, data)
    approach = plan(station, "approach", 1, np.zeros(3), "script")[0]
    data.qpos[model.jnt_qposadr[station.arms["left"]]] = approach.points[-1]
    data.joint("base_x").qpos[0] = -0.10
    data.joint("base_y").qpos[0] = station.slot[1] - 0.23
    data.joint("lift_joint").qpos[0] = -0.125
    mj.mj_forward(model, data)
    shelf, elbow = model.geom("shelf_top_2").id, model.body("b_left_link4").id
    assert any(shelf in c.geom and elbow in model.geom_bodyid[c.geom] and c.dist < 0 for c in data.contact)
    station._contacts()
    assert station.fixture_contact_steps == 1
