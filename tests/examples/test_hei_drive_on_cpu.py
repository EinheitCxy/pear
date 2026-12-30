"""Native motor response, isolated from the full store and rendering."""

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")

import mujoco as mj

from examples.hei_rebot.restocking.drive import BaseDrive, JointDrive, add_base_motors
from examples.hei_rebot.restocking.motion import base_path


@pytest.fixture(scope="module")
def drive_bench():
    """HEI URDF and native servos, with a remote fixture and no store assets."""
    from examples.hei_rebot.sim import PREFIX, URDF, configure_solver, couple, physics, robot_spec

    spec = robot_spec(URDF, "sparse")
    base = spec.body("base_footprint")
    base.add_joint(name="base_x", type=mj.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
    base.add_joint(name="base_y", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0])
    base.add_joint(name="base_yaw", type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
    add_base_motors(spec)
    fixture = spec.worldbody.add_body(name="retail_fixture", pos=[3, 0, 0])
    for name, z in (("shelf_top_1", 0.5), ("stock_floor", 0)):
        fixture.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, pos=[0, 0, z], size=[0.1, 0.1, 0.01])
    spec.body("hei_object_cube_red").name = "hei_object_stock_Coke375_0"
    spec.joint("hei_object_cube_red_free").name = "hei_object_stock_Coke375_0_free"
    couple(spec, PREFIX.values())
    configure_solver(spec)
    model = spec.compile()
    physics._apply_physics_contact_masks(model)
    for name in ("shelf_top_1", "stock_floor"):
        model.geom(name).contype[0] = 1
    for i in range(1, model.nbody):
        if not model.body(i).name.startswith("hei_object_"):
            model.body_gravcomp[i] = 1
    return model


def test_shared_restock_model_preserves_first_drive(drive_bench):
    from examples.hei_rebot.restocking import RestockStation
    from examples.hei_rebot.robot.gripper import Drive

    first = RestockStation(model=drive_bench, episode_seed=0, optical_backend="mujoco")
    second = RestockStation(model=drive_bench, episode_seed=0, optical_backend="mujoco", drive=Drive(current_raw=50))
    for sim in (first, second):
        sim.opening["left"] = 1.0
        sim._step()
        assert sim.chassis.model is sim.model
        assert sim.data.actuator_force[sim.grip_act[0]] == pytest.approx(sim.drive.pad_force(sim.drive.current_limit))
        sim.close()


def test_bus_reconstructs_arm_and_lift_before_native_servos(drive_bench):
    from examples.hei_rebot.restocking import RestockStation
    from examples.hei_rebot.robot import driver

    sim = RestockStation(model=drive_bench, episode_seed=0, optical_backend="mujoco", features=("bus",))
    start = sim.goals["left"].copy()
    goal = start.copy()
    goal[5] = 3.10
    sim._drive("left", goal, "hold", 1)
    sim.set_gripper("left", -1)
    lift_start = sim.ticks
    sim.set_lift(-60)
    host, received, servo, measured = np.asarray(sim.drive_trace).transpose(1, 0, 2)
    assert len(host) == len(sim.bus.history) == len(sim.lift_motor_rad_s) == sim.ticks
    assert host[lift_start, -1] == -0.06 and received[lift_start, -1] == 0
    assert abs(measured[-1, -1] + 0.06) < 0.001
    assert measured[-1, 5] == pytest.approx(goal[5], abs=0.001)
    assert np.max(abs(received[:, 5] - servo[:, 5])) > 0.01
    np.testing.assert_allclose(servo[:, :6], np.asarray(sim.controls)[:, :6])
    np.testing.assert_allclose(servo[:, -1], np.asarray(sim.controls)[:, -1])
    np.testing.assert_allclose(servo[:, 6:12], np.asarray(sim.right_controls)[:, :6])
    v = np.diff(servo[:, 5], prepend=start[5]) / sim.dt
    assert abs(v).max() <= driver.arm_velocity_limit_rad_s[5] + 1e-8
    assert abs(np.diff(v, prepend=0)).max() / sim.dt <= driver.arm_acc[5] + 1e-8
    # These bounds are for this unloaded bench, not a clamp on collision response.
    wrist_speed = np.diff(measured[:, 5], prepend=start[5]) / sim.dt
    assert abs(np.diff(wrist_speed, prepend=0)).max() / sim.dt <= driver.arm_acc[5]
    lift_velocity = np.diff(servo[:, -1], prepend=0) / sim.dt
    speed_limit = driver.lift_max_speed_rad_s * abs(driver.lift_mm_per_rad) / 1000
    assert abs(lift_velocity).max() == pytest.approx(speed_limit)
    assert abs(np.diff(measured[:, -1])).max() / sim.dt <= speed_limit
    arrivals = np.flatnonzero(np.diff(sim.bus.history, prepend=-1))
    elapsed = np.diff(arrivals, prepend=0) * sim.dt
    shaft_speed = np.asarray(sim.lift_motor_rad_s)
    assert abs(np.diff(shaft_speed[arrivals], prepend=0) / elapsed).max() <= driver.lift_max_accel_rad_s2 + 1e-8
    assert set(np.flatnonzero(np.diff(shaft_speed, prepend=0))) <= set(arrivals)
    assert not sim.data.xfrc_applied.any() and not sim.data.qfrc_applied.any()
    sim.close()


def test_delivered_step_brakes_at_held_joint_goal_while_wheels_stop(drive_bench):
    from examples.hei_rebot.restocking import RestockStation
    from examples.hei_rebot.robot import driver

    sim = RestockStation(model=drive_bench, episode_seed=0, optical_backend="mujoco", features=("bus", "wheels"))
    sim.chassis.body_commands = True
    sim.base_velocity[:] = [0.2, 0.19, 0.01]
    sim.goals["right"][5] = -0.5
    for _ in range(100):
        sim._step()
    sim.base_velocity[:] = 0
    for _ in range(500):
        sim._step()
    assert len(sim.drive_trace) == len(sim.wheel_trace) == sim.ticks
    profile = np.asarray(sim.drive_trace)[:, 2, 11]
    assert min(profile) >= -0.5 - 1e-9 and profile[-1] == pytest.approx(-0.5, abs=1e-5)
    targets = np.asarray(sim.wheel_trace)[:, 0]
    arrivals = np.flatnonzero(np.diff(sim.bus.history, prepend=-1))
    elapsed = np.diff(arrivals, prepend=0) * sim.dt
    changes = np.diff(targets[arrivals], axis=0, prepend=[np.zeros(4)])
    assert np.max(abs(changes) / elapsed[:, None]) <= driver.chassis_max_wheel_accel_rad_s2 + 1e-8
    assert np.any(targets[100]) and not np.any(targets[-1])
    np.testing.assert_allclose(sim.chassis.wheels.speed, 0, atol=1e-4)
    sim.close()


@pytest.mark.parametrize("wall", [False, True])
def test_base_traction_and_wall(wall):
    spec = mj.MjSpec.from_string("""
    <mujoco>
      <option timestep="0.002" integrator="implicitfast"/>
      <worldbody>
        <body>
          <joint name="base_x" type="slide" axis="1 0 0"/>
          <joint name="base_y" type="slide" axis="0 1 0"/>
          <joint name="base_yaw" type="hinge" axis="0 0 1"/>
          <geom type="box" size=".1 .1 .1" mass="13.63"/>
        </body>
      </worldbody>
    </mujoco>
    """)
    if wall:
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, pos=[0.22, 0, 0], size=[0.02, 0.5, 0.5])
    add_base_motors(spec)
    model = spec.compile()
    data = mj.MjData(model)
    motor = BaseDrive(model)
    dt = model.opt.timestep
    from examples.hei_rebot.robot import driver

    wheels = np.zeros(4)
    for delta in (0.25, -0.05):
        start = data.qpos.copy()
        previous = start
        path = base_path(start, np.array([delta, 0, 0]), dt)
        for point in path:
            motor.command(data, point, (point - previous) / dt)
            ctrl = data.ctrl.copy()
            motor.command(data, point, (point - previous) / dt)
            np.testing.assert_array_equal(data.ctrl, ctrl)
            current = driver.wheel_speeds(data.qpos, np.array([data.qpos + data.ctrl * dt]), dt)[0]
            assert max(abs(current - wheels)) <= driver.chassis_max_wheel_accel_rad_s2 * dt + 1e-9
            wheels = current
            previous = point
            mj.mj_step(model, data)
            assert abs(data.actuator_force[0]) <= model.actuator_forcerange[0, 1]
            if wall:
                assert data.qpos[0] < 0.105
        if wall and delta > 0:
            assert data.ncon and 0.099 < data.qpos[0] < 0.101
        else:
            assert data.qpos[0] == pytest.approx(start[0] + delta, abs=0.001)
    assert not data.xfrc_applied.any() and not data.qfrc_applied.any()


@pytest.mark.parametrize("sign", [-1, 1])
def test_lift_reverses_after_pushing_against_a_shelf(sign):
    # The physical stop is 40 mm from home in the commanded direction.
    model = mj.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep="0.002" integrator="implicitfast" gravity="0 0 0"/>
      <worldbody>
        <geom type="box" pos="0 0 {-0.35 + sign * 0.06}" size=".1 .1 .01"/>
        <body>
          <joint name="lift_joint" type="slide" axis="0 0 1"/>
          <geom type="box" size=".01 .01 .01" mass="6"/>
        </body>
      </worldbody>
      <actuator><position name="hei_physics_lift_joint" joint="lift_joint" kp="1200"
                          forcerange="-1500 1500"/></actuator>
    </mujoco>
    """)
    data = mj.MjData(model)
    data.qpos[0] = -0.35
    packet = np.zeros(13)
    packet[-1] = data.qpos[0]
    drive = JointDrive(packet, model.opt.timestep)
    drive.configure_lift(model)
    sent = 0
    for tick in range(11500):
        packet[-1] = -0.35 + (sign * 0.08 if tick < 8000 else 0)
        elapsed = None
        if tick * 30 // 500 > sent:
            sent += 1
            elapsed = 1 / 30
        drive.step(packet, 30, data.qpos[0] * 1000, elapsed, 1.0)
        data.ctrl[0] = drive.reference[-1]
        mj.mj_step(model, data)
        if tick == 7999:
            assert data.ncon > 0 and sign * data.actuator_force[0] > 0
            assert data.qpos[0] == pytest.approx(-0.35 + sign * 0.04, abs=0.002)
        if tick == 8999:
            assert data.ncon == 0
    assert data.qpos[0] == pytest.approx(-0.35, abs=0.001)


def test_static_fixture_clearance_matches_dense_overlaps():
    from examples.hei_rebot.restocking.physics import FixtureBounds

    rng = np.random.default_rng(9)
    fixtures = rng.uniform(-4, 4, (512, 3))
    sizes = rng.uniform(0.002, 0.1, fixtures.shape)
    bounds = FixtureBounds(fixtures, sizes)
    half = rng.uniform(0.002, 0.1, (32, 3))
    for delta in (0, 0.0001, 0.03, 0.08, 10, 100):
        points = fixtures[:32] + delta
        brute = (abs(points[:, None] - fixtures) - half[:, None] - sizes).max(axis=2).min()
        assert bounds.minimum(points, half) == pytest.approx(brute)


def test_ready_lift_settles_under_position_servo():
    from types import SimpleNamespace

    from examples.hei_rebot.restocking.motion import LIFT, plan
    from examples.hei_rebot.robot import driver

    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.002" integrator="implicitfast" gravity="0 0 0"/>
      <worldbody>
        <body>
          <joint name="lift" type="slide"/>
          <geom size=".01" mass="8"/>
        </body>
      </worldbody>
      <actuator><position joint="lift" kp="1200" kv="80"/></actuator>
    </mujoco>
    """)
    data = mj.MjData(model)
    sim = SimpleNamespace(dt=model.opt.timestep, height_mm=0, opening={"left": 0})
    for motion in plan(sim, "ready", 1.0, [0, 0, 0], "script"):
        for point in motion.points:
            if motion.channel == "lift":
                data.ctrl[0] = point[0]
            mj.mj_step(model, data)
    assert abs(data.ctrl[0] - LIFT["ready"]) * 1000 < driver.lift_position_tolerance_mm
    assert abs(data.qpos[0] - LIFT["ready"]) <= 0.001


@pytest.mark.parametrize("body_commands", [False, True])
def test_restock_command_cannot_teleport_joints(body_commands):
    from types import SimpleNamespace

    from examples.hei_rebot.restocking.physics import CartonPhysics

    sim = CartonPhysics.__new__(CartonPhysics)
    sim.data = SimpleNamespace(time=0, qpos=np.zeros(16), qvel=np.ones(16), ctrl=np.zeros(20))
    sim.chassis = BaseDrive.__new__(BaseDrive)
    sim.chassis.body_commands = body_commands
    sim.chassis.dt = 0.002
    sim.chassis.time = None
    sim.chassis.pending = np.zeros(3)
    sim.chassis.positions = np.arange(3)
    sim.chassis.motors = np.arange(17, 20)
    sim.base_goal = np.array([1.0, 0.0, 1.0])
    sim.base_velocity = np.zeros(3)
    sim.height_mm = -100
    sim.arm_act = list(range(7))
    sim.right_act = list(range(7, 15))
    sim.goals = {"left": np.ones(6), "right": -np.ones(6)}
    sim._apply_pose()
    np.testing.assert_array_equal(sim.data.qpos, np.zeros(16))
    np.testing.assert_array_equal(sim.data.qvel, np.ones(16))
    np.testing.assert_array_equal(sim.data.ctrl[:6], sim.goals["left"])
    assert sim.data.ctrl[6] == -0.1
    np.testing.assert_array_equal(sim.data.ctrl[7:13], sim.goals["right"])
    from examples.hei_rebot.robot import driver

    if body_commands:
        # A pose error alone cannot command wheels in the sensor experiment.
        np.testing.assert_array_equal(sim.data.ctrl[17:], np.zeros(3))
        sim.base_velocity[:] = [0.1, 0, 0.1]
        sim._apply_pose()
        np.testing.assert_array_equal(sim.data.qpos, np.zeros(16))
        np.testing.assert_array_equal(sim.data.qvel, np.ones(16))
    assert sim.data.ctrl[17] > 0 and sim.data.ctrl[19] > 0
    assert driver.peak_wheel_speed(sim.data.ctrl[17:]) == pytest.approx(8 * sim.chassis.dt)


def test_store_camera_preserves_edge_and_restores_groups_on_render_error():
    from types import SimpleNamespace

    from examples.hei_rebot.sim import Station

    model = mj.MjModel.from_xml_string("""
    <mujoco>
      <asset><mesh name="pack" vertex="-.1 -.1 0  .1 -.1 0  0 .1 0  0 0 .1"/></asset>
      <worldbody>
        <camera name="front" fovy="90"/>
        <geom group="2" type="mesh" mesh="pack" pos="1.35 0 -1"/>
        <geom group="2" type="mesh" mesh="pack" pos="3 0 -1"/>
      </worldbody>
    </mujoco>
    """)
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    def update_scene(data, *, camera, scene_option):
        assert camera == "front" and not scene_option.geomgroup[5]
        assert model.geom_group.tolist() == [2, 5]
        raise RuntimeError("renderer stopped")

    sim = SimpleNamespace(model=model, data=data, renderer=SimpleNamespace(update_scene=update_scene))
    with pytest.raises(RuntimeError, match="renderer stopped"):
        Station._update_store_camera(sim, "front")
    assert model.geom_group.tolist() == [2, 2]


def test_contact_evidence_handles_order_duplicates_and_inactive_pairs():
    from types import SimpleNamespace

    from examples.hei_rebot.restocking.physics import CartonPhysics

    sim = CartonPhysics.__new__(CartonPhysics)
    sim.model = SimpleNamespace(geom_bodyid=np.array([0, 1, 2, 3, 4, 5, 5, 6, 7]))
    sim.fixture_body, sim.shelf, sim.floor, sim.obj = 5, 5, 6, 6
    sim.pads = {"left": [1, 2], "right": [3, 4]}
    sim.other_pad_steps = sim.fixture_contact_steps = 0
    sim.data = SimpleNamespace(
        contact=SimpleNamespace(
            geom=np.array([[1, 7], [7, 1], [7, 2], [3, 7], [5, 7], [6, 7], [4, 5], [0, 5]]),
            efc_address=np.array([0, 1, 2, 3, 4, -1, 5, 6]),
        )
    )
    sim._contacts()
    assert (sim.pad_count, sim.right_pad_count) == (2, 1)
    assert sim.supported and not sim.in_carton
    assert sim.other_pad_contact and sim.fixture_contact_steps == 1
    sim.data.contact.efc_address[6] = -1
    sim._contacts()
    assert not sim.other_pad_contact and sim.fixture_contact_steps == 1
    sim.data.contact.efc_address[:] = -1
    sim._contacts()
    assert not (sim.supported or sim.in_carton or sim.pad_count or sim.right_pad_count)
    # A closed gripper can touch itself without striking an unrelated object.
    sim.data.contact.geom[:2] = [[1, 2], [4, 3]]
    sim.data.contact.efc_address[:2] = [0, 1]
    sim._contacts()
    assert not sim.other_pad_contact
    sim.data.contact.geom[0] = [1, 4]
    sim._contacts()
    assert sim.other_pad_contact


def test_preflight_rejects_arm_self_collision_before_motor_bus(drive_bench):
    from examples.hei_rebot.restocking import RestockStation

    sim = RestockStation(model=drive_bench, episode_seed=0, optical_backend="mujoco", features=("bus",))
    try:
        sim.start_decisions()
        before = sim.data.qpos.copy()
        goal = np.array([-0.46, -1.25, -0.02, 1.5, -0.16, 2.73])
        reply = sim._drive("left", goal, "hold", 1)
        assert reply["status"] == "execution_failed" and reply["reason"].startswith("self_collision")
        assert sim.ticks == reply["executed_steps"] == 0
        np.testing.assert_array_equal(before, sim.data.qpos)
        assert not sim.bus.history and not sim.failure
        assert sim.set_lift(-10)["status"] == "moved"
    finally:
        sim.close()
