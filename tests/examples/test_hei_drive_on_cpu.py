"""Native motor response, isolated from the full store and rendering."""

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")

import mujoco as mj

from examples.hei_rebot.restocking.drive import BaseDrive, add_base_motors
from examples.hei_rebot.restocking.motion import base_path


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

    from examples.hei_rebot.restocking.motion import plan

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
    assert abs(data.qpos[0] + 0.48) <= 0.001


def test_restock_command_cannot_teleport_joints():
    from types import SimpleNamespace

    from examples.hei_rebot.restocking.physics import CartonPhysics

    sim = CartonPhysics.__new__(CartonPhysics)
    sim.data = SimpleNamespace(time=0, qpos=np.zeros(16), qvel=np.ones(16), ctrl=np.zeros(20))
    sim.chassis = BaseDrive.__new__(BaseDrive)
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
