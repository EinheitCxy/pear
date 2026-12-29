"""CPU checks for the opt-in wheel drive, independent of the store assets."""

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")

import mujoco as mj

from examples.hei_rebot.restocking.drive import BaseDrive, add_base_motors
from examples.hei_rebot.robot import driver


def make_drive(wall=False):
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
    drive = BaseDrive(model)
    assert drive.wheels is None
    drive.enable_wheels()
    return drive, mj.MjData(model)


def test_bus_limits_each_wheel_at_delivery_then_holds_the_targets():
    from examples.hei_rebot.restocking.wheels import ROLLING

    drive, data = make_drive()
    drive.body_commands = True
    body = np.array([0.20, 0.19, 0.01])
    targets = np.zeros(4)
    for elapsed, velocity in [(0.034, body), (0.028, body), (0.038, -body), (0.034, np.zeros(3))]:
        limit = driver.chassis_max_wheel_accel_rad_s2 * elapsed
        targets += np.clip(ROLLING @ velocity - targets, -limit, limit)
        drive.deliver_wheels(data, data.qpos, velocity, elapsed)
        for _ in range(12):
            drive.command(data, data.qpos, velocity)
            drive.apply_wheels(data)
            np.testing.assert_allclose(drive.wheels.target, targets, atol=1e-12)
            mj.mj_step(drive.model, data)
    assert np.any(drive.wheels.speed != targets)


@pytest.mark.parametrize("velocity", [[0.18, -0.06, 0.1], [0, 0.2, 0], [0, 0, -0.3]])
def test_rotated_drive_uses_delayed_command(velocity):
    drive, data = make_drive()
    data.qpos[2] = 1.2
    for _ in range(500):
        drive.command(data, data.qpos, np.zeros(3))
        data.ctrl[:] = velocity
        expected = driver.wheel_speeds(data.qpos, np.array([data.qpos + data.ctrl * drive.dt]), drive.dt)[0]
        drive.apply_wheels(data)
        np.testing.assert_allclose(drive.wheels.target, expected, atol=1e-10)
        mj.mj_step(drive.model, data)
        np.testing.assert_allclose(data.actuator_force, data.ctrl)
    np.testing.assert_allclose(data.qvel, velocity, atol=0.002)
    assert not data.xfrc_applied.any() and not data.qfrc_applied.any()


def test_blocked_chassis_spins_and_saturates_traction():
    drive, data = make_drive(wall=True)
    wheels = drive.wheels
    for _ in range(600):
        drive.command(data, np.array([1.0, 0, 0]), np.zeros(3))
        before = wheels.speed.copy()
        drive.apply_wheels(data)
        np.testing.assert_allclose(
            (wheels.speed - before) * wheels.inertia / drive.dt, wheels.torque - wheels.traction, atol=1e-12
        )
        mj.mj_step(drive.model, data)
        assert max(abs(wheels.torque)) <= wheels.torque_limit
        assert max(abs(wheels.traction)) <= wheels.traction_limit
    assert data.ncon and 0.099 < data.qpos[0] < 0.101
    assert min(abs(wheels.slip)) > 1.5
    np.testing.assert_allclose(abs(wheels.traction), wheels.traction_limit)
    np.testing.assert_allclose(data.actuator_force, [4 * 9 * wheels.traction_limit, 0, 0], atol=1e-8)
