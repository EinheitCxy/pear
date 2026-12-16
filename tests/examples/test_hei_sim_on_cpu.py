import pytest

pytest.importorskip("hei_robot_mujoco_physics_scene")
from examples.hei_rebot.sim import Station


@pytest.mark.parametrize("side,sign", [("left", 1), ("right", -1)])
def test_physical_transfer(side, sign):
    sim = Station(side)
    assert len(sim.state()["measured"]) == 18
    assert sim.move_pose(side, [0.60, sign * 0.28, 0.905])["status"] == "completed"
    sim.move_delta(side, [0, 0, -0.084])
    sim.set_gripper(side, 1, steps=55)
    sim.move_delta(side, [0, 0, 0.084])
    sim.move_pose(side, [0.60, sign * 0.16, 0.905])
    sim.move_delta(side, [0, 0, -0.082])
    sim.set_gripper(side, -1)
    sim.move_delta(side, [0, 0, 0.082])
    sim.set_gripper(side, -1, steps=50)
    assert sim.success, sim.events
    assert sim.state()["target"][-4:] == [0, 0, 0, sim.height_mm]
    sim.close()


def test_supplied_model_at_rest():
    from examples.hei_rebot.sim import URDF, physics

    model = physics.build_physics_mujoco_model(URDF)
    sim = Station("right", model=model)
    assert not hasattr(sim, "obj") and not hasattr(sim, "dest")
    assert sim.state()["measured"] == pytest.approx([0, -0.6, -0.6, 0.6, 0, 0, 0] * 2 + [0] * 4, abs=1e-6)
    sim.set_gripper("right", -1, steps=4)
    assert not sim.events and sim.ticks == 4
    assert sim.data.joint("lift_joint").qpos[0] == 0
    assert sim.data.joint("a_right_joint2").qpos[0] == -0.6
    sim.close()


def test_rate_limited_fingers_and_kinematic_tracking():
    sim = Station("left")
    sim.set_gripper("left", 1, steps=22)
    left, right = sim.fingers["left"]
    command = sim.data.actuator("hei_physics_" + left).ctrl[0]
    assert command == pytest.approx(0.05 - 0.04 * 0.44)
    assert sim.data.actuator("hei_physics_" + right).ctrl[0] == -command
    sim.move_delta("left", [0, 0, 0.01])
    assert sim.state()["measured"][7:13] == pytest.approx(sim.goals["left"], abs=1e-12)
    sim.close()
