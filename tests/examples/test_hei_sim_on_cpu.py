import pytest

pytest.importorskip("hei_robot_mujoco_physics_scene")
from examples.hei_rebot.sim import Station


@pytest.mark.parametrize("side,index", [("left", 13), ("right", 6)])
def test_position_force_stroke_and_speed(side, index):
    sim = Station(side)
    assert sim.state()["measured"][index] == pytest.approx(-4.5)
    sim.set_gripper(side, 1, steps=12)
    left, right = [sim.data.joint(name) for name in sim.fingers[side]]
    assert left.qpos[0] == pytest.approx(-right.qpos[0], abs=1e-6)
    assert left.qvel[0] == pytest.approx(-0.08, abs=1e-5)
    sim.set_gripper(side, 1, steps=22)
    assert sim.state()["measured"][index] == pytest.approx(0, abs=1e-4)
    sim.set_gripper(side, -1, steps=36)
    assert sim._measured_opening(side) == pytest.approx(0.036, abs=1e-6)
    sim.close()


def test_supplied_model_at_rest():
    from examples.hei_rebot.sim import tabletop_model

    model = tabletop_model()
    sim = Station("right", model=model)
    assert not hasattr(sim, "obj") and not hasattr(sim, "dest")
    assert sim.state()["measured"] == pytest.approx([0, -0.6, -0.6, 0.6, 0, 0, 0] * 2 + [0] * 4, abs=1e-6)
    sim.set_gripper("right", -1, steps=4)
    assert not sim.events and sim.ticks == 4
    assert sim.data.joint("lift_joint").qpos[0] == 0
    assert sim.data.joint("a_right_joint2").qpos[0] == -0.6
    sim.close()


def test_supplied_model_isolates_rack_force_and_inertia_between_stations():
    from examples.hei_rebot.robot.gripper import RADIUS, Drive
    from examples.hei_rebot.sim import tabletop_model

    model = tabletop_model()
    first = Station("left", model=model)
    second = Station("left", model=model, drive=Drive(current_raw=50, output_inertia_kg_m2=0.0008))
    for sim in (first, second):
        sim.opening["left"] = 1.0
        sim._step()
        name = sim.fingers["left"][0]
        joint = sim.model.joint(name)
        actuator = sim.data.actuator("hei_physics_" + name)
        assert actuator.force[0] == pytest.approx(sim.drive.pad_force(sim.drive.current_limit))
        assert sim.model.dof_armature[joint.dofadr][0] == pytest.approx(
            sim.drive.output_inertia_kg_m2 / (2 * RADIUS**2)
        )
        sim.close()
    assert model.actuator("hei_physics_" + name).forcerange[1] == 18


def test_rate_limited_fingers_and_kinematic_tracking():
    sim = Station("left")
    sim.set_gripper("left", 1, steps=1)
    assert sim.drive.pad_force(sim.current["left"]) > 0
    sim.move_delta("left", [0, 0, 0.01])
    assert sim.state()["measured"][7:13] == pytest.approx(sim.goals["left"], abs=1e-12)
    sim.close()


def test_default_gripper_no_anchor_or_external_force():
    sim = Station("left")
    with pytest.raises(TypeError):
        Station("left", assist=True)
    sim.move_pose("left", [0.60, 0.28, 0.905])
    sim.move_delta("left", [0, 0, -0.084])
    sim.set_gripper("left", 1, steps=55)
    assert sim.model.neq == 2
    sim.data.qfrc_applied[-1] = 1
    with pytest.raises(RuntimeError, match="External force"):
        sim._step()
    assert not sim.data.xfrc_applied.any()
    sim.close()


def test_tracking_applied_only_once_per_step(tmp_path):
    import json

    from examples.hei_rebot.sim import STATE_NAMES

    path = tmp_path / "fit.json"
    path.write_text(
        json.dumps(
            {
                STATE_NAMES[i]: dict(dt_s=0.002, delay_s=0, alpha=0.5, holdout_rmse_rad=0.001, direct_rmse_rad=0.01)
                for i in (*range(6), *range(7, 13))
            }
        )
    )
    sim = Station("left", tracking_path=path)
    start = sim.state()["measured"][7]
    sim.goals["left"][0] += 0.01
    sim._step()
    sim._apply_pose()
    assert sim.state()["measured"][7] == pytest.approx(start + 0.005)
    assert sim.state()["target"][7] == pytest.approx(start + 0.01)
    sim.close()
