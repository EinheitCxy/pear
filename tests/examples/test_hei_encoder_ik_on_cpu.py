"""Round-trip both real URDF chains in a translated, yawed operating frame."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("hei_robot_mujoco_physics_scene")
from examples.hei_rebot.robot import arm_fk

CAMERA = np.eye(4)
CAMERA[:3, :3] = Rotation.from_euler("ZX", [47 - 90, -125], degrees=True).as_matrix()
CAMERA[:3, 3] = [2.1, -1.2, 1.22]
MEASURED = [0.45, -1.3, -1.6, 0.6, 0.4, -0.2, -4.5, -0.53, -1.2, -1.7, 0.5, -0.3, 0.3, -1.2]


def pose(side, angles):
    relative, links, pad = arm_fk._chains()[side]
    tcp = arm_fk._pose(CAMERA @ relative, links, pad, angles)
    return tcp[:3, 3], Rotation.from_matrix(tcp[:3, :3])


@pytest.mark.parametrize(("side", "start"), [("right", 0), ("left", 7)])
def test_absolute_and_world_delta_reach_same_pad_pose(side, start):
    seed = MEASURED[start : start + 6]
    xyz, rotation = pose(side, seed)
    target = np.add(seed, [0.04, 0.03, -0.02, -0.06, 0.03, 0.09])
    goal, desired = pose(side, target)
    for request in (
        dict(xyz=goal, quaternion_xyzw=desired.as_quat()),
        dict(dxyz=goal - xyz, rotation_vector_world=(desired * rotation.inv()).as_rotvec()),
    ):
        result = arm_fk.solve_arm(side, MEASURED, CAMERA, **request)
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(result, target, atol=2e-5)


@pytest.mark.parametrize("field", ["xyz", "dxyz", "quaternion_xyzw", "rotation_vector_world"])
def test_missing_component_holds_the_measured_pose(field):
    xyz, rotation = pose("left", MEASURED[7:13])
    offset = np.array([0.003, 0.001, -0.002])
    turn = Rotation.from_rotvec([0.015, -0.01, 0.02])
    request = dict(
        xyz=xyz + offset,
        dxyz=offset,
        quaternion_xyzw=(turn * rotation).as_quat(),
        rotation_vector_world=turn.as_rotvec(),
    )
    result = arm_fk.solve_arm("left", MEASURED, CAMERA, **{field: request[field]})
    actual, rot = pose("left", result)
    moving = field in ("xyz", "dxyz")
    np.testing.assert_allclose(actual, xyz + offset if moving else xyz, atol=1e-6)
    assert (rot * (rotation if moving else turn * rotation).inv()).magnitude() < 1e-5


def test_offline_clear_raises_the_pad_vertically_within_joint_speed_limits():
    from types import SimpleNamespace

    from examples.hei_rebot.navigation.hei import front_calibration
    from examples.hei_rebot.restocking.motion import DOWN, plan
    from examples.hei_rebot.robot import driver

    q = np.array([0.001024055, -3.08357361, -2.32563622, 0.812858848, 0, 0.000540361])
    sim = SimpleNamespace(
        goals={"left": q, "right": np.zeros(6)},
        base_velocity=np.zeros(3),
        height_mm=-250,
        dt=0.002,
        opening={"left": 0.0, "right": 0.0},
    )
    (motion,) = plan(sim, "clear", 1, np.zeros(3), "script")
    assert motion.channel == "arm" and motion.arm == "left" and motion.opening == 0
    velocity = np.diff(motion.points, axis=0, prepend=q[None]) / sim.dt
    assert np.all(abs(velocity) <= driver.arm_velocity_limit_rad_s)
    relative, links, pad = arm_fk._chains()["left"]
    mount = front_calibration([*np.zeros(17), sim.height_mm])[0] @ relative
    xyz = arm_fk._pose(mount, links, pad, q)[:3, 3]
    poses = np.array([arm_fk._pose(mount, links, pad, p) for p in motion.points])
    assert np.max(np.linalg.norm(poses[:, :2, 3] - xyz[:2], axis=1)) < 0.001
    assert np.min(np.diff(poses[:, 2, 3])) >= -1e-6
    assert poses[-1, 2, 3] - xyz[2] == pytest.approx(0.255, abs=0.001)
    assert np.max((Rotation.from_matrix(poses[:, :3, :3]) * DOWN.inv()).magnitude()) < 0.01


def test_joint_limits_and_out_of_reach_targets_are_rejected():
    xyz, rotation = pose("right", MEASURED[:6])
    assert arm_fk.reachable("right", MEASURED, CAMERA, xyz, xyz, rotation)
    far = xyz + [3, 0, 0]
    assert not arm_fk.reachable("right", MEASURED, CAMERA, far, xyz, rotation)
    assert not arm_fk.reachable("right", MEASURED, CAMERA, xyz, far, rotation)
    with pytest.raises(ValueError, match="right.*wrist.*span"):
        arm_fk.solve_arm("right", MEASURED, CAMERA, xyz=far)
    # Left J1 must stay at or below 0.3 rad even though the right J1 can reach 0.55.
    goal, rot = pose("left", [0.55, *MEASURED[8:13]])
    with pytest.raises(ValueError, match="left.*local IK.*mm.*deg.*J1 max") as failed:
        arm_fk.solve_arm("left", MEASURED, CAMERA, xyz=goal, quaternion_xyzw=rot.as_quat())
    # Keep the local solve diagnostic visible in the next student's bounded receipt.
    assert len(str(dict(type="ValueError", message=str(failed.value)))) <= 180
    assert not arm_fk.reachable("left", MEASURED, CAMERA, goal, goal, rot)


@pytest.mark.parametrize(
    "request_args",
    [
        {},
        dict(xyz=[1, 0, 1], dxyz=[0, 0, 0]),
        dict(xyz=[1, 0, 1], rotation_vector_world=[0, 0, 0]),
        dict(quaternion_xyzw=[0, 0, 0, 2]),
        dict(dxyz=[0, 0, np.nan]),
        dict(rotation_vector_world=[0]),
    ],
)
def test_bad_pose_request_is_rejected(request_args):
    with pytest.raises(ValueError):
        arm_fk.solve_arm("left", MEASURED, CAMERA, **request_args)


@pytest.mark.parametrize(
    ("encoders", "camera"),
    [
        (MEASURED, None),
        (MEASURED, np.eye(3)),
        (MEASURED, np.zeros((4, 4))),
        (MEASURED[:7], CAMERA),
        ([np.nan] * 14, CAMERA),
    ],
)
def test_missing_pose_inputs_do_not_reuse_an_old_solution(encoders, camera):
    with pytest.raises(ValueError):
        arm_fk.solve_arm("left", encoders, camera, dxyz=[0, 0, 0])
