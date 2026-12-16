from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.hei_rebot.backend import Bridge

TARGET = {"query": "cup", "camera": "front", "offset_xyz": [0, 0, 0.1]}


def test_hei_ground_is_readonly():
    arm = Mock(sim=SimpleNamespace(ticks=0))
    arm.ground.return_value = {"found": True}
    bridge = Bridge(arm)
    assert bridge.call("ground", {"query": "cup"}) == {"found": True}
    arm.ground.assert_called_once_with(query="cup", camera="front")
    assert not bridge.ledger.records[0].stateful
    assert bridge.ledger.stateful_calls() == 0


def test_hei_calls_are_recorded_with_measured_ticks():
    arm = Mock(sim=SimpleNamespace(ticks=3))
    bridge = Bridge(arm)

    def move(**kwargs):
        arm.sim.ticks += 7
        return {"status": "execution_failed", "reason": "slip"}

    arm.move_pose.side_effect = move
    args = {"target": TARGET, "arm": "left"}
    result = bridge.call("move_pose", args)
    arm.move_pose.assert_called_once_with(**args, xyz=None, quaternion_xyzw=None, gripper="hold")
    (record,) = bridge.ledger.records
    assert result == record.summary == {"status": "execution_failed", "reason": "slip"}
    assert record.stateful and record.ok and record.tool == "move_pose" and record.env_steps == 7


@pytest.mark.parametrize(
    "name,args,defaults",
    [
        ("move_pose", {"arm": "right", "xyz": [0, 0, 0.1]}, dict(target=None, quaternion_xyzw=None, gripper="hold")),
        ("move_delta", {"arm": "right", "dxyz": [0, 0, 0.1]}, dict(rotation_vector_world=None, gripper="hold")),
        ("move_delta", {"arm": "left", "rotation_vector_world": [0, 0, 1], "gripper": 0.5}, dict(dxyz=None)),
        ("set_gripper", {"arm": "left", "gripper": -1}, dict(steps=55)),
        ("set_gripper", {"arm": "right", "gripper": 1, "steps": 90}, {}),
        ("finish", {"status": "success", "summary": "done"}, {}),
        ("finish", {"status": "stuck", "summary": "unreachable"}, {}),
    ],
)
def test_hei_motion_dispatch(name, args, defaults):
    arm = Mock(sim=SimpleNamespace(ticks=0))
    method = getattr(arm, name)
    method.return_value = {"status": "completed"}
    assert Bridge(arm).call(name, args) == method.return_value
    method.assert_called_once_with(**args, **defaults)


@pytest.mark.parametrize(
    "name,args",
    [
        ("finish", {}),
        ("read_file", {}),
        ("move_pose", {"xyz": [0, 0, 1]}),
        ("pick", {"side": "left", "xy": [1, 2]}),
        ("place", {"side": "right", "xy": [1, 2]}),
        ("ground", {"query": "cup", "camera": "wrist"}),
        ("move_pose", {"arm": "left", "xyz": [1, 2, 3], "target": TARGET}),
        ("move_pose", {"arm": "left", "target": {**TARGET, "extra": True}}),
        ("move_pose", {"arm": "left", "target": {**TARGET, "offset_xyz": [1, 2]}}),
        ("move_pose", {"arm": "left", "quaternion_xyzw": [0, 0, 1]}),
        ("set_gripper", {"arm": "right", "gripper": True}),
        ("set_gripper", {"arm": "both", "gripper": 0}),
        ("set_gripper", {"arm": "right", "gripper": 1.1}),
        ("set_gripper", {"arm": "right", "gripper": 0, "steps": 0}),
        ("set_gripper", {"arm": "right", "gripper": 0, "steps": 91}),
        ("move_delta", {"arm": "left", "dxyz": [0, 0, float("nan")]}),
        ("move_delta", {"arm": "left", "dxyz": [0, 0]}),
        ("finish", {"status": "unknown", "summary": "unknown"}),
    ],
)
def test_hei_invalid_calls_do_not_move_arm(name, args):
    arm = Mock(sim=SimpleNamespace(ticks=0))
    bridge = Bridge(arm)
    with pytest.raises(ValueError):
        bridge.call(name, args)
    assert not arm.method_calls
    assert bridge.ledger.records[0].error


@pytest.mark.parametrize("error", [ValueError("invalid position"), OSError("device lost")])
def test_hei_handler_errors_propagate(error):
    arm = Mock(sim=SimpleNamespace(ticks=0))
    arm.move_pose.side_effect = error
    bridge = Bridge(arm)
    with pytest.raises(type(error)) as caught:
        bridge.call("move_pose", {"xyz": [0, 0, 1], "arm": "left"})
    assert caught.value is error
    assert not bridge.ledger.records[0].ok
