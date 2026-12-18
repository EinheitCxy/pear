import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.hei_rebot.stt import Segment, load_segments, save_segments

ORIGIN = [0, 0, 0, 0, 0, 0, 1]
HALF = np.sqrt(0.5)
BASE = dict(times=[0, 1], poses=[ORIGIN, ORIGIN], anchor=ORIGIN, gripper=[1, 0])
OPTIONS = dict(live_anchor=ORIGIN, start=ORIGIN, offset_xyz=[0, 0, 0], speed_scale=1, dt=0.01)


def test_rigid_transfer_and_correction_in_live_frame():
    # Demo frame Rx(90), live frame Rz(90), wrist Rx(90) Ry(90) in the original world.
    demo = [0.3, 0, 0.5, HALF, 0, 0, HALF]
    live = [0.6, 0.2, 0.4, 0, 0, HALF, HALF]
    wrist = [0.3, 0, 0.6, 0.5, 0.5, 0.5, 0.5]
    start = [0.6, 0.203, 0.4, 0, 0, HALF, HALF]
    result = Segment([0, 1], [demo, wrist], demo, [1, 1]).adapt(
        live_anchor=live, start=start, offset_xyz=[0.003, 0, 0], speed_scale=1, dt=0.01
    )
    np.testing.assert_allclose(result.poses[[0, -1], :3], [[0.6, 0.203, 0.4], [0.5, 0.203, 0.4]])
    assert len(result.times) == 101
    # Rz(90) Ry(90) maps x to -z and z to y.
    np.testing.assert_allclose(
        Rotation.from_quat(result.poses[-1, 3:]).as_matrix(), [[0, -1, 0], [0, 0, 1], [-1, 0, 0]], atol=1e-12
    )


def test_connector_joins_measured_pose_and_delays_gripper_events():
    start = [-0.018, 0, 0, 0, 0, -HALF, HALF]
    result = Segment(**BASE).adapt(**(OPTIONS | dict(start=start)))
    np.testing.assert_allclose(result.poses[0], start)
    np.testing.assert_allclose(result.poses[-101], ORIGIN, atol=1e-12)
    rotations = Rotation.from_quat(result.poses[:, 3:])
    assert np.max((rotations[1:] * rotations[:-1].inv()).magnitude()) <= 0.009 + 1e-12
    assert np.max(np.linalg.norm(np.diff(result.poses[:, :3], axis=0), axis=1)) <= 0.0018 + 1e-12
    assert np.all(result.gripper[:-1] == 1)
    assert result.gripper[-1] == 0


def test_irregular_times_keep_linear_position_short_arc_and_discrete_events():
    # Use opposite quaternion sign to ensure the wrist takes the shortest arc.
    turn = [0.01, 0, 0, 0, 0, -HALF, -HALF]
    end = [0.01, 0.01, 0, 0, 0, -HALF, -HALF]
    ref = Segment([0, 0.05, 0.124], [ORIGIN, turn, end], ORIGIN, [1, 0, 0.8])
    result = ref.adapt(**(OPTIONS | dict(speed_scale=0.5)))
    np.testing.assert_allclose(result.times, np.arange(26) * 0.01)
    assert result.poses[5, 0] == pytest.approx(0.005)
    assert Rotation.from_quat(result.poses[5, 3:]).magnitude() == pytest.approx(np.pi / 4)
    np.testing.assert_allclose(result.poses[-1, :3], end[:3])
    np.testing.assert_array_equal(result.gripper, [1] * 10 + [0] * 15 + [0.8])


def test_gripper_edges_must_remain_distinct():
    ref = Segment([0, 0.001, 0.002], [ORIGIN] * 3, ORIGIN, [1, 0, 1])
    with pytest.raises(ValueError, match="gripper"):
        ref.adapt(**OPTIONS)


@pytest.mark.parametrize(
    "change",
    [
        dict(times=[1, 2]),
        dict(times=[0, 0]),
        dict(times=[0, np.nan]),
        dict(times=[0]),
        dict(poses=[ORIGIN]),
        dict(poses=[ORIGIN, [0] * 7]),
        dict(poses=[ORIGIN, ["1", *ORIGIN[1:]]]),
        dict(anchor=[0] * 6),
        dict(anchor=[np.inf, *ORIGIN[1:]]),
        dict(gripper=[0, 1.1]),
        dict(gripper=[0, np.nan]),
    ],
)
def test_reject_invalid_reference(change):
    with pytest.raises(ValueError):
        Segment(**(BASE | change))


@pytest.mark.parametrize(
    "change",
    [
        dict(dt=0),
        dict(dt=0.000001),
        dict(speed_scale=1.21),
        dict(speed_scale=0.49),
        dict(speed_scale=np.nan),
        dict(live_anchor=[0] * 7),
        dict(start=[0] * 4),
        dict(offset_xyz=[0, 0, 0.031]),
        dict(offset_xyz=[0, np.inf, 0]),
    ],
)
def test_bad_adaptation_is_refused(change):
    with pytest.raises(ValueError):
        Segment(**BASE).adapt(**(OPTIONS | change))


def test_robot_reference_roundtrip_and_channel_boundary(tmp_path):
    path = tmp_path / "segments.json"
    original = Segment(**BASE)
    save_segments(path, {"close": original})
    result = load_segments(path)["close"]
    for key in BASE:
        np.testing.assert_array_equal(getattr(result, key), getattr(original, key))
    with pytest.raises(FileExistsError):
        save_segments(path, {"close": original})
    payload = json.loads(path.read_text())
    payload["segments"]["close"]["object_qpos"] = ORIGIN
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_segments(path)
    del payload["segments"]["close"]["object_qpos"]
    payload["frame"] = "right_tcp"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_segments(path)
