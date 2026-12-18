import numpy as np
import pytest

from examples.hei_rebot.robot.fit_tracking import fit


def test_identify_tracking_with_inactive_channels():
    names = list(pytest.importorskip("hei_robot_mujoco_zmq_protocol").STATE_NAMES)
    command = np.random.default_rng(7).uniform(-0.5, 0.5, 100)
    measured = np.zeros_like(command)
    for k in range(3, len(command) - 1):
        measured[k + 1] = measured[k] + 0.25 * (command[k - 3] - measured[k])
    rows = [
        dict(names=names, time_s=k * 0.02, target=[u] + [0] * 17, measured=[q] + [0] * 17)
        for k, (u, q) in enumerate(zip(command, measured, strict=True))
    ]
    result = fit(rows, 8)
    assert result[names[0]]["delay_s"] == pytest.approx(0.06)
    assert result[names[0]]["alpha"] == pytest.approx(0.25)
    assert result[names[0]]["holdout_rmse_rad"] < 1e-10
    assert "skipped" in result[names[1]]
    assert names[6] not in result and names[13] not in result
    rows[2]["time_s"] += 0.01
    with pytest.raises(ValueError, match="uniform"):
        fit(rows, 8)


def test_real_log_to_physics_substeps(tmp_path):
    import json

    names = list(pytest.importorskip("hei_robot_mujoco_zmq_protocol").STATE_NAMES)
    from examples.hei_rebot.robot.tracking import ArmTracking, TrackingLog

    path = tmp_path / "motor.jsonl"
    actions = np.random.default_rng(1).uniform(-0.5, 0.5, (100, 18))
    measured = np.zeros_like(actions)
    with TrackingLog(path) as log:
        for k, u in enumerate(actions):
            if k >= 3:
                measured[k] = measured[k - 1] + 0.2 * (actions[k - 3] - measured[k - 1])
            obs = dict(zip(names, measured[k], strict=True), front=np.ones((2, 2, 3)))
            log.record(k * 0.02, dict(zip(names, u, strict=True)), obs)
        with pytest.raises(ValueError):
            log.record(0, {}, obs)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["names"] == names
    result = fit(rows, 5)
    calibration = tmp_path / "fit.json"
    calibration.write_text(json.dumps(result))
    start = dict(right=np.zeros(6), left=np.zeros(6))
    tracker = ArmTracking(calibration, start, 0.002)
    for k in range(len(actions) - 1):
        goals = dict(right=actions[k, :6], left=actions[k, 7:13])
        for _ in range(10):
            tracker.step(goals)
        np.testing.assert_allclose(tracker.position["right"], measured[k + 1, :6], atol=1e-12)
        np.testing.assert_allclose(tracker.position["left"], measured[k + 1, 7:13], atol=1e-12)
    for invalid in ({"skipped": "inactive"}, {"alpha": 1.5}, {"holdout_rmse_rad": 100}, {"delay_s": -1}):
        calibration.write_text(json.dumps({**result, names[0]: {**result[names[0]], **invalid}}))
        with pytest.raises(ValueError, match="right_joint_1"):
            ArmTracking(calibration, start, 0.002)


def test_resample_uses_previous_command_and_interpolates_feedback():
    from examples.hei_rebot.robot.fit_tracking import resample

    rows = [dict(time_s=t, names=["q"], target=[i], measured=[t]) for i, t in enumerate([1, 1.021, 1.039, 1.061])]
    aligned = resample(rows, 0.02)
    assert [row["target"] for row in aligned] == [[0], [0], [2], [2]]
    np.testing.assert_allclose([row["measured"][0] for row in aligned], [1, 1.02, 1.04, 1.06])
    rows[-1]["time_s"] = 1.2
    with pytest.raises(ValueError, match="gap"):
        resample(rows, 0.02)


def test_hei_lift_profile():
    from examples.hei_rebot.robot.driver import lift_path

    for start, end in [(0, -650), (-650, -420)]:
        trajectory = np.array(list(lift_path(start, end, 0.002)))
        assert abs(trajectory[-1, 0] - end) < 1
        assert abs(trajectory[:, 1]).max() <= 18 * 10 / (2 * np.pi) + 1e-8
        np.testing.assert_allclose(np.diff(trajectory[:, 0]) / 0.002, trajectory[1:, 1], atol=1e-8)
        assert trajectory[-1, 1] == 0
    with pytest.raises(ValueError):
        list(lift_path(0, -701, 0.002))
