"""Measured history is limited to the requested motion and public robot channels."""

import json

import numpy as np
import pytest

from examples.hei_rebot.restocking.history import TrajectoryHistory


def _event(receipt_id, start, end, stage="move_arm", arm="left"):
    return dict(
        receipt_id=receipt_id,
        stage=stage,
        arm=arm,
        start=start,
        end=end,
        executed_steps=end - start,
        measurements={"object_xyz": [1, 2, 3]},
        params={"speed_scale": 1.0},
    )


def _archive(path, events, *, legacy=False, stationary=False):
    steps = events[-1]["end"] if events else 0
    report = dict(steps=steps, elapsed_s=steps * 0.002, success=False, object="hei_object_stock_Coke375_7")
    if not legacy:
        report["episode"] = {"sku": "Coke375"}
    (path / "report.json").write_text(json.dumps(report))
    (path / "events.json").write_text(json.dumps(events))
    rows = []
    for i in range(1, steps // 10 + 1):
        x = 1 if stationary else i
        rows.append([i * 0.02, x, -x, 0, 0.32, x, 2, 3, 4, 5, 6, 0.04, 99, 2, 1])
    np.savetxt(
        path / "trace.csv",
        rows,
        delimiter=",",
        header="seconds,x,y,yaw,lift,q1,q2,q3,q4,q5,q6,opening,obj_x,pads,supported",
    )


@pytest.mark.parametrize("legacy", [True, False])
def test_latest_executed_receipt_returns_only_measured_keyframes(tmp_path, legacy):
    events = [_event(1, 0, 20), _event(2, 20, 100), _event(3, 100, 100)]
    _archive(tmp_path, events, legacy=legacy)
    history = TrajectoryHistory(tmp_path)
    result = history.recall("Coke375", "move_arm")
    frames = result.pop("keyframes")
    assert result == dict(
        source="mujoco",
        run="/".join(tmp_path.parts[-2:]),
        sku="Coke375",
        segment="move_arm",
        arm="left",
        episode_success=False,
        receipt_id=2,
        start_step=20,
        end_step=100,
        sample_rows=[2, 9],
    )
    assert 2 <= len(frames) <= 5
    assert frames[0]["row"] == 2 and frames[-1]["row"] == 9
    for frame in frames:
        i = frame["row"] + 1
        assert frame == dict(
            row=i - 1,
            time_s=i * 0.02,
            base_delta_m_rad=[i - 3, 3 - i, 0],
            lift_m=0.32,
            q_rad=[i, 2, 3, 4, 5, 6],
            opening_m=0.04,
        )
    assert history.recall("Coke", "move_arm") is None
    assert history.recall("Coke375", "insert") is None
    assert history.recall("Coke375", "move_arm", arm="right") is None


@pytest.mark.parametrize("events", [[], [_event(1, 0, 0)], [_event(1, 0, 19)], [_event(1, 0, 50, arm="right")]])
def test_no_usable_left_arm_recording(tmp_path, events):
    _archive(tmp_path, events)
    assert TrajectoryHistory(tmp_path).recall("Coke375", "move_arm") is None


def test_static_trace_is_not_a_motion(tmp_path):
    _archive(tmp_path, [_event(1, 0, 50)], stationary=True)
    assert TrajectoryHistory(tmp_path).recall("Coke375", "move_arm") is None


def test_unmeasured_latest_arm_is_not_silently_replaced(tmp_path):
    _archive(tmp_path, [_event(1, 0, 50), _event(2, 50, 80, arm="right")])
    history = TrajectoryHistory(tmp_path)
    assert history.recall("Coke375", "move_arm") is None
    assert history.recall("Coke375", "move_arm", "left")["receipt_id"] == 1


@pytest.mark.parametrize(
    "stage,arm,other",
    [("set_gripper", "left", 1), ("move_arm", "left", 1), ("set_lift", None, 1), ("move_base", None, 5)],
)
def test_unrelated_channel_drift_does_not_prove_requested_motion(tmp_path, stage, arm, other):
    _archive(tmp_path, [_event(1, 0, 50, stage, arm)], stationary=True)
    _change_trace(tmp_path, other, np.arange(5) * 0.00001)
    assert TrajectoryHistory(tmp_path).recall("Coke375", stage) is None


def _change_trace(path, channel, delta):
    file = path / "trace.csv"
    header = file.read_text().splitlines()[0].removeprefix("# ")
    trace = np.loadtxt(file, delimiter=",")
    trace[:, channel] += delta
    np.savetxt(file, trace, delimiter=",", header=header)


def test_keyframes_include_measured_excursion_between_uniform_samples(tmp_path):
    _archive(tmp_path, [_event(1, 0, 100, "set_gripper", "left")])
    pulse = np.zeros(10)
    pulse[3] = 0.012
    _change_trace(tmp_path, 11, pulse)
    frames = TrajectoryHistory(tmp_path).recall("Coke375", "set_gripper")["keyframes"]
    rows = [frame["row"] for frame in frames]
    assert rows == sorted(set(rows)) and len(rows) == 5
    assert rows[0] == 0 and rows[-1] == 9 and 3 in rows
    assert max(frame["opening_m"] for frame in frames) == pytest.approx(0.052)


@pytest.mark.parametrize("stage", ["move_base", "set_lift"])
def test_motion_without_arm_between_sample_boundaries(tmp_path, stage):
    _archive(tmp_path, [_event(1, 0, 17), _event(2, 17, 41, stage, None)])
    if stage == "set_lift":
        _change_trace(tmp_path, 4, np.arange(4) * 0.001)
    result = TrajectoryHistory(tmp_path).recall("Coke375", stage)
    assert result["sample_rows"] == [1, 3]
    assert result["keyframes"][-1]["base_delta_m_rad"] == [2, -2, 0]


@pytest.mark.parametrize(
    "file,content", [("trace.csv", "bad\n"), ("events.json", "[{}]"), ("report.json", "{}"), ("episode.json", "[]")]
)
def test_corrupt_archive_is_not_a_miss(tmp_path, file, content):
    _archive(tmp_path, [_event(1, 0, 50)])
    (tmp_path / file).write_text(content)
    with pytest.raises(ValueError):
        TrajectoryHistory(tmp_path)


@pytest.mark.parametrize(
    "second",
    [
        _event(2, 40, 80),
        _event(1, 50, 80),
        _event(0, 50, 80),
        _event(-1, 50, 80),
        _event(2, 50, 80, "move_arm", None),
        _event(2, 50, 80, "set_gripper", None),
    ],
)
def test_invalid_motion_identity_or_interval(tmp_path, second):
    _archive(tmp_path, [_event(1, 0, 50), second])
    with pytest.raises(ValueError):
        TrajectoryHistory(tmp_path)


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("conflict", [{"sku": "Other"}, {"object": "hei_object_stock_Coke375_8"}])
def test_conflicting_sku_or_source_bottle(tmp_path, separate, conflict):
    _archive(tmp_path, [_event(1, 0, 50)])
    if separate:
        (tmp_path / "episode.json").write_text(json.dumps(conflict))
    else:
        path = tmp_path / "report.json"
        report = json.loads(path.read_text())
        report["episode"].update(conflict)
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        TrajectoryHistory(tmp_path)


def test_incomplete_trace_is_not_a_short_motion(tmp_path):
    _archive(tmp_path, [_event(1, 0, 50)])
    path = tmp_path / "trace.csv"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:2]))
    with pytest.raises(ValueError):
        TrajectoryHistory(tmp_path)
