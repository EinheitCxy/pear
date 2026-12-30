"""Clock, motion ownership and replay without ROS or a private scene pose."""

import json
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

from examples.hei_rebot.navigation.session import NavigationSession
from examples.hei_rebot.navigation.trial import Rig, controlled_map


class Responses:
    def __init__(self, mode="reached"):
        self.mode = mode
        self.frames = []

    def exchange(self, msg):
        self.frames.append(msg)
        if msg.get("retire"):
            return dict(goal_id=msg["goal_id"], action_id="ros1", status="canceled", ros_status=5)
        if self.mode == "disconnect" and len(self.frames) == 4:
            raise ConnectionError("lost")
        if self.mode == "canceled" and msg["cancel"]:
            return dict(goal_id=msg["goal_id"], action_id="ros1", status="canceled", ros_status=5)
        if self.mode == "late":
            return dict(goal_id="previous", status="reached")
        if self.mode in ("reached", "premature") and len(self.frames) == 13:
            return dict(goal_id=msg["goal_id"], action_id="ros1", status="reached", ros_status=4, error_code=0)
        return dict(
            goal_id=msg["goal_id"],
            action_id="ros1",
            status="active",
            stamp=msg["t"],
            raw_stamp=msg["t"],
            raw_id=f"hei_raw_{len(self.frames)}",
            raw_velocity=[0.2, 0, 0],
            velocity=[0.2, 0, 0],
        )

    def close(self):
        pass


def setup(tmp_path, mode="reached", initial=(0, 0, 0), timeout=2):
    config = controlled_map(tmp_path, initial=initial)
    rig, ros = Rig(), Responses(mode)
    out = tmp_path / "run"
    out.mkdir()
    return rig, ros, NavigationSession(rig, config, out, transport=ros, timeout=timeout)


@pytest.fixture
def front_range(tmp_path):
    from examples.hei_rebot.navigation.maps import ShelfMap
    from examples.hei_rebot.perception.spatial import Frame

    rig, _, session = setup(tmp_path)
    session.shelves = ShelfMap("test", "1", [])
    base = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0.8], [0, 0, 0, 1]], dtype=float)

    def read(depth, mask=None, *, center=None):
        rig.geometry = lambda frame, robot: (base, None, mask, 0.43)
        x, y = center or (depth.shape[1] / 2, depth.shape[0] / 2)
        frame = Frame(
            np.zeros((*depth.shape, 3), np.uint8), 0, depth, [[400, 0, x], [0, 400, y], [0, 0, 1]], source="rgbd"
        )
        result = session.observe(frame, dict(ticks=0))
        np.testing.assert_array_equal(frame.depth_m, depth)
        return result["nearest_visible_obstacle_from_base_m"]

    with closing(session):
        yield read


def test_reported_nearest_surface_includes_visible_strips_between_nav_cloud_rays(front_range):
    mask = np.zeros((480, 640), dtype=bool)
    depth = np.full(mask.shape, 1.2)
    depth[160:320, 306:320] = 0.2
    depth[160:320, 320:324] = 0.4
    # The arm covers one more column. 480 near returns are still visible.
    for stop, nearest in [(320, 0.4), (321, 0.4), (324, 1.2)]:
        mask[160:320, 306:stop] = True
        assert front_range(depth, mask) == nearest


@pytest.mark.parametrize("case", ["isolated", "diagonal", "one_missing", "masked_neighbor", "boundary", "shallow"])
def test_visible_distance_separates_isolated_depth_spikes_from_thin_edges(front_range, case):
    mask = np.zeros((11, 11), bool)
    u, v = (0, 5) if case == "boundary" else (5, 5)
    depth = np.full(mask.shape, 1.2, np.float32)
    depth[v, u] = 1.18 if case == "shallow" else 0.546
    if case == "diagonal":
        depth[6, 6] = 0.547
    if case == "one_missing":
        depth[6, 6] = np.nan
    if case == "masked_neighbor":
        mask[6, 6] = True
    expected = 1.2 if case == "isolated" else round(float(depth[v, u]), 3)
    assert front_range(depth, mask, center=(u + 0.5, v + 0.5)) == expected


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_exact_30_mm_depth_step_keeps_the_nearest_sample(front_range, dtype):
    for mm in (500, 501, 1137):
        for delta in (29, 30, 31):
            depth = np.full((5, 5), (mm + delta) / 1000, dtype)
            depth[2, 2] = mm / 1000
            assert front_range(depth) == (mm if delta <= 30 else mm + delta) / 1000, (mm, delta)


@pytest.mark.parametrize("levels", [False, True])
def test_nearest_distance_shares_the_unsmoothed_map_projection(tmp_path, monkeypatch, levels):
    from examples.hei_rebot.navigation import maps

    rig, _, session = setup(tmp_path, initial=(0.3, -0.2, 0.6))
    if not levels:
        session.shelves = maps.ShelfMap("empty", "1", [])
    rig.surface = "box"
    frame = rig.capture()
    # Shelf-only smoothing must never replace the depth used for navigation feedback.
    monkeypatch.setattr(maps, "_surface_heights", lambda image, valid: np.zeros(valid.sum()))
    sizes = []
    project = maps._points

    def projected(*args):
        points, valid = project(*args)
        sizes.append(valid.shape)
        return points, valid

    monkeypatch.setattr(maps, "_points", projected)
    with closing(session):
        result = session.observe(frame, dict(ticks=0))
    assert result["nearest_visible_obstacle_from_base_m"] == 1.23
    assert sizes == [frame.depth_m.shape]


def test_intermediate_controls_use_current_geometry_without_repeating_depth(tmp_path):
    rig, ros, session = setup(tmp_path)
    read, advance = rig.geometry, rig.advance
    rig.radius_limit = 0.65

    def geometry(frame, robot, **kwargs):
        pose, edges, mask, _ = read(frame, robot, **kwargs)
        return pose, edges, mask, 0.43 if rig.tick == 0 else 0.52

    def move(command, steps):
        advance(command, steps)
        rig.height = 1.0 + rig.tick * 0.00001

    rig.geometry, rig.advance = geometry, move
    with closing(session):
        assert session.navigate(x=0.08, y=0, yaw=0)["status"] == "reached"
    assert ["clouds" in m for m in ros.frames] == [i % 3 == 0 for i in range(len(ros.frames))]
    assert len(ros.frames) == 13
    for m in ros.frames:
        assert m["edges"][-1][2][2] == pytest.approx(1.0 + m["t"] / rig.dt * 0.00001)
        assert m["radius"] == (0.52 if m["t"] else 0.43)
    assert ros.frames[1]["local_outline"] != ros.frames[0]["local_outline"]
    assert ros.frames[1]["local_outline"] == ros.frames[3]["local_outline"]


def test_pause_stop_and_control_replay(tmp_path):
    rig, ros, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    result = session.navigate(**target)
    session.close()
    assert result["status"] == "reached"
    assert result["stopped"] is True
    assert result["measured"][0] == pytest.approx(0.08, abs=0.01)
    assert sum("clouds" in m for m in ros.frames) >= 4
    assert np.allclose(rig.velocity, [0, 0, 0], atol=1e-3)
    assert rig.tick > 0
    rows = [json.loads(line) for line in (session.out / "navigation.jsonl").read_text().splitlines()]
    stop = rows[-1]["stop_samples"]
    assert [s["tick"] for s in stop] == [row["tick"] + row["steps"] for row in rows[-6:-1]]
    assert [s["body"] for s in stop] == [[0, 0, 0]] * 5
    other = Rig()
    out = tmp_path / "again"
    out.mkdir()
    replay = NavigationSession(other, session.config, out, replay=tmp_path / "run" / "navigation.jsonl")
    assert replay.navigate(**target) == result
    replay.close()
    assert other.tick == rig.tick
    assert np.array_equal(other.pose, rig.pose)


@pytest.mark.parametrize(
    ("mode", "reason"), [("late", "wrong_goal"), ("disconnect", "transport_lost"), ("premature", "outside_tolerance")]
)
def test_disconnect_and_wrong_action_never_succeed(tmp_path, mode, reason):
    rig, ros, session = setup(tmp_path, mode)
    result = session.navigate(x=0.5, y=0, yaw=0)
    assert result["status"] == "failed" and result["reason"] == reason
    assert result["stopped"]
    assert np.linalg.norm(rig.velocity) < 0.001
    session.close()


@pytest.mark.parametrize(("step_dt", "start", "moving"), [(0.001, 67, 234), (0.002, 15, 84)])
def test_stop_needs_five_distinct_wheel_samples_in_live_and_replay(tmp_path, step_dt, start, moving):
    from types import SimpleNamespace

    from examples.hei_rebot.navigation._encoders import WheelOdometry
    from examples.hei_rebot.robot import driver

    class WheelRig(Rig):
        dt = step_dt

        def __init__(self):
            super().__init__()
            self.sensors = SimpleNamespace(odometry=WheelOdometry(0, self.dt, self.wheels))

        def wheels(self):
            # At 500 Hz the final stop batch goes from 83 to 100, sampling at both 84 and 100.
            speed = 0.02 if self.tick == moving else 0.0
            return driver._WHEELS @ np.array([speed * driver.chassis_linear_speed_scale, 0, 0])

        def read(self):
            odom = self.sensors.odometry
            return odom.read(self.tick), odom.body(self.tick)

        def advance(self, command, steps):
            assert not any(command)
            for _ in range(steps):
                self.tick += 1
                self.sensors.odometry.sample(dict(ticks=self.tick), self.dt)

    class Done(Responses):
        def exchange(self, msg):
            result = dict(goal_id=msg["goal_id"], action_id="ros1", status="active")
            if msg["t"] == round(start * step_dt, 9):
                result.update(status="reached", ros_status=4, error_code=0)
            return result

    config = controlled_map(tmp_path)
    trace = None
    for folder in (tmp_path / "live", tmp_path / "replay"):
        folder.mkdir()
        rig = WheelRig()
        if start == 15:
            rig.advance([0.0] * 3, start)
        with closing(NavigationSession(rig, config, folder, transport=Done(), replay=trace)) as session:
            result = session.navigate(x=0, y=0, yaw=0)
        trace = folder / "navigation.jsonl"
        stop = json.loads(trace.read_text().splitlines()[-1])["stop_samples"]
        assert result["stopped"] and rig.tick >= (400 if moving == 234 else 167)
        assert len(stop) == 5 and all(s["tick"] > moving for s in stop)
        assert stop[-1]["tick"] == rig.tick


def test_timeout_waits_for_native_cancel_and_stop(tmp_path):
    rig, ros, session = setup(tmp_path, "canceled", timeout=0.2)
    reply = session.navigate(x=0.4, y=0, yaw=0)
    assert reply["status"] == "canceled" and reply["stopped"]
    assert ros.frames[-1]["cancel"]
    session.check_released()
    session.close()


@pytest.mark.parametrize(("index", "replacement"), [(1, None), (3, "other"), (13, None), (13, "other")])
def test_native_action_must_own_velocity_and_result(tmp_path, index, replacement):
    rig, ros, session = setup(tmp_path)
    exchange = ros.exchange

    def mismatch(request):
        row = exchange(request)
        if len(ros.frames) == index:
            row.pop("action_id")
            if replacement:
                row["action_id"] = replacement
        return row

    ros.exchange = mismatch
    result = session.navigate(x=0.08, y=0, yaw=0)
    assert result["status"] == "failed" and result["reason"] == "wrong_action"
    assert result["stopped"] and not np.any(rig.velocity)
    if index == 1:
        assert not np.any(rig.pose)
    assert ros.frames[-1].get("retire") and ros.frames[-1]["goal_id"] == result["receipt_id"]
    with pytest.raises(ValueError):
        session.check_released()
    session.close()


@pytest.mark.parametrize("reason", ["goal_rejected", "footprint_unconfirmed"])
def test_pending_before_acceptance_and_explicit_rejection_do_not_move(tmp_path, reason):
    rig, ros, session = setup(tmp_path)
    replies = iter([dict(status="active"), dict(status="failed", reason=reason)])
    ros.exchange = lambda request: dict(goal_id=request["goal_id"], **next(replies))
    result = session.navigate(x=0.08, y=0, yaw=0)
    assert result["status"] == "failed" and result["reason"] == reason
    assert result["stopped"] and not np.any(rig.pose)
    session.check_released()
    session.close()


@pytest.mark.parametrize("reason", ["awaiting_footprint", "unmatched_velocity"])
def test_feedback_loss_invalidates_held_motion_until_a_fresh_twist_arrives(tmp_path, reason):
    _, ros, session = setup(tmp_path)
    replies = iter(
        [
            dict(stamp=0.0, raw_stamp=0.0, raw_id="hei_raw_1", raw_velocity=[0.2, 0, 0], velocity=[0.2, 0, 0]),
            {reason: True},
            dict(stamp=0.066, raw_stamp=0.0, raw_id="hei_raw_1", raw_velocity=[0.2, 0, 0], velocity=[0.2, 0, 0]),
            dict(stamp=0.1, raw_stamp=0.1, raw_id="hei_raw_2", raw_velocity=[0.2, 0, 0], velocity=[0.2, 0, 0]),
            dict(status="reached", ros_status=4, error_code=0),
        ]
    )
    ros.exchange = lambda req: dict(goal_id=req["goal_id"], action_id="ros1", status="active") | next(replies)
    goal = dict(x=0.013, y=0, yaw=0)
    result = session.navigate(**goal)
    session.close()
    log = session.out / "navigation.jsonl"
    commands = [r for r in map(json.loads, log.read_text().splitlines()) if r["event"] == "control" and r["response"]]
    assert [r["velocity"][0] for r in commands] == [0.2, 0.0, 0.0, 0.2]
    assert [r["response"]["delivery"] for r in commands] == ["updated", "waiting", "waiting", "updated"]
    out = tmp_path / "replay"
    out.mkdir()
    replay = NavigationSession(Rig(), session.config, out, replay=log)
    try:
        assert replay.navigate(**goal) == result
        assert replay.report()["receipts"] == [result]
    finally:
        replay.close()


def test_no_external_fix_no_motion(tmp_path):
    rig, ros, session = setup(tmp_path, initial=None)
    reply = session.navigate(x=0.5, y=0, yaw=0)
    assert reply["status"] == "unavailable" and reply["measured"] is None
    assert not ros.frames and not rig.tick
    session.close()


def test_replay_requires_same_goal_and_clock(tmp_path):
    rig, ros, session = setup(tmp_path)
    session.navigate(x=0.08, y=0, yaw=0)
    session.close()
    out = tmp_path / "again"
    out.mkdir()
    replay = NavigationSession(Rig(), session.config, out, replay=tmp_path / "run" / "navigation.jsonl")
    with pytest.raises(ValueError, match="replay"):
        replay.navigate(x=0.09, y=0, yaw=0)
    assert replay.drive.tick == 0
    replay.close()


@pytest.mark.parametrize(
    ("edit", "activity"),
    [("occupied", "goal"), ("shelf", "goal"), ("shelf", "view"), ("revision", "view"), ("initial", "idle")],
)
def test_replay_checks_actual_map_before_any_control(tmp_path, edit, activity):
    rig, _, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    with closing(session):
        if activity == "goal":
            assert session.navigate(**target)["status"] == "reached"
        elif activity == "view":
            session.observe(rig.capture(), {"ticks": 0}, frame_id=1)
            session.record({})
        session.report()

    spec = json.loads(session.config.read_text())
    if edit == "occupied":
        path = tmp_path / "pen.pgm"
        with Image.open(path) as img:
            img.putpixel((61, 49), 0)  # changed target, unchanged origin and revision
            img.save(path)
    elif edit == "shelf":
        spec["shelves"][0]["origin"][1] += 0.01
    elif edit == "initial":
        spec["initial"][0] += 0.01
    else:
        spec["revision"] = "other"
    session.config.write_text(json.dumps(spec))
    out = tmp_path / "replayed"
    out.mkdir()
    drive = Rig()
    with pytest.raises(ValueError, match="replay.*map"):
        with closing(NavigationSession(drive, session.config, out, replay=session.out / "navigation.jsonl")) as replay:
            if activity == "goal":
                replay.navigate(**target)
            elif activity == "view":
                replay.observe(drive.capture(), {"ticks": 0}, frame_id=1)
                replay.record({})
            replay.report()
    assert drive.tick == 0


def test_replay_compares_what_nav2_received_and_normalized_shelf_dimensions(tmp_path):
    _, _, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    with closing(session):
        expected = session.navigate(**target)
    path = tmp_path / "pen.pgm"
    with Image.open(path) as img:
        img.putpixel((61, 49), 255)  # 254 and 255 are both free
        img.save(path)
    spec = json.loads(session.config.read_text())
    spec["shelves"][0]["resolution"] = 0.05
    session.config.write_text(json.dumps(spec))
    out = tmp_path / "replayed"
    out.mkdir()
    with closing(NavigationSession(Rig(), session.config, out, replay=session.out / "navigation.jsonl")) as replay:
        assert replay.navigate(**target) == expected
        assert replay.report()["map_verification"] == "grid_and_shelves"
    assert (session.out / "navigation.jsonl").read_bytes() == (out / "navigation.jsonl").read_bytes()


def test_unbound_navigation_log_cannot_be_executed(tmp_path):
    _, _, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    with closing(session):
        session.navigate(**target)
    header, *events = (session.out / "navigation.jsonl").read_text().splitlines(keepends=True)
    assert json.loads(header)["event"] == "session"
    previous = tmp_path / "previous.jsonl"
    previous.write_text("".join(events))
    out = tmp_path / "replayed"
    out.mkdir()
    with pytest.raises(ValueError, match="replay"):
        NavigationSession(Rig(), session.config, out, replay=previous)
    assert not (out / "navigation.jsonl").exists()


@pytest.mark.parametrize(
    "field", ["pose", "body", "goal_id", "unowned", "action", "measured", "error", "stop", "finish"]
)
def test_replay_rejects_first_measured_or_action_mismatch_even_at_eof(tmp_path, field):
    _, _, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    session.navigate(**target)
    session.close()
    source = session.out / "navigation.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    commands = [row for row in rows if row["event"] == "control"]
    if field in ("pose", "body"):
        commands[2][field][0] += 0.001
    elif field == "goal_id":
        commands[2]["response"]["goal_id"] = "previous"
    elif field == "unowned":
        del commands[0]["response"]["action_id"]
    elif field == "action":
        rows[-1]["action"].update(status="failed", ros_status=6)
    elif field == "stop":
        rows[-1]["stop_samples"][-1]["body"][0] += 0.001
    elif field == "finish":
        rows.pop()
    else:
        rows[-1]["receipt"][field][0] += 0.001
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "again"
    out.mkdir()
    replay = NavigationSession(Rig(), session.config, out, replay=source)
    with pytest.raises(ValueError, match="replay.*tick"):
        replay.navigate(**target)
    with pytest.raises(ValueError, match="terminal state"):
        replay.check_released()
    with pytest.raises(ValueError, match="replay.*tick"):
        replay.report()
    replay.close()


@pytest.mark.parametrize(
    "change",
    [
        {"delivery": "held"},
        {"delivery": "expired_wall", "raw_wall_age_ms": 502.0},
        {"velocity": [0.1, 0.0, 0.0]},
        {"raw_stamp": -1.0},
        {"raw_id": "unknown"},
        {"raw_velocity": [0.2, 0]},
        {"raw_wall_age_ms": 500.0},
        {"raw_wall_age_ms": -1.0},
        {"raw_wall_age_ms": None},
        {"other_wall_ms": -0.01},
        {"advance_cpu_ms": True},
        {"advance_cpu_ms": 100.0, "other_wall_ms": 1.0},
        {"advance_cpu_ms": None},
    ],
)
def test_replay_checks_reported_delivery_before_applying_motion(tmp_path, change):
    _, _, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    session.navigate(**target)
    session.close()
    source = session.out / "navigation.jsonl"
    rows = [json.loads(row) for row in source.read_text().splitlines()]
    first = next(r["response"] for r in rows if r["event"] == "control")
    assert first["delivery"] == "updated"
    first.update(change)
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "again"
    out.mkdir()
    drive = Rig()
    replay = NavigationSession(drive, session.config, out, replay=source)
    with pytest.raises(ValueError, match="replay.*tick 0"):
        replay.navigate(**target)
    assert drive.tick == 0
    replay.close()


@pytest.mark.parametrize(
    "missing",
    [
        ("raw_id",),
        ("raw_velocity",),
        ("other_wall_ms",),
        ("delivery", "raw_wall_age_ms", "advance_cpu_ms", "other_wall_ms"),
    ],
)
def test_bound_replay_cannot_drop_a_goal_delivery_record(tmp_path, missing):
    _, _, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    with closing(session):
        session.navigate(**target)
    source = session.out / "navigation.jsonl"
    rows = [json.loads(row) for row in source.read_text().splitlines()]
    for row in rows:
        if row.get("response"):
            for field in missing:
                del row["response"][field]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "again"
    out.mkdir()
    drive = Rig()
    with closing(NavigationSession(drive, session.config, out, replay=source)) as replay:
        with pytest.raises(ValueError, match="replay.*tick 0"):
            replay.navigate(**target)
    assert drive.tick == 0


@pytest.mark.parametrize("field", ["raw_id", "raw_velocity"])
def test_replay_rejects_changed_smoother_source_before_using_it(tmp_path, field):
    _, ros, session = setup(tmp_path)
    exchange = ros.exchange

    def delay(request):
        reply = exchange(request)
        if len(ros.frames) == 2 and field == "raw_velocity":
            reply.update(raw_stamp=0.0, raw_id="hei_raw_1")
        return reply

    ros.exchange = delay
    goal = dict(x=0.08, y=0, yaw=0)
    with closing(session):
        session.navigate(**goal)
    source = session.out / "navigation.jsonl"
    rows = list(map(json.loads, source.read_text().splitlines()))
    first, second = [r for r in rows if r.get("response")][:2]
    second["response"][field] = first["response"]["raw_id"] if field == "raw_id" else [0.4, 0, 0]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    drive = Rig()
    out = tmp_path / "replay"
    out.mkdir()
    with closing(NavigationSession(drive, session.config, out, replay=source)) as replay:
        with pytest.raises(ValueError, match="replay.*tick 17"):
            replay.navigate(**goal)
    assert drive.tick == second["tick"]


def test_live_missing_smoother_input_does_not_move(tmp_path):
    rig, ros, session = setup(tmp_path)
    exchange = ros.exchange

    def broken(request):
        reply = exchange(request)
        reply.pop("raw_id", None)
        return reply

    ros.exchange = broken
    with closing(session):
        result = session.navigate(x=0.08, y=0, yaw=0)
    assert result["reason"] == "invalid_velocity_source"
    assert not np.any(rig.pose)


def test_replay_tracks_final_fine_motion_outside_a_navigation_goal(tmp_path):
    rig, _, session = setup(tmp_path)
    feedback = {
        "call_results": [
            dict(
                tool="move_base",
                result=dict(
                    status="moved", executed_steps=10, tracking=dict(requested=[0.01, 0, 0], measured=[0.009, 0, 0])
                ),
            )
        ]
    }
    session.observe(rig.capture(), {"ticks": 0}, frame_id=1)
    rig.advance([0.1, 0, 0], 10)
    session.record(feedback)
    session.close()
    out = tmp_path / "again"
    out.mkdir()
    replay = NavigationSession(Rig(), session.config, out, replay=session.out / "navigation.jsonl")
    replay.observe(replay.drive.capture(), {"ticks": 0}, frame_id=1)
    replay.drive.advance([0.1, 0, 0], 10)
    feedback["call_results"][0]["result"]["tracking"]["requested"][0] = 0.02
    with pytest.raises(ValueError, match="replay.*tick"):
        replay.record(feedback)
    replay.close()


@pytest.mark.parametrize("change", [None, "occupied", "frame_id", "missing"])
def test_replay_checks_shelf_observations_even_without_motion(tmp_path, change):
    rig, _, session = setup(tmp_path)
    with closing(session):
        session.observe(rig.capture(), {"ticks": 0}, frame_id=1)
        session.record({})
    source = session.out / "navigation.jsonl"
    header, observation = map(json.loads, source.read_text().splitlines())
    if change == "occupied":
        observation["data"]["shelves"][0]["occupied"] = [[0.0, 0.0, 0.1, 0.1]]
    elif change == "frame_id":
        observation["data"]["view"]["frame_id"] = True
    elif change == "missing":
        del observation["data"]
    source.write_text(json.dumps(header) + "\n" + json.dumps(observation) + "\n")
    out = tmp_path / "again"
    out.mkdir()
    with closing(NavigationSession(Rig(), session.config, out, replay=source)) as replay:
        replay.observe(replay.drive.capture(), {"ticks": 0}, frame_id=1)
        if change is None:
            replay.record({})
            assert replay.report()["receipts"] == []
        else:
            with pytest.raises(ValueError, match="observation data mismatch at tick 0"):
                replay.record({})
            with pytest.raises(ValueError, match="observation data mismatch"):
                replay.report()
            with pytest.raises(ValueError, match="observation data mismatch"):
                replay.check_released()
            assert len((out / source.name).read_text().splitlines()) == 1


def test_stale_raw_not_renewed_by_smoother_or_paused_clock(tmp_path, monkeypatch):
    rig, ros, session = setup(tmp_path)
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    send = ros.exchange

    def delayed(request):
        response = send(request)
        if len(ros.frames) == 2:
            now[0] += 0.5
        if len(ros.frames) in (2, 3):
            response.update(raw_stamp=0.0, raw_id="hei_raw_1")
        return response

    ros.exchange = delayed
    session.navigate(x=0.08, y=0, yaw=0)
    session.close()
    events = map(json.loads, (tmp_path / "run/navigation.jsonl").read_text().splitlines())
    controls = [r for r in events if r["event"] == "control"]
    assert controls[0]["velocity"][0] > 0
    assert all(row["velocity"] == [0, 0, 0] for row in controls[1:3])
    assert controls[3]["velocity"][0] > 0
    assert [r["response"]["delivery"] for r in controls[:4]] == ["updated", "expired_wall", "expired_wall", "updated"]
    assert controls[2]["response"]["raw_wall_age_ms"] == 500


@pytest.mark.parametrize("lost", [False, True])
def test_delivery_accounts_for_last_drive_read(tmp_path, monkeypatch, lost):
    rig, ros, session = setup(tmp_path)
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    read, send = rig.read, ros.exchange

    def delayed(msg):
        response = send(msg)
        if len(ros.frames) == 1:
            now[0] += 0.149
        return response

    def measure():
        pose, speed = read()
        if now[0] == 0.149:
            now[0] += 0.020
            if lost:
                return None, speed
        return pose, speed

    ros.exchange, rig.read = delayed, measure
    with closing(session):
        result = session.navigate(x=0.08, y=0, yaw=0)
    events = map(json.loads, (session.out / "navigation.jsonl").read_text().splitlines())
    first = next(r for r in events if r["event"] == "control")
    assert first["tick"] == 0 and not any(first["velocity"])
    if lost:
        assert result["reason"] == "localization_lost"
        assert not np.any(rig.pose)
    else:
        assert first["response"]["raw_wall_age_ms"] == 169
        assert first["response"]["delivery"] == "expired_wall"


@pytest.mark.parametrize(
    "velocity,dispatch_ms,mode,expected",
    [
        (0.2, 149.9, "updated", 0.2),
        (0.2, 150, "expired_wall", 0),
        (0.2, 169, "expired_wall", 0),
        (0, 149, "updated", 0),
    ],
)
def test_station_dispatch_age_includes_final_motor_read(tmp_path, monkeypatch, velocity, dispatch_ms, mode, expected):
    from test_hei_sensor_map_on_cpu import camera, station

    from examples.hei_rebot.navigation._mapped import SensorRig
    from examples.hei_rebot.navigation.hei import StationDrive

    sim, ros = station(), Responses()
    sim.chassis.wheels.speed[:] = 0
    sensors = SensorRig(sim, lambda name: camera(sim.ticks))
    sensors.initial = [0, 0, 0]
    sim.decisions.odometry = sensors.odometry
    now, commands = [0.0], []
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    state, send = sensors.state, ros.exchange

    def delayed_reply(msg):
        response = send(msg)
        if len(ros.frames) == 1:
            response.update(velocity=[velocity, 0, 0], raw_velocity=[velocity, 0, 0])
            now[0] = 0.149
        return response

    def motor_read():
        if ros.frames and not sim.ticks:
            assert velocity and now[0] == 0.149
            now[0] = dispatch_ms / 1000
        return state()

    def step():
        commands.append(sim.base_velocity.copy())
        sim.ticks += 1

    sensors.state, ros.exchange, sim._step = motor_read, delayed_reply, step
    drive = StationDrive(sim, sensors=sensors)
    with closing(NavigationSession(drive, controlled_map(tmp_path), tmp_path, transport=ros)) as session:
        session.navigate(x=0, y=0, yaw=0)
    events = map(json.loads, (tmp_path / "navigation.jsonl").read_text().splitlines())
    first = next(row for row in events if row["event"] == "control")
    assert first["response"]["raw_wall_age_ms"] == dispatch_ms
    assert first["response"]["delivery"] == mode
    assert first["velocity"] == [expected, 0, 0] and first["steps"] == 17
    np.testing.assert_allclose(commands[:17], [[expected, 0, 0]] * 17)
    assert commands[17][0] == pytest.approx(0.2)


def test_wall_age_separates_drive_cpu_from_stalls_without_renewing_the_command(tmp_path, monkeypatch):
    rig, ros, session = setup(tmp_path)
    wall, cpu = [0.0], [0.0]
    monkeypatch.setattr("time.monotonic", lambda: wall[0])
    monkeypatch.setattr("time.thread_time", lambda: cpu[0])
    advance, send = rig.advance, ros.exchange

    def slow_step(velocity, steps):
        # First interval is all computation. The next also includes a 250 ms pause.
        wall[0] += 0.2 if not rig.tick else 0.26
        cpu[0] += 0.2 if not rig.tick else 0.01
        advance(velocity, steps)

    def smoothed(msg):
        wall[0] += 0.004
        cpu[0] += 0.002  # transport CPU is not simulation work
        answer = send(msg)
        if len(ros.frames) in (2, 3):
            answer.update(raw_stamp=0.0, raw_id="hei_raw_1")
        return answer

    ros.exchange, rig.advance = smoothed, slow_step
    with closing(session):
        session.navigate(x=0.08, y=0, yaw=0)
    events = map(json.loads, (session.out / "navigation.jsonl").read_text().splitlines())
    replies = [r["response"] for r in events if r["event"] == "control" and r["response"]]
    assert [r["delivery"] for r in replies[:4]] == ["updated", "expired_wall", "expired_wall", "updated"]
    assert [r["raw_wall_age_ms"] for r in replies[:4]] == [4, 208, 472, 4]
    assert [r["advance_cpu_ms"] for r in replies[:4]] == [0, 200, 210, 0]
    assert [r["other_wall_ms"] for r in replies[:4]] == [4, 8, 262, 4]


@pytest.mark.parametrize(("hz", "last_tick"), [(240, 36), (239, 35), (241, 36)])
def test_lease_uses_absolute_tick_endpoints_for_fractional_nanoseconds(tmp_path, hz, last_tick):
    class ClockRig(Rig):
        dt = 1 / hz

    class SingleCommand(Responses):
        def exchange(self, msg):
            response = super().exchange(msg)
            if len(self.frames) > 1:
                for key in ("stamp", "raw_stamp", "raw_id", "raw_velocity", "velocity"):
                    response.pop(key, None)
            return response

    config = controlled_map(tmp_path)
    target = dict(x=0.5, y=0, yaw=0)
    with closing(
        NavigationSession(ClockRig(), config, tmp_path, transport=SingleCommand("canceled"), timeout=0.2)
    ) as session:
        result = session.navigate(**target)
        session.check_released()
    path = tmp_path / "navigation.jsonl"
    controls = [r for r in map(json.loads, path.read_text().splitlines()) if r["event"] == "control"]
    assert next(r["tick"] for r in controls if not any(r["velocity"])) == last_tick
    assert sum(r["steps"] for r in controls if any(r["velocity"])) == last_tick
    again = tmp_path / "again"
    again.mkdir()
    with closing(NavigationSession(ClockRig(), config, again, replay=path, timeout=0.2)) as replay:
        assert replay.navigate(**target) == result
        replay.check_released()


def test_delivery_reports_hold_and_clock_expiry_when_no_new_twist(tmp_path):
    _, ros, session = setup(tmp_path)
    send = ros.exchange

    def gap(request):
        response = send(request)
        if 2 <= len(ros.frames) < 10:
            for field in ("stamp", "raw_stamp", "raw_id", "raw_velocity", "velocity"):
                response.pop(field)
        return response

    ros.exchange = gap
    session.navigate(x=0.08, y=0, yaw=0)
    session.close()
    rows = [json.loads(line) for line in (session.out / "navigation.jsonl").read_text().splitlines()]
    controls = [r for r in rows if r["event"] == "control"]
    assert controls[1]["response"]["delivery"] == "held" and controls[1]["velocity"][0] > 0
    # MPPI stops at tick zero. Its 150 ms lease ends midway through the
    # fifth 30 Hz interval, even though no ROS message arrives at tick 75.
    held, expired = controls[4:6]
    assert [(r["tick"], r["steps"]) for r in (held, expired)] == [(67, 8), (75, 8)]
    assert held["response"]["delivery"] == "held" and held["velocity"][0] > 0
    assert expired["response"]["delivery"] == "expired_sim" and not any(expired["velocity"])
    assert [m["t"] for m in ros.frames[:6]] == [0, 0.034, 0.066, 0.1, 0.134, 0.166]
    assert controls[10]["response"]["delivery"] == "updated"
    out = tmp_path / "again"
    out.mkdir()
    replay = NavigationSession(Rig(), session.config, out, replay=session.out / "navigation.jsonl")
    assert replay.navigate(x=0.08, y=0, yaw=0) == rows[-1]["receipt"]
    replay.close()

    # A replay cannot extend the last held command by even one physics tick.
    held["steps"] += 1
    corrupt = tmp_path / "long-hold.jsonl"
    corrupt.write_text("".join(json.dumps(row) + "\n" for row in rows))
    broken = tmp_path / "broken"
    broken.mkdir()
    drive = Rig()
    replay = NavigationSession(drive, session.config, broken, replay=corrupt)
    with pytest.raises(ValueError, match="replay.*tick 67"):
        replay.navigate(x=0.08, y=0, yaw=0)
    assert drive.tick == 67
    replay.close()


@pytest.mark.parametrize("fresh", [0.034, 0.066, 0.134])
def test_mid_interval_expiry_uses_raw_command_time_after_smoothing(tmp_path, fresh):
    _, ros, session = setup(tmp_path)
    send = ros.exchange

    def smoother(request):
        response = send(request)
        if "velocity" in response and request["t"] > fresh:
            response["raw_stamp"] = fresh
        return response

    ros.exchange = smoother
    session.navigate(x=0.05, y=0, yaw=0)
    session.close()
    events = map(json.loads, (session.out / "navigation.jsonl").read_text().splitlines())
    controls = [e for e in events if e["event"] == "control"]
    last_tick = round((fresh + 0.15) / 0.002)
    assert sum(e["steps"] for e in controls if any(e["velocity"])) == last_tick
    assert next(e["tick"] for e in controls if not any(e["velocity"])) == last_tick


@pytest.mark.parametrize(("age", "mode"), [(0.149999, "updated"), (0.150001, "expired_wall")])
def test_replay_respects_both_sides_of_rounded_wall_deadline(tmp_path, monkeypatch, age, mode):
    _, ros, session = setup(tmp_path)
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    send = ros.exchange

    def delayed(request):
        if not ros.frames:
            now[0] += age
        return send(request)

    ros.exchange = delayed
    target = dict(x=0.08, y=0, yaw=0)
    result = session.navigate(**target)
    session.close()
    source = session.out / "navigation.jsonl"
    control = next(r for r in map(json.loads, source.read_text().splitlines()) if r["event"] == "control")
    assert control["response"]["raw_wall_age_ms"] == 150.0
    assert control["response"]["delivery"] == mode
    out = tmp_path / "again"
    out.mkdir()
    replay = NavigationSession(Rig(), session.config, out, replay=source)
    assert replay.navigate(**target) == result
    replay.close()


def test_invalid_telemetry_still_sends_zero_without_claiming_rest(tmp_path):
    rig, ros, session = setup(tmp_path)
    rig.read = lambda: (rig.pose, np.full(3, np.nan))
    result = session.navigate(x=0.2, y=0, yaw=0)
    assert result["status"] == "failed" and result["stopped"] is None
    assert rig.tick > 0 and not np.any(rig.velocity)
    with pytest.raises(ValueError):
        session.check_released()
    session.close()


@pytest.mark.parametrize("drop_tick,retire_polls", [(17, 1), (34, 1), (17, 2), (17, None)])
def test_wheel_loss_during_station_navigation_still_stops_and_retires(tmp_path, drop_tick, retire_polls):
    from test_hei_sensor_map_on_cpu import camera, station

    from examples.hei_rebot.navigation._mapped import SensorRig
    from examples.hei_rebot.navigation.hei import StationDrive

    class DelayedRetirement(Responses):
        polls = 0

        def exchange(self, msg):
            reply = super().exchange(msg)
            if msg.get("retire"):
                self.polls += 1
                if self.polls != retire_polls:
                    return dict(goal_id=msg["goal_id"], action_id="ros1", status="active")
            return reply

    sim, ros = station(), DelayedRetirement()
    sensors = SensorRig(sim, lambda name: camera(sim.ticks))
    sensors.initial = [0, 0, 0]
    sim.decisions.odometry = sensors.odometry
    commands = []

    def step():
        commands.append(sim.base_velocity.copy())
        sim.ticks += 1
        if sim.ticks >= drop_tick:
            sim.chassis.wheels.speed[:] = np.nan

    sim._step = step
    drive = StationDrive(sim, sensors=sensors)
    with closing(NavigationSession(drive, controlled_map(tmp_path), tmp_path, transport=ros)) as session:
        result = session.navigate(x=0.2, y=0, yaw=0)
        assert result["status"] == "failed" and result["reason"] == "localization_lost"
        assert result["stopped"] is None and result["measured"] is None
        assert np.any(commands[0]) and not np.any(commands[-1]) and not np.any(sim.base_velocity)
        assert np.any(commands[drop_tick - 1]) and not np.any(commands[drop_tick:])
        assert ros.frames[-1] == dict(goal_id=result["receipt_id"], t=session.now, cancel=True, retire=True)
        assert ros.polls == (retire_polls or 60)
        with pytest.raises(ValueError, match="standstill"):
            session.check_released()
        with pytest.raises(ValueError, match="Motor feedback unavailable"):
            drive.advance((0.1, 0, 0), 1)

    source = tmp_path / "navigation.jsonl"
    last = json.loads(source.read_text().splitlines()[-1])
    assert last["retirement"]["status"] == ("canceled" if retire_polls else "active")
    controls = [row for row in map(json.loads, source.read_text().splitlines()) if row["event"] == "control"]
    assert sum(r["steps"] for r in controls if any(r["velocity"])) == drop_tick
    original = commands.copy()
    commands.clear()
    sim = station()
    sim._step = step
    sensors = SensorRig(sim, lambda name: camera(sim.ticks))
    sim.decisions.odometry = sensors.odometry
    sensors.initial = [0, 0, 0]
    out = tmp_path / "again"
    out.mkdir()
    with closing(NavigationSession(StationDrive(sim, sensors=sensors), session.config, out, replay=source)) as replay:
        assert replay.navigate(x=0.2, y=0, yaw=0)["reason"] == "localization_lost"
        np.testing.assert_array_equal(commands, original)


@pytest.mark.parametrize("drop_tick", [17, 50])
def test_arm_feedback_loss_does_not_interrupt_base_stop_or_retirement(tmp_path, drop_tick):
    from test_hei_sensor_map_on_cpu import camera, station

    from examples.hei_rebot.navigation._mapped import SensorRig
    from examples.hei_rebot.navigation.hei import StationDrive

    def failing_drive(commands):
        sim = station()
        sensors = SensorRig(sim, lambda name: camera(sim.ticks))
        sensors.initial = [0, 0, 0]
        sim.decisions.odometry = sensors.odometry
        sim.chassis.wheels.speed[:] = 0

        def step():
            commands.append(sim.base_velocity.copy())
            sim.ticks += 1
            if sim.ticks >= drop_tick:
                sim.data.qpos[0] = np.nan

        sim._step = step
        return StationDrive(sim, sensors=sensors)

    commands, ros = [], Responses()
    drive = failing_drive(commands)
    config = controlled_map(tmp_path)
    with closing(NavigationSession(drive, config, tmp_path, transport=ros)) as session:
        result = session.navigate(x=0.2, y=0, yaw=0)
        assert result["status"] == "failed" and result["reason"] == "motor_feedback_unavailable"
        assert result["stopped"] is True
        assert np.any(commands[drop_tick - 1]) and not np.any(commands[drop_tick:])
        assert len(commands) > drop_tick
        assert ros.frames[-1]["retire"] and ros.frames[-1]["goal_id"] == result["receipt_id"]
        assert session.receipts == [result]
        with pytest.raises(ValueError, match="Motor feedback unavailable"):
            drive.advance((0.1, 0, 0), 1)
    source = tmp_path / "navigation.jsonl"
    final = json.loads(source.read_text().splitlines()[-1])
    assert final["event"] == "finish" and len(final["stop_samples"]) == 5
    assert final["retirement"]["ros_status"] == 5
    out = tmp_path / "again"
    out.mkdir()
    repeated = []
    with closing(NavigationSession(failing_drive(repeated), config, out, replay=source)) as replay:
        assert replay.navigate(x=0.2, y=0, yaw=0) == result
        np.testing.assert_array_equal(commands, repeated)


def test_replay_returns_the_same_final_pose_it_verified(tmp_path):
    def lose_final_fix(drive):
        advance, read = drive.advance, drive.read
        stops = reads = 0

        def step(command, steps):
            nonlocal stops
            advance(command, steps)
            if not any(command):
                stops += 1

        def measure():
            nonlocal reads
            pose, speed = read()
            if stops == 5:
                reads += 1
                # Speed is sampled first, the final pose second. Only the latter is lost.
                if reads == 2:
                    return None, speed
            return pose, speed

        drive.advance, drive.read = step, measure

    rig, _, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    lose_final_fix(rig)
    with closing(session):
        result = session.navigate(**target)
        assert result["status"] == "failed" and result["reason"] == "pose_unavailable"
    out = tmp_path / "again"
    out.mkdir()
    other = Rig()
    lose_final_fix(other)
    source = session.out / "navigation.jsonl"
    with closing(NavigationSession(other, session.config, out, replay=source)) as replay:
        assert replay.navigate(**target) == result
        assert replay.report()["receipts"] == [result]
    assert (out / source.name).read_bytes() == source.read_bytes()


def test_replay_clears_shelf_exposure_when_fix_was_lost_between_controls(tmp_path):
    rig, ros, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    read = rig.read

    def measure():
        if ros.frames:
            rig.read = read
            return None, rig.velocity.copy()
        return read()

    rig.read = measure
    with closing(session):
        session.observe(rig.capture(), {"ticks": 0}, frame_id=11)
        result = session.navigate(**target)
        assert result["reason"] == "localization_lost" and result["stopped"]
        assert session.shelves.summary()["view"] is None
        session.record({})
    out = tmp_path / "again"
    out.mkdir()
    source = session.out / "navigation.jsonl"
    other = Rig()
    with closing(NavigationSession(other, session.config, out, replay=source)) as replay:
        replay.observe(other.capture(), {"ticks": 0}, frame_id=11)
        assert replay.navigate(**target) == result
        assert replay.view is None and replay.shelves.summary()["view"] is None
        replay.record({})
        assert replay.report()["receipts"] == [result]
    assert (out / source.name).read_bytes() == source.read_bytes()


def test_replay_must_not_drop_stop_window(tmp_path):
    rig, ros, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    session.navigate(**target)
    session.close()
    source = tmp_path / "run/navigation.jsonl"
    rows = source.read_text().splitlines()
    end = json.loads(rows[-1])
    end["tick"] -= json.loads(rows[-2])["steps"]
    source.write_text("\n".join([*rows[:-2], json.dumps(end)]))
    out = tmp_path / "again"
    out.mkdir()
    replay = NavigationSession(Rig(), session.config, out, replay=source)
    with pytest.raises(ValueError, match="replay"):
        replay.navigate(**target)
    replay.close()


@pytest.mark.parametrize("fault", [OSError, TimeoutError, ValueError])
@pytest.mark.parametrize(
    ("operation", "reason"), [("capture", "front_capture_failed"), ("geometry", "front_geometry_failed")]
)
def test_camera_read_error_during_navigation_retires_live_goal(tmp_path, fault, operation, reason):
    rig, ros, session = setup(tmp_path)
    read = getattr(rig, operation)

    def interrupted(*args, **kwargs):
        # Rig.capture itself uses geometry(None, None) for its raycast.
        if rig.tick and (operation == "capture" or args[0] is not None):
            raise fault("camera at /private/camera0")
        return read(*args, **kwargs)

    setattr(rig, operation, interrupted)
    result = session.navigate(x=0.4, y=0, yaw=0)
    assert result["reason"] == reason and result["stopped"] is True
    assert result["status"] == "failed" and "/private" not in str(result)
    last = ros.frames[-1]
    # Cancel immediately on the first stop sample. Confirm parking over the rest of the window.
    assert last == dict(goal_id=result["receipt_id"], t=last["t"], cancel=True, retire=True)
    assert ros.frames[-2]["t"] < last["t"] < session.now
    assert np.linalg.norm(rig.velocity) == 0
    session.close()


@pytest.mark.parametrize(
    ("operation", "reason"),
    [("capture", "front_capture_failed"), ("mask", "front_projection_failed"), ("transform", "front_geometry_failed")],
)
def test_unsent_goal_releases_after_parking_and_replays_retry(tmp_path, operation, reason):
    rig, ros, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)
    capture, geometry = rig.capture, rig.geometry

    def interrupt():
        raise OSError("unavailable at /private/camera")

    def malformed(frame, robot, **kwargs):
        base, edges, mask, radius = geometry(frame, robot, **kwargs)
        if frame is not None:
            if operation == "mask":
                mask = np.zeros((1, 1), dtype=bool)
            else:
                edges = [(edges[0][0], edges[0][1], np.eye(3))]
        return base, edges, mask, radius

    with closing(session):
        if operation == "capture":
            rig.capture = interrupt
        else:
            rig.geometry = malformed
        failed = session.navigate(**target)
        assert failed["reason"] == reason and failed["status"] == "failed" and failed["stopped"]
        assert ros.frames == [] and rig.tick > 0
        session.check_released()
        rig.capture, rig.geometry = capture, geometry
        retried = session.navigate(**target)
        assert retried["status"] == "reached"
    out = tmp_path / "replay"
    out.mkdir()
    with closing(NavigationSession(Rig(), session.config, out, replay=session.out / "navigation.jsonl")) as replay:
        assert replay.navigate(**target) == failed
        assert replay.navigate(**target) == retried
        assert replay.report()["receipts"] == [failed, retried]


@pytest.mark.parametrize("failure", ["uv", "docker", "pipe"])
def test_transport_setup_failure_can_retry_and_replay_without_an_active_goal(tmp_path, monkeypatch, failure):
    from unittest.mock import Mock

    from examples.hei_rebot.navigation import transport

    rig, ros, session = setup(tmp_path)
    session.transport = None
    target = dict(x=0.08, y=0, yaw=0)
    process = Mock()
    with closing(session):
        with monkeypatch.context() as env:
            env.setattr(transport.shutil, "which", lambda _: None if failure == "uv" else "/uv")
            if failure == "pipe":
                process.stdin.fileno.side_effect = OSError("unavailable input")
            spawn = Mock(return_value=process, side_effect=FileNotFoundError("docker") if failure == "docker" else None)
            env.setattr(transport.subprocess, "Popen", spawn)
            failed = session.navigate(**target)
            assert failed["reason"] == "transport_unavailable" and failed["status"] == "failed"
            assert failed["stopped"] and rig.tick > 0
            session.check_released()
            if failure == "pipe":
                process.stdin.close.assert_called_once()
                process.stdout.close.assert_called_once()
                process.wait.assert_called_once()
            assert session.transport is None
        monkeypatch.setattr(transport, "Nav2", lambda grid, out: ros)
        retried = session.navigate(**target)
        assert retried["status"] == "reached"
    out = tmp_path / "replay"
    out.mkdir()
    with closing(NavigationSession(Rig(), session.config, out, replay=session.out / "navigation.jsonl")) as replay:
        assert replay.navigate(**target) == failed
        replay.check_released()
        assert replay.navigate(**target) == retried
        assert replay.report()["receipts"] == [failed, retried]


def test_first_exchange_timeout_is_not_an_unsent_goal(tmp_path):
    _, ros, session = setup(tmp_path)
    target = dict(x=0.08, y=0, yaw=0)

    def timeout(request):
        assert "target" in request
        raise TimeoutError("response lost")

    ros.exchange = timeout
    with closing(session):
        result = session.navigate(**target)
        assert result["reason"] == "transport_lost" and result["stopped"]
        with pytest.raises(ValueError, match="terminal state"):
            session.check_released()
    out = tmp_path / "replay"
    out.mkdir()
    with closing(NavigationSession(Rig(), session.config, out, replay=session.out / "navigation.jsonl")) as replay:
        assert replay.navigate(**target) == result
        with pytest.raises(ValueError, match="terminal state"):
            replay.check_released()


def test_missing_transform_retires_the_active_goal(tmp_path):
    rig, ros, session = setup(tmp_path)
    geometry = rig.geometry

    def dropped(frame, robot, *, mask_stride=1):
        camera, edges, mask, radius = geometry(frame, robot, mask_stride=mask_stride)
        return camera, edges if not rig.tick else [], mask, radius

    rig.geometry = dropped
    result = session.navigate(x=0.4, y=0, yaw=0)
    assert result["reason"] == "inconsistent_camera_tf" and result["stopped"]
    assert result["status"] == "failed" and np.linalg.norm(rig.velocity) == 0
    assert ros.frames[-1]["cancel"] and ros.frames[-1]["goal_id"] == result["receipt_id"]
    assert "pose" not in ros.frames[-1] and "clouds" not in ros.frames[-1]
    final = json.loads((session.out / "navigation.jsonl").read_text().splitlines()[-1])
    assert final["retirement"]["ros_status"] == 5
    assert final["retirement"]["goal_id"] == result["receipt_id"]
    with pytest.raises(ValueError):
        session.check_released()
    session.close()


def test_same_parking_reading_five_times_is_not_a_stop_window(tmp_path):
    rig, _, session = setup(tmp_path)
    advance = rig.advance

    def frozen_zero(command, steps):
        advance(command, steps if any(command) else 0)

    rig.advance = frozen_zero
    result = session.navigate(x=0.08, y=0, yaw=0)
    assert result["stopped"] is None and result["measured"] is None
    assert result["status"] == "failed" and result["reason"] == "stop_unconfirmed"
    with pytest.raises(ValueError):
        session.check_released()
    session.close()


@pytest.mark.parametrize("ros_status", [0, 1, 2, 3, 4, 5, 99])
def test_unknown_or_contradictory_ros_result_never_returns_ownership(tmp_path, ros_status):
    rig, ros, session = setup(tmp_path)
    ros.exchange = lambda req: dict(goal_id=req["goal_id"], status="failed", ros_status=ros_status)
    result = session.navigate(x=0.08, y=0, yaw=0)
    assert result["reason"] == "invalid_action_status" and result["stopped"]
    with pytest.raises(ValueError):
        session.check_released()
    session.close()


def test_clock_discontinuity_never_hands_back_motion(tmp_path):
    rig, ros, session = setup(tmp_path)
    advance = rig.advance

    def discontinuity(command, steps):
        advance(command, steps)
        if any(command):
            rig.tick += 2

    rig.advance = discontinuity
    assert session.navigate(x=0.1, y=0, yaw=0)["reason"] == "clock_discontinuity"
    with pytest.raises(ValueError):
        session.check_released()
    session.close()


@pytest.mark.parametrize(
    "packet",
    [
        b'{"goal_id":',
        b"\xff",
        b"[]",
        b"null",
        b'{"reason": []}',
        b'{"ros_status": {}}',
        b'{"error_code": false}',
        b'{"velocity": [NaN, 0, 0]}',
        b'{"stamp": 1e400}',
    ],
)
def test_invalid_wire_reply_is_a_connection_failure(packet):
    import os
    import time

    from examples.hei_rebot.navigation.transport import _exchange

    reader, writer = os.pipe()
    try:
        with pytest.raises(ConnectionError, match="Nav2"):
            _exchange(writer, reader, packet + b"\n", time.monotonic() + 0.5)
    finally:
        os.close(writer)
        os.close(reader)


def test_incomplete_ros_lines_and_full_pipes_obey_the_same_deadline():
    import os
    import time

    from examples.hei_rebot.navigation.transport import _exchange

    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    try:
        with pytest.raises(TimeoutError):
            _exchange(writer, reader, b"partial", time.monotonic() + 0.03)
        with pytest.raises(TimeoutError):
            _exchange(writer, reader, bytes(1_000_000), time.monotonic() + 0.03)
    finally:
        os.close(reader)
        os.close(writer)


def test_missing_initial_fix_is_archived_and_replayable(tmp_path):
    rig, ros, session = setup(tmp_path, initial=None)
    kwargs = dict(x=0.1, y=0, yaw=0)
    result = session.navigate(**kwargs)
    assert session.report()["receipts"] == [result]
    session.close()
    out = tmp_path / "replay"
    out.mkdir()
    replay = NavigationSession(Rig(), session.config, out, replay=tmp_path / "run/navigation.jsonl")
    assert replay.navigate(**kwargs)["status"] == "unavailable"
    assert replay.report()["sft_eligible"] is False
    replay.close()


def test_odometry_loss_between_camera_reads_invalidates_the_shelf_exposure(tmp_path):
    rig, ros, session = setup(tmp_path)
    try:
        session.observe(rig.capture(), {"ticks": 0}, frame_id=11)
        assert session.shelves.summary()["view"]["frame_id"] == 11
        rig.read = lambda: (None, np.zeros(3))
        result = session.navigate(x=0.1, y=0.0, yaw=0.0)
        assert result["status"] == "unavailable" and not ros.frames
        assert session.view is None and session.shelves.summary()["view"] is None
    finally:
        session.close()


@pytest.mark.parametrize("lost", [False, True])
def test_shelf_history_after_same_cell_relocalization(tmp_path, lost):
    rig, _, session = setup(tmp_path, initial=(2, 0, 0))
    with closing(session):
        frame = rig.capture()
        # Move the test rig's floor plane to the surveyed 0.65 m deck.
        frame.depth_m *= (rig.height - 0.65) / rig.height
        session.observe(frame, {"ticks": 0}, frame_id=11)
        rig.tick += 1
        assert session.shelves.summary(stamp=session.now)["shelves"][0]["history"]
        sources = ["unavailable", "front_rgbd_relocalized"] if lost else ["wheel_odometry_map"]
        sources.append("front_rgbd_map")
        calls = [dict(tool="move_base", result=dict(tracking=dict(source=source))) for source in sources]
        session.record(dict(call_results=calls))
        rig.pose[2] = np.pi
        data = session.observe(rig.capture(), {"ticks": rig.tick}, frame_id=12)
        history = data["shelf_map"]["shelves"][0]["history"]
        assert [patch["view"]["frame_id"] for patch in history] == ([] if lost else [11])


def test_survey_heading_rotates_displacement_and_sam_fit_excludes_ideal_pose(tmp_path, monkeypatch):
    rig, ros, session = setup(tmp_path, initial=(0, 0, np.pi / 2))
    rig.advance((0.1, 0.0, 0.0), 500)
    frame = rig.capture()
    frame.world_from_camera = np.eye(4)
    frame.world_from_camera[:3, 3] = [21.0, 22.0, 23.0]
    data = session.observe(frame, {"ticks": rig.tick}, frame_id=11)
    np.testing.assert_allclose(data["pose"], [0.0, 0.1, np.pi / 2], atol=1e-8)
    assert data["shelf_map"]["view"]["frame_id"] == 11
    poses = []

    def fit(exposure, region, sku):
        poses.append(exposure.world_from_camera)
        return dict(sku=sku, bottom_xyz=None)

    monkeypatch.setattr(type(frame), "locate_bottle", fit)
    session.candidates(10, "Coke375", [{}])
    session.candidates(11, "Coke375", [{}])
    assert len(poses) == 1
    np.testing.assert_allclose(poses[0][:3, 3], [0.0, 0.1, rig.height], atol=1e-8)
    np.testing.assert_array_equal(frame.world_from_camera[:3, 3], [21.0, 22.0, 23.0])
    session.record({})
    assert session.view is None
    session.close()


@pytest.mark.parametrize("classified", [False, True])
@pytest.mark.usefixtures("sku_packages")
def test_product_finds_its_surveyed_level_without_model_history(tmp_path, classified):
    from examples.hei_rebot.ari.views import Views
    from examples.hei_rebot.navigation.maps import Shelf, ShelfMap
    from examples.hei_rebot.navigation.memory import retrieve_memory
    from examples.hei_rebot.perception.client import ObjectClient
    from examples.hei_rebot.perception.spatial import Frame

    rig, _, session = setup(tmp_path, initial=(2.0, 0, 0))
    with closing(session):
        decks = [Shelf("east", i, (2.60, 0.5, z), -np.pi / 2, 1.0, 0.30, 0.35) for i, z in enumerate((0.30, 0.65), 1)]
        session.shelves = ShelfMap(session.grid.name, session.grid.revision, decks)
        # Project a cap and a visible side wall into the front depth frame. Only the
        # segmentation outline goes into candidates(). The session must infer XYZ.
        x, y = np.mgrid[-14:15:1, -14:15:1]
        disk = x**2 + y**2 <= 14**2
        cap = np.column_stack((x[disk], y[disk], np.full(disk.sum(), 210.5)))
        a, z = np.meshgrid(np.linspace(-1.4, 1.4, 45), np.linspace(38, 145, 64))
        side = np.stack((-27.5 * np.cos(a), 27.5 * np.sin(a), z), axis=-1).reshape(-1, 3)
        position = (2.725, 0.025, 0.65)
        pose, *_ = rig.geometry(None, None)
        points = (np.vstack((cap, side)) / 1000 + position - pose[:3, 3] - [2, 0, 0]) @ pose[:3, :3]
        k = np.array([[460, 0, 320], [0, 460, 240], [0, 0, 1]])
        u, v = ((points @ k.T)[:, :2] / points[:, 2:]).astype(int).T
        depth = np.zeros((480, 640), np.float32)
        depth[v, u] = points[:, 2]
        frame = Frame(np.zeros((*depth.shape, 3), np.uint8), 0, depth, k, source="rgbd")
        x0, y0, x1, y1 = map(int, (u.min(), v.min(), u.max() + 1, v.max() + 1))
        region = dict(
            box_xyxy=[x0, y0, x1, y1],
            pixel_xy=[int(u[0]), int(v[0])],
            polygon_xy=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        )
        session.observe(frame, {"ticks": 0}, frame_id=11)
        session.candidates(10, "Coke375", [region])
        assert not any(s["products"] for s in session.shelves.summary()["shelves"])
        if classified:
            # The mainland visual label agrees on Zero, not volume.
            # Only depth can support a tentative fit against the requested shape.
            label = dict(domain="beverage", sku_id="900003", sku_name="可口可乐零度瓶装500毫升", confidence=0.94)
            detector = ObjectClient(classifier=lambda *_: [label])
            detector._request = lambda rgb, prompt, **kwargs: dict(prompt=prompt, outlines=[region["polygon_xy"]])
            views = Views(None, capture=lambda _: frame, segment=detector, front_candidates=session.candidates)
            views.frame_id = 10
            views.image()
            result = views.find_object("Coke375")
            assert result["objects"][0]["match"] == "variant_only"
            (record,) = retrieve_memory(session.shelves.summary(), sku="900003")["current"]
            assert record["binding"]["status"] == "variant_only"
            assert record["binding"]["asset_sku"] is None
            assert record["classification"] == label and record["view"]["frame_id"] == 11
        else:
            session.candidates(11, "Coke375", [region])
        low, middle = session.shelves.summary()["shelves"]
        assert low["products"] == [] and middle["level"] == 2
        (product,) = middle["products"]
        assert product["sku"] == "Coke375"
        np.testing.assert_allclose(product["bottom_xyz"], position, atol=0.002)
        np.testing.assert_allclose(product["local_xyz"], [0.475, 0.125, 0.0], atol=0.002)
        session.record({})
        rig.tick += 1
        rig.pose[2] = np.pi
        away = session.observe(rig.capture(), {"ticks": 1}, frame_id=12)["shelf_map"]["shelves"][1]
        assert not away["products"]
        if classified:
            assert "classification" not in json.dumps(away)
            assert away["history"][0]["products"][0]["match"] == "variant_only"
        else:
            assert away["history"][0]["products"] == [product]


def test_session_can_reconnect_only_under_a_fresh_goal(tmp_path):
    rig, ros, session = setup(tmp_path, mode="disconnect")
    target = dict(x=0.08, y=0, yaw=0)
    first = session.navigate(**target)
    assert first["status"] == "failed"
    with pytest.raises(ValueError):
        session.navigate(**target)
    session.close()
    directory = tmp_path / "next"
    directory.mkdir()
    _, new_ros, new_session = setup(directory)
    second = new_session.navigate(**target)
    assert second["status"] == "reached"
    assert new_ros.frames[0]["goal_id"] != ros.frames[0]["goal_id"]
    new_session.close()


@pytest.mark.usefixtures("sku_packages")
def test_sku_sightings_outside_top_three_remain_searchable_without_a_cad_fit(tmp_path):
    from examples.hei_rebot.ari.views import Views
    from examples.hei_rebot.navigation.maps import Shelf, ShelfMap
    from examples.hei_rebot.navigation.memory import retrieve_memory
    from examples.hei_rebot.perception.client import ObjectClient
    from examples.hei_rebot.perception.spatial import Frame

    rig, _, session = setup(tmp_path)
    with closing(session):
        pose = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0.8], [0, 0, 0, 1]], float)
        rig.geometry = lambda frame, robot: (pose, None, None, 0.43)
        session.shelves = ShelfMap("aisle", "1", [Shelf("east", 1, (0.7, 0.5, 0.65), -np.pi / 2, 1.0, 0.3, 0.35)])
        depth = np.full((60, 100), 0.8)
        depth[:, 80:] = np.nan
        frame = Frame(
            np.zeros((60, 100, 3), np.uint8), 0, depth, [[200, 0, 50], [0, 200, 30], [0, 0, 1]], source="rgbd"
        )
        session.observe(frame, {"ticks": 0}, frame_id=1)
        zero = dict(domain="beverage", sku_id="900003", sku_name="可口可乐零度瓶装500毫升", confidence=0.96)
        original = dict(zero, sku_id="900004", sku_name="可口可乐瓶装600毫升")
        other = dict(zero, sku_id="123456789", sku_name="其他牌子绿茶")
        detector = ObjectClient(classifier=lambda *_: [zero, zero, zero, original, other])

        def segment(rgb, prompt, **kwargs):
            assert prompt == "bottle"
            return dict(
                prompt=prompt, outlines=[[[i, 10], [i + 14, 10], [i + 14, 39], [i, 39]] for i in range(0, 100, 20)]
            )

        detector._request = segment
        views = Views(None, capture=lambda _: frame, segment=detector, front_candidates=session.candidates)
        views.image()
        for _ in range(2):
            result = views.find_object("Coke375")
            assert result["count"] == 1 and "classification" not in json.dumps(result)
        snapshot = session.shelves.summary()
        assert not snapshot["shelves"][0]["products"]
        assert len(retrieve_memory(snapshot, sku="900003")["current"]) == 3
        (hit,) = retrieve_memory(snapshot, sku="900004", shelf="east")["current"]
        assert hit["bottom_xyz"] is None and hit["surface_xyz"][0] == pytest.approx(0.8)
        assert hit["classification"] == original and hit["box_xyxy"] == [60, 10, 75, 40]
        (unknown,) = retrieve_memory(snapshot, sku="123456789")["current"]
        assert unknown["surface_xyz"] is None and unknown["shelf"] is None
        assert not retrieve_memory(snapshot, sku="Coke375")["current"]
        for_policy = session.observe(frame, {"ticks": 0}, frame_id=2)
        assert "sightings" not in for_policy["shelf_map"] and "sku_id" not in json.dumps(for_policy)
        previous = retrieve_memory(session.shelves.summary(), sku="900004")
        assert not previous["current"] and previous["history"] == [hit]
        session.shelves.reset()
        assert not retrieve_memory(session.shelves.summary(), sku="900004")["history"]


def test_predicted_collision_cancels_before_velocity_and_allows_retry_after_park(tmp_path):
    from examples.hei_rebot.navigation.control import PredictedCollision

    rig, ros, live = setup(tmp_path, "canceled")

    def reject(command):
        if any(command):
            raise PredictedCollision("shelf_collision_predicted (left wrist)")
        return lambda steps: rig.advance(command, steps)

    rig.prepare = reject
    with closing(live):
        reply = live.navigate(x=0.4, y=0, yaw=0)
        assert reply["status"] == "canceled" and reply["stopped"]
        assert reply["reason"] == "shelf_collision_predicted (left wrist)"
        assert ros.frames[-1]["cancel"] and not rig.pose.any()
        live.check_released()
    replay_out = tmp_path / "replay"
    replay_out.mkdir()
    rig = Rig()
    rig.prepare = reject
    with closing(NavigationSession(rig, live.config, replay_out, replay=live.out / "navigation.jsonl")) as session:
        assert session.navigate(x=0.4, y=0, yaw=0) == reply
        session.check_released()
        assert not rig.pose.any()
    rows = [json.loads(line) for line in (live.out / "navigation.jsonl").read_text().splitlines()]
    blocked = next(row["response"] for row in rows if "motion_risk" in (row.get("response") or {}))
    blocked.update(raw_wall_age_ms=160, advance_cpu_ms=0, other_wall_ms=160)
    expired = tmp_path / "expired.jsonl"
    expired.write_text("".join(json.dumps(row) + "\n" for row in rows))
    modified = tmp_path / "modified"
    modified.mkdir()
    with closing(NavigationSession(Rig(), live.config, modified, replay=expired)) as session:
        with pytest.raises(ValueError, match="No valid velocity"):
            session.navigate(x=0.4, y=0, yaw=0)
