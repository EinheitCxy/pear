from math import pi

import pytest

from examples.hei_rebot.navigation.control import VelocityLease, host_action, receipt
from examples.hei_rebot.navigation.params import CONTROLLER_HZ, parameters
from examples.hei_rebot.navigation.streams import TwistStream
from examples.hei_rebot.robot import driver
from examples.hei_rebot.robot.channels import CHANNELS, VELOCITIES, world_velocity

MOVE = (0.12, -0.06, pi / 12)
ZERO = (0.0, 0.0, 0.0)


def test_goal_waits_for_both_costmaps_to_process_the_new_footprint():
    from examples.hei_rebot.navigation.streams import FootprintStream

    sync = FootprintStream()
    square = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
    both = {"global": square, "local": square}
    sync.expect(4.0, both)
    for stamp in (3.8, 3.9, 4.0, 4.05, 4.1, 4.2, 4.3):
        sync.track(stamp, (0.0, 0.0, 0.0))
    for stamp in (3.8, 3.9):
        sync.observe("global", stamp, square)
    for stamp in (4.0, 4.1):
        sync.observe("local", stamp, square)
    assert not sync.ready
    sync.observe("global", 4.0, square)
    sync.observe("global", 4.0, square)
    assert not sync.ready
    sync.observe("global", 4.1, square[:3])
    sync.observe("global", 4.05, square)
    sync.observe("global", 4.2, square)
    assert not sync.ready
    sync.observe("global", 4.3, square)
    assert sync.ready
    sync.expect(4.4, both)
    assert not sync.ready


def test_same_radius_and_diagonal_do_not_confirm_a_stale_arm_outline():
    from examples.hei_rebot.navigation.params import padded, polygon
    from examples.hei_rebot.navigation.streams import FootprintStream

    sync = FootprintStream()
    circle = polygon(0.7)
    smaller = polygon(0.5)
    smaller[0] = circle[0]
    stale = polygon(0.5)
    stale[8] = circle[8]
    sync.expect(2.0, {"global": padded(circle), "local": padded(smaller)})

    def published(shape):
        return [(3.0 - y, -0.2 + x) for x, y in padded(shape)]

    for stamp in (2.0, 2.1, 2.2, 2.3):
        sync.track(stamp, [3.0, -0.2, pi / 2])
        sync.observe("global", stamp, published(circle))
        sync.observe("local", stamp, published(stale if stamp < 2.2 else smaller))
        assert sync.ready == (stamp == 2.3)
    sync.observe("local", 2.4, published(smaller))  # No measured transform at 2.4.
    assert not sync.ready
    assert padded([(0.0, -0.1)]) == [(0.0, -0.11)]


def test_future_footprint_stamp_cannot_poison_later_valid_updates():
    from examples.hei_rebot.navigation.params import polygon
    from examples.hei_rebot.navigation.streams import FootprintStream

    stream = FootprintStream()
    outline = polygon(0.46)
    stream.expect(0.0, {"global": outline, "local": outline})
    stream.track(0.0, [0.0, 0.0, 0.0])
    stream.observe("local", 100.0, outline)
    for stamp in (0.1, 0.2):
        stream.track(stamp, [0.0, 0.0, 0.0])
        for name in ("global", "local"):
            stream.observe(name, stamp, outline)
    assert stream.ready


def test_mppi_predicts_full_single_axis_motion_but_smooths_combined_wheel_commands():
    config = parameters(0.43, 0.43)
    model = config["controller_server"]["ros__parameters"]["FollowPath"]
    smoother = config["velocity_smoother"]["ros__parameters"]
    assert not model["open_loop"]
    for i, axis in enumerate(("ax", "ay", "az")):
        acceleration = list(ZERO)
        acceleration[i] = model[axis + "_max"]
        assert driver.peak_wheel_speed(acceleration) == pytest.approx(driver.chassis_max_wheel_accel_rad_s2)
        if axis != "az":
            assert model[axis + "_min"] == -acceleration[i]
    assert smoother["max_accel"] == [0.30, 0.30, 0.4]
    assert smoother["max_decel"] == [-v for v in smoother["max_accel"]]
    assert driver.peak_wheel_speed(smoother["max_accel"]) <= driver.chassis_max_wheel_accel_rad_s2
    assert driver.peak_wheel_speed(smoother["max_velocity"]) <= driver.chassis_max_wheel_speed_rad_s


def test_smoother_uses_the_consumed_command_even_if_a_newer_raw_is_already_observed():
    stream = TwistStream(CONTROLLER_HZ)
    assert stream.raw(0.0, MOVE) is None
    stream.now = 0.266
    stream.reset(0.052)
    assert stream.raw(0.050, MOVE) is None
    old = stream.raw(0.066, MOVE)
    new = stream.raw(0.100, ZERO)
    assert old and new and old != new
    stream.smooth(0.100, MOVE, old)
    assert stream.latest == dict(stamp=0.1, velocity=MOVE, raw_stamp=0.066, raw_velocity=MOVE, raw_id=old)
    stream.smooth(0.100, ZERO, new)
    assert stream.latest["raw_id"] == old  # duplicate smoother publication
    stream.smooth(0.134, ZERO, new)
    assert stream.latest["raw_stamp"] == 0.100
    stream.smooth(0.166, MOVE, old)
    assert stream.latest is None and stream.unmatched
    stream.reset(0.200)
    current = stream.raw(0.200, MOVE)
    stream.smooth(0.200, ZERO, new)
    assert current != new and stream.unmatched and stream.latest is None
    stream.smooth(0.234, MOVE, current)
    assert stream.latest["raw_id"] == current and not stream.unmatched
    stream.reset()
    stream.smooth(0.266, MOVE, current)
    assert not stream.ready(0.266) and stream.latest is None


def test_unknown_and_future_inputs_cannot_extend_a_smoother_lease():
    stream = TwistStream(CONTROLLER_HZ)
    stream.reset(0)
    stream.now = 1.0
    ids = [stream.raw(i / 10, MOVE) for i in range(10)]
    for stamp, source in ((0.7, ids[0]), (0.8, ids[-1]), (0.9, "missing")):
        stream.smooth(stamp, MOVE, source)
        assert stream.latest is None and stream.unmatched
    stream.smooth(1.0, MOVE, ids[-1])
    assert stream.latest["raw_stamp"] == 0.9 and not stream.unmatched


@pytest.mark.parametrize("stream_kind", ["raw", "smooth"])
def test_future_velocity_invalidates_old_pair_without_blocking_fresh_zero(stream_kind):
    stream = TwistStream(CONTROLLER_HZ)
    stream.reset(0)
    stream.now = 0.0
    old = stream.raw(0.0, MOVE)
    stream.smooth(0.0, MOVE, old)
    assert stream.latest["velocity"] == MOVE
    stream.now = 0.034
    if stream_kind == "raw":
        assert stream.raw(100.0, MOVE) is None
    else:
        stream.smooth(100.0, MOVE, old)
    assert stream.latest is None and stream.unmatched
    stream.now = 0.066
    stream.smooth(0.066, MOVE, old)
    assert stream.latest is None and stream.unmatched
    token = stream.raw(0.066, ZERO)
    assert token
    stream.now = 0.1
    stream.smooth(0.100, ZERO, token)
    assert stream.latest["velocity"] == ZERO and not stream.unmatched


def test_do_not_advance_clock_ahead_of_the_second_mppi_update_in_a_100ms_window():
    stream = TwistStream(CONTROLLER_HZ)
    stream.reset(0)
    stream.now = 0.134
    first = stream.raw(0, MOVE)
    stream.smooth(0.034, MOVE, first)
    assert stream.ready(0.034)
    assert not stream.ready(0.066)
    stream.smooth(0.066, MOVE, first)
    assert not stream.ready(0.066)
    second = stream.raw(0.066, MOVE)
    assert stream.ready(0.066)
    stream.smooth(0.100, MOVE, second)
    assert not stream.ready(0.100)
    third = stream.raw(0.100, MOVE)
    assert stream.ready(0.100)
    stream.smooth(0.134, MOVE, third)
    assert stream.ready(0.134)


@pytest.mark.parametrize(
    "yaw, expected",
    [(0, MOVE), (pi / 2, (0.06, 0.12, pi / 12)), (-pi / 2, (-0.06, -0.12, pi / 12))],
)
def test_body_twist_preserves_all_position_targets_and_rotates_once(yaw, expected):
    previous = {k: -0.01 * i for i, k in enumerate(CHANNELS, 1)}
    original = previous.copy()
    command = host_action(previous, MOVE)
    assert tuple(command) == CHANNELS
    assert command == {**original, "x.vel": -0.12, "y.vel": 0.06, "theta.vel": 0.5}
    assert world_velocity(command, yaw=yaw) == pytest.approx(expected)
    assert host_action(command, ZERO) == {**original, **dict.fromkeys(VELOCITIES, 0)}
    assert previous == original


def test_diagonal_velocity_and_turn_are_limited_in_body_si_before_host_conversion():
    lease = VelocityLease()
    lease.start("a", 0)
    fast = (0.3, -0.4, -pi)
    assert lease.update("a", stamp=0, raw_stamp=0, velocity=fast, now=0)
    assert lease.sample(0) == pytest.approx((0.18, -0.24, -pi / 6))
    command = host_action(dict.fromkeys(CHANNELS, 0), fast)
    assert [command[k] for k in VELOCITIES] == pytest.approx((-0.18, 0.24, -1))


def test_30hz_host_samples_latest_of_phase_shifted_20hz_commands():
    lease = VelocityLease()
    lease.start("a", 0)
    assert lease.sample(0) == ZERO
    # One 1/120 s tick of phase lag gives one slow and two fast samples per 0.1 s.
    speeds = []
    for tick in range(1, 121):
        t = tick / 120
        if tick % 6 == 1:
            v = 0.1 if tick % 12 == 1 else 0.2
            assert lease.update("a", stamp=t, raw_stamp=t, velocity=(v, 0, 0), now=t)
        if tick % 4 == 0:
            speeds.append(lease.sample(t)[0])
    assert speeds == [0.1, 0.2, 0.2] * 10
    assert sum(speeds) / 30 == pytest.approx(1 / 6)


def test_resampling_or_fresh_smoother_stamp_cannot_extend_raw_deadline():
    lease = VelocityLease()
    lease.start("a", 0)
    assert lease.update("a", stamp=0.02, raw_stamp=0, velocity=MOVE, now=0.02)
    assert lease.sample(0.1) == MOVE
    assert lease.update("a", stamp=0.12, raw_stamp=0, velocity=MOVE, now=0.12)
    assert lease.sample(0.149) == MOVE
    assert lease.sample(0.15) == ZERO
    assert not lease.update("a", stamp=0.16, raw_stamp=0, velocity=MOVE, now=0.16)
    assert lease.sample(0.16) == ZERO


def test_duplicate_unordered_future_and_pre_goal_packets_cannot_replace_valid_output():
    lease = VelocityLease()
    lease.start("a", 1.0)
    assert not lease.update("a", stamp=1.01, raw_stamp=0.99, velocity=MOVE, now=1.02)
    assert lease.sample(1.02) == ZERO
    assert lease.update("a", stamp=1.05, raw_stamp=1.03, velocity=MOVE, now=1.06)
    for stamp, raw in ((1.05, 1.04), (1.04, 1.04), (1.06, 1.02), (1.08, 1.07), (1.06, 1.07)):
        assert not lease.update("a", stamp=stamp, raw_stamp=raw, velocity=ZERO, now=1.07)
    assert lease.sample(1.07) == MOVE


def test_single_writer_must_revoke_then_confirm_stop_before_next_goal():
    lease = VelocityLease()
    assert lease.sample(0) == ZERO
    assert not lease.update("a", stamp=0, raw_stamp=0, velocity=MOVE, now=0)
    lease.start("a", 0)
    assert lease.update("a", stamp=0, raw_stamp=0, velocity=MOVE, now=0)
    with pytest.raises(RuntimeError):
        lease.start("b", 0)
    with pytest.raises(RuntimeError):
        lease.release()
    lease.revoke()
    assert lease.sample(0.01) == ZERO
    assert not lease.update("a", stamp=0.02, raw_stamp=0.02, velocity=MOVE, now=0.02)
    with pytest.raises(RuntimeError):
        lease.start("b", 0.02)
    lease.release()
    lease.start("b", 0.03)
    assert not lease.update("a", stamp=0.04, raw_stamp=0.04, velocity=MOVE, now=0.04)
    assert lease.sample(0.04) == ZERO
    assert lease.update("b", stamp=0.04, raw_stamp=0.04, velocity=MOVE, now=0.04)
    assert lease.sample(0.04) == MOVE


@pytest.mark.parametrize("when", [1.02, float("nan")])
def test_clock_discontinuity_revokes_goal_even_if_time_recovers(when):
    lease = VelocityLease()
    lease.start("a", 1)
    assert lease.update("a", stamp=1, raw_stamp=1, velocity=MOVE, now=1)
    assert lease.sample(1.03) == MOVE
    assert lease.sample(when) == ZERO
    assert not lease.update("a", stamp=1.04, raw_stamp=1.04, velocity=MOVE, now=1.04)
    assert lease.sample(1.04) == ZERO


@pytest.mark.parametrize("invalid", [True, "0", None, float("inf"), float("nan"), pytest.param(10**310, id="overflow")])
def test_packets_require_finite_real_times_and_velocity(invalid):
    lease = VelocityLease()
    with pytest.raises(ValueError):
        lease.start("a", invalid)
    lease.start("a", 0)
    bad = (0, invalid, 0)
    for stamp, raw, v in ((invalid, 0, MOVE), (0, invalid, MOVE), (0, 0, bad), (0, 0, MOVE[:2])):
        assert not lease.update("a", stamp=stamp, raw_stamp=raw, velocity=v, now=0)
        assert lease.sample(0) == ZERO
    with pytest.raises(ValueError):
        host_action(dict.fromkeys(CHANNELS, 0), bad)


def test_receipt_uses_target_minus_stopped_pose_and_shortest_signed_angle():
    result = receipt(
        receipt_id="goal-7",
        target=(0.31, 0.08, pi - 0.02),
        measured=(0.3, 0.1, -pi + 0.01),
        stopped=True,
        status="reached",
        reason=None,
    )
    assert result == {
        "receipt_id": "goal-7",
        "target": [0.31, 0.08, pi - 0.02],
        "frame": "map",
        "measured": [0.3, 0.1, -pi + 0.01],
        "error": pytest.approx([0.01, -0.02, -0.03]),
        "stopped": True,
        "status": "reached",
        "reason": None,
    }


@pytest.mark.parametrize(
    "pose, stopped, status, reason",
    [
        ((0.04, 0, 0.05), True, "reached", None),
        ((0.03, 0.03, 0), True, "failed", "outside_tolerance"),
        ((0, 0, 0.05001), True, "failed", "outside_tolerance"),
        (None, True, "failed", "pose_unavailable"),
        (ZERO, False, "failed", "stop_unconfirmed"),
        (ZERO, None, "failed", "stop_unconfirmed"),
    ],
)
def test_action_success_requires_measured_rest_and_both_tolerances(pose, stopped, status, reason):
    result = receipt(receipt_id=1, target=ZERO, measured=pose, stopped=stopped, status="reached", reason=None)
    assert (result["status"], result["reason"]) == (status, reason)
    assert result["stopped"] is stopped
    if pose is None or not stopped:
        assert result["measured"] is result["error"] is None
    else:
        assert result["measured"] == list(pose)
        assert result["error"] == pytest.approx([-v for v in pose])


@pytest.mark.parametrize("status", ["canceled", "unavailable", "failed"])
def test_in_tolerance_pose_cannot_override_action_failure(status):
    result = receipt(receipt_id=1, target=ZERO, measured=ZERO, stopped=True, status=status, reason="lost_tf")
    assert (result["status"], result["reason"]) == (status, "lost_tf")


@pytest.mark.parametrize(
    "invalid",
    [
        dict(stopped=1),
        dict(status="moved"),
        dict(target=(0, "0", 0)),
        dict(measured=(True, 0, 0)),
        dict(measured=(float("nan"), 0, 0)),
        dict(measured=(0, 0)),
        dict(measured=(0, None, 0), stopped=False),
        dict(target=(1e308, 0, 0), measured=(-1e308, 0, 0)),
    ],
)
def test_invalid_measurement_is_not_a_navigation_success(invalid):
    kwargs = dict(receipt_id=1, target=ZERO, measured=ZERO, stopped=True, status="reached", reason=None)
    with pytest.raises(ValueError):
        receipt(**(kwargs | invalid))
