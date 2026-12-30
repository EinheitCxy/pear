"""The student must get the same public measurements from prompts and tool calls."""

import json
from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("pyrualean")
pytest.importorskip("rpent")
pytest.importorskip("hei_robot_mujoco_physics_scene")

from examples.hei_rebot.agent import Agent
from examples.hei_rebot.perception.camera import CAMERAS
from examples.hei_rebot.perception.spatial import capture_sim_rgbd
from examples.hei_rebot.restocking.decision import Decisions
from examples.hei_rebot.robot.grasps import propose_grasps
from examples.hei_rebot.sim import STATE_NAMES


class Inputs:
    restock = mobile = True
    tabletop = False
    task = "hidden target hei_object_stock_Coke375_7"
    ticks = 42
    sku = "Coke375"
    episode = {"seed": 42, "sku": sku}
    source_index = 0
    slot = (0.535, 0.13)
    claim = None
    secret = "hidden object position"

    def __init__(self):
        self.sim = self
        self.decisions = Decisions()

    def state(self):
        return dict(
            ticks=self.ticks,
            names=list(STATE_NAMES),
            measured=[0.25] * 18,
            target=[0.5] * 18,
            base_xyyaw=[1.0, 2.0, 3.0],
            arms={side: {"xyz": [1, 2, 3]} for side in ("left", "right")},
            restock=dict(object_mm=self.secret, pads=2, shelf_support=True),
        )

    def rgb(self, camera):
        return np.zeros((6, 8, 3), dtype=np.uint8)

    propose_grasps = staticmethod(propose_grasps)


def fixture_observation(agent):
    """Test the serializer on synthetic inputs without opening a live model connection."""
    assert isinstance(agent.sim, Inputs)
    student = agent.bridge.student
    body = agent._format_observation(student.order, student.state())
    # The frozen archive format included an empty notes field. Live observations omit it.
    text = body["messages"][1]["content"][0]
    text["text"] = json.dumps(dict(json.loads(text["text"]), reviewed_notes=""), separators=(",", ":"))
    return body


def observe(agent):
    body = fixture_observation(agent)
    content = body["messages"][1]["content"]
    assert sum(part["type"] == "image" for part in content) == 3
    return body["messages"][0]["content"], json.loads(content[0]["text"])


@pytest.mark.parametrize("thinking,expected", [(True, 5120), (False, 512)])
def test_online_loop_archives_the_same_output_limit_sent_to_the_model(tmp_path, thinking, expected):
    from examples.hei_rebot.restocking.online import interact

    sim = Inputs()
    sim.failure = None
    agent = Agent(sim)

    def policy(body):
        assert body["max_tokens"] == expected
        assert body.get("answer_reserve") == (512 if thinking else None)
        sim.failure = "end of test"
        return "print(robo.get_planogram())"

    policy.thinking = thinking
    stub = SimpleNamespace(
        sim=sim,
        bridge=SimpleNamespace(student=SimpleNamespace(sensors=object())),
        history=agent.history,
        request=lambda: fixture_observation(agent),
        execute=agent.execute,
    )
    interact(stub, policy, tmp_path)
    assert json.loads((tmp_path / "requests.jsonl").read_text())["max_tokens"] == expected
    assert json.loads((tmp_path / "requests.jsonl").read_text()).get("answer_reserve") == (512 if thinking else None)


def test_student_only_receives_public_work_order_motors_and_rgb():
    sim = Inputs()
    agent = Agent(sim)
    prompt, data = observe(agent)
    assert "robo.propose_grasps" in prompt and "robo.move_delta" in prompt
    assert "Compare left_wrist and right_wrist separately" in prompt and "cardboard rim" in prompt
    assert "last_reach_mm" in prompt and "target_error_mm" in prompt
    assert "BOTH arm mounts and the front camera" in prompt and "Raising height_mm toward 0" in prompt
    assert "No imports" in prompt and "f-strings" in prompt and "+ - * /" in prompt
    assert "-4.5 rad open" in prompt and "0 rad closed" in prompt
    assert data["task"] == dict(
        task="restock",
        sku="Coke375",
        quantity=1,
        product="Coca-Cola Zero Cola 375ml",
        package_height_m=0.2105,
        max_diameter_mm=59.0,
        source="floor carton",
    )
    assert "recall" in agent.cells.tools and "robo.recall" in prompt
    assert not {"tune_segment", "execute_segment", "segment", "locate"} & set(agent.cells.tools)
    assert {"find_object", "pixel_to_world"} <= set(agent.cells.tools)
    assert "robo.segment(" not in prompt and "robo.locate(" not in prompt
    assert "robo.find_object(" in prompt and "robo.pixel_to_world(" in prompt
    assert "SAM 3.1" in prompt and "rgb_query_rank" not in prompt
    assert data["depth_sources"] == dict.fromkeys(CAMERAS, "none")
    assert "propose_grasps" in agent.cells.tools
    assert set(data["robot"]) == {"ticks", "names", "measured", "target"}
    assert data["robot"]["measured"] != data["robot"]["target"]
    receipt = agent.execute("s = robo.state()")
    assert receipt["call_results"][0]["result"] == data["robot"] == agent.cells._locals["s"]
    assert "hidden" not in json.dumps([prompt, data, receipt, agent.bridge.ledger.records[-1].to_dict()])
    previous = fixture_observation(agent)
    sim.secret = "another hidden value"
    sim.slot = (0.535, -0.12)
    sim.source_index = 11
    assert fixture_observation(agent) == previous
    assert agent.execute('p=robo.tune_segment(segment="approach")')["exception"]
    assert not agent.execute('p=robo.propose_grasps(sku="Coke375", bottom_xyz=[0,0,0])')["exception"]
    _, after = observe(agent)
    assert after["prior"][0]["result"] == agent.cells._locals["p"]


@pytest.fixture
def front_rgbd():
    sim = Inputs()
    sim.renderer = Mock()
    sim.renderer.render.return_value = np.ones((6, 8))
    sim.model = SimpleNamespace(
        camera={name: SimpleNamespace(id=i) for i, name in enumerate(CAMERAS)}.__getitem__,
        cam_fovy=[90, 60, 80],
        stat=SimpleNamespace(extent=2.0),
        vis=SimpleNamespace(map=SimpleNamespace(zfar=5.0)),
    )
    sim.data = SimpleNamespace(cam_xpos=np.array([[1.0, 2.0, 3.0]]), cam_xmat=np.eye(3).reshape(1, 9))
    sim.capture_frame = partial(capture_sim_rgbd, sim)
    return sim


def test_policy_explains_world_travel_and_nominal_vertical_reach_from_hei_links():
    from examples.hei_rebot.restocking.decision import student_prompt
    from examples.hei_rebot.robot.arm_fk import _chains

    prompt = student_prompt(grasps=True)
    assert "dx=d*fx" in prompt and "dy=d*fy" in prompt
    assert "passed/total" in prompt and "0.543 m" in prompt
    assert "passed/total" not in student_prompt(grasps=False)
    for _, links, pad in _chains().values():
        # Vertical J1 and pad axes allow only their horizontal offsets to add to the span.
        (j1, axis), (j2, _), (j3, _), (j4, _), (j5, wrist_axis), (j6, _) = links
        assert j1[:3, :3] @ axis == pytest.approx([0, 0, 1])
        radius = np.linalg.norm(j1[:2, 3]) + np.linalg.norm((j1[:3, :3] @ j2[:3, 3])[:2])
        radius += np.linalg.norm(j3[:3, 3]) + np.linalg.norm(j4[:3, 3])
        # J2-J4 pitch about parallel axes. J5 rotates the forearm X axis
        # toward horizontal Y. It cannot make its vertical component larger.
        for origin, _ in links:
            np.testing.assert_allclose(origin[:3, :3], np.eye(3), atol=1e-9)
        np.testing.assert_allclose(np.abs([a for _, a in links[1:4]]), [[0, 1, 0]] * 3)
        np.testing.assert_allclose(np.abs(wrist_axis), [0, 0, 1])
        np.testing.assert_allclose(np.abs(links[5][1]), [1, 0, 0])
        assert abs(pad[0, 2]) > 0.99999
        # Bound both position and angle conservatively using the IK residual.
        from examples.hei_rebot.robot.arm_fk import IK_TOLERANCE_M, ROTATION_WEIGHT_M

        tilt = IK_TOLERANCE_M / ROTATION_WEIGHT_M + np.linalg.norm(pad[1:3, 2])
        offset = j6[:3, 3]
        axial = wrist_axis * (wrist_axis @ offset)
        wrist = j5[:3, 3] + axial
        radius += np.linalg.norm(wrist[1:]) + abs(wrist[0]) * tilt + np.linalg.norm(offset - axial)
        radius += np.linalg.norm(pad[1:3, 3]) + abs(pad[0, 3]) * tilt + IK_TOLERANCE_M
        assert 0.542 < radius <= 0.543
        # Without an orientation constraint bound the total link lengths,
        # combining the fixed J5 offset and axial part of the next link.
        from examples.hei_rebot.robot.arm_fk import PAD_SPAN_MM

        general = sum(np.linalg.norm(p[:2, 3]) for p in (j1, j2))
        general += sum(np.linalg.norm(p[:3, 3]) for p in (j3, j4, pad))
        general += np.linalg.norm(wrist) + np.linalg.norm(offset - axial) + IK_TOLERANCE_M
        assert (PAD_SPAN_MM - 1) / 1000 < general <= PAD_SPAN_MM / 1000


def test_arm_fk_uses_encoder_angles_and_front_calibration_only(front_rgbd):
    from examples.hei_rebot.restocking.samples import _public_sensors

    assert observe(Agent(Inputs()))[1]["sensors"]["arm_fk"] is None
    state = front_rgbd.state()
    state["target"][:] = state["measured"]
    front_rgbd.state = lambda: state
    agent = Agent(front_rgbd)
    body = fixture_observation(agent)
    blocks = body["messages"][1]["content"]
    payload = json.loads(blocks[0]["text"])
    hands = payload["sensors"]["arm_fk"]
    assert set(hands) == {"left", "right"}
    for hand in hands.values():
        assert hand["target_error_mm"] == [0, 0, 0]
        assert np.linalg.norm(hand["approach_axis"]) == pytest.approx(1, abs=1e-4)
    verify = partial(_public_sensors, blocks=blocks, sources=payload["depth_sources"], robot=payload["robot"])
    assert verify(payload["sensors"])
    spoof = deepcopy(payload["sensors"])
    spoof["arm_fk"]["left"]["slot_xyz"] = [1, 2, 3]
    assert not verify(spoof)
    assert not verify(dict(payload["sensors"], arm_fk=None))
    state["arms"]["right"]["xyz"] = [999, 999, 999]
    assert observe(agent)[1]["sensors"]["arm_fk"] == hands
    state["target"][1] += 0.3
    moved = observe(agent)[1]["sensors"]["arm_fk"]
    assert moved["left"] == hands["left"]
    assert moved["right"]["pad_xyz"] == hands["right"]["pad_xyz"]
    assert np.linalg.norm(moved["right"]["target_error_mm"]) > 1
    front_rgbd.data.cam_xpos[0, 0] += 0.1
    shifted = observe(agent)[1]["sensors"]["arm_fk"]
    for side in hands:
        assert np.subtract(shifted[side]["pad_xyz"], moved[side]["pad_xyz"]) == pytest.approx([0.1, 0, 0])
        assert shifted[side]["target_error_mm"] == moved[side]["target_error_mm"]


@pytest.mark.parametrize(
    "tool,goal", [("move_pose", {"xyz": [0.017, -0.647, 0.28546]}), ("move_delta", {"dxyz": [0, 0, -0.065]})]
)
def test_reach_feedback_compares_exposures_and_includes_mount_motion(tool, goal):
    from examples.hei_rebot.restocking.context import EpisodeContext

    context = EpisodeContext()

    def observe_hand(tick, point):
        sensors = dict(base_from_start_m_rad=None, arm_fk={"right": {"pad_xyz": point}} if point else None)
        return context.observe(["f", "l", "r"], dict(ticks=tick, measured=[0], target=[0]), sensors)

    def record(*tools):
        calls = [dict(tool=t, arguments=dict(arm="right", **goal), result=dict(status="moved")) for t in tools]
        context.record(dict(code="action", feedback=dict(exception=None, call_results=calls)))

    assert observe_hand(13410, [0.0173, -0.6478, 0.3551])["last_reach_mm"] is None
    record(tool)
    data = observe_hand(13834, [0.0362, -0.6684, 0.3504])
    assert data == observe_hand(13834, [0.0362, -0.6684, 0.3504])
    track = data["last_reach_mm"]
    assert (track["arm"], track["from_tick"], track["to_tick"]) == ("right", 13410, 13834)
    assert track["measured"] == [18.9, -20.6, -4.7]
    assert track["requested"] == ([-0.3, 0.8, -69.64] if tool == "move_pose" else [0, 0, -65])
    assert track["error"] == ([-19.2, 21.4, -64.94] if tool == "move_pose" else [-18.9, 20.6, -60.3])
    record(tool, tool)
    assert observe_hand(14200, [0.03, -0.66, 0.36])["last_reach_mm"] is None
    record(tool)
    assert observe_hand(15000, None)["last_reach_mm"] is None
    record(tool)
    assert observe_hand(15200, [0.03, -0.67, 0.35])["last_reach_mm"] is None


def test_gap_and_pad_history_is_anchored_after_a_close_never_a_holding_verdict():
    from examples.hei_rebot.restocking.context import EpisodeContext

    context = EpisodeContext()

    def view(tick, left, gap):
        hands = {"left": {"pad_xyz": left}, "right": {"pad_xyz": [0.2, 0.1, 0.5]}} if left else None
        gaps = dict(left=dict(measured=gap), right=dict(measured=0))
        s = dict(arm_fk=hands, gripper_gap_mm=gaps, base_from_start_m_rad=None)
        return context.observe(["f", "l", "r"], dict(ticks=tick, measured=[0], target=[0]), s)["since_close_mm"]

    def cell(*commands):
        calls = [
            dict(tool=tool, arguments=dict(arm=arm, gripper=grip), result=dict(status=status))
            for tool, arm, grip, status in commands
        ]
        context.record(dict(code="action", feedback=dict(exception=None, call_results=calls)))

    start = [0.0228, -0.5531, 0.2235]
    end = [0.0241, -0.5487, 0.4223]
    assert view(29607, start, 72) == {}
    cell(("set_gripper", "left", 1, "moved"))
    assert view(30157, start, 29.65)["left"]["pad_travel"] == [0, 0, 0]
    assert view(30200, end, 29.53)["left"]["from_tick"] == 30157
    for _ in range(7):
        cell()
        view(30412, start, 29.53)
    cell(("set_gripper", "left", 0, "moved"), ("move_pose", "right", 1, "moved"))
    result = view(31319, end, 29.49)
    assert result == view(31319, end, 29.49)
    assert result["left"] == dict(
        after_turn=1, from_tick=30157, to_tick=31319, gap_then=29.65, gap_now=29.49, pad_travel=[1.3, 4.4, 198.8]
    )
    assert result["right"]["gap_then"] == 0
    cell(("set_gripper", "left", 1, "moved"))
    still_closed = view(31320, end, 29.49)["left"]
    assert still_closed["from_tick"] == 30157
    assert still_closed["pad_travel"] == [1.3, 4.4, 198.8]
    cell(("move_pose", "left", -1, "execution_failed"))
    assert view(31320, end, 29.49)["left"]["from_tick"] == 30157
    cell(("set_gripper", "left", -1, "moved"))
    assert set(view(31580, end, 72)) == {"right"}
    cell(("set_gripper", "left", 1, "moved"))
    assert view(32010, None, None) == {}
    assert "left" not in view(32020, end, 29.4)
    cell()
    assert "left" not in view(32100, end, 29.4)


@pytest.mark.parametrize(
    "response",
    [
        "missed",
        "delayed",
        "opened",
        "before_reclose",
        "during_reclose",
        "after_reclose",
        "no_response",
        "arm_motion",
        "state_before_lift",
        "state_no_change",
    ],
)
def test_open_without_encoder_travel_does_not_erase_the_close_baseline(response):
    from examples.hei_rebot.restocking.context import EpisodeContext
    from examples.hei_rebot.restocking.odometry import tracking
    from examples.hei_rebot.robot.gripper import RADIUS, TRAVEL_RAD

    ctx = EpisodeContext()

    def send(grip, before, after, tick, arm_motion=False):
        target = -TRAVEL_RAD if grip == -1 else 0.0
        prefix = [0.0] * 6 if arm_motion else []
        endpoints = [[*prefix, -gap / (2000 * RADIUS)] for gap in (before, after)]
        source = "arm_encoder_rad" if arm_motion else "gripper_encoder_rad"
        track = tracking(source, [*prefix, target - endpoints[0][-1]], *endpoints)
        result = dict(status="moved", tracking=track)
        if grip == 1:
            result["close_sample"] = dict(tick=tick, gap_mm=after, pad_xyz=[0, 0, 0.3])
        return dict(
            tool="move_pose" if arm_motion else "set_gripper", arguments=dict(arm="right", gripper=grip), result=result
        )

    def record(*calls):
        ctx.record(dict(code="pass", feedback=dict(exception=None, call_results=list(calls))))

    def sample(tick, gap):
        robot = dict(ticks=tick, measured=[0], target=[0])
        sensors = dict(
            base_from_start_m_rad=None,
            arm_fk={"right": dict(pad_xyz=[0.0, 0.0, 0.4])},
            gripper_gap_mm={"right": dict(measured=gap)},
        )
        return ctx.observe(["f", "l", "r"], robot, sensors)["since_close_mm"]

    record(send(1, 72, 29, 570))
    sample(570, 29)
    pulse = send(-1, 29, 72 if response == "opened" else 29, 580, arm_motion=response == "arm_motion")
    if response == "delayed":
        record(pulse)
        assert sample(580, 29)["right"]["from_tick"] == 570
        record()
        assert not sample(600, 32)
        return
    if response in ("state_before_lift", "state_no_change"):
        from examples.hei_rebot.robot.channels import CHANNELS, GRIPPER_INDEX

        record(pulse, send(1, 29, 29, 590))
        assert sample(590, 29)["right"]["from_tick"] == 570
        measured = [0.0] * len(CHANNELS)
        gap = 36 if response == "state_before_lift" else 29
        measured[GRIPPER_INDEX["right"]] = -gap / (2000 * RADIUS)
        state = dict(ticks=610, names=list(CHANNELS), measured=measured, target=[0.0] * len(CHANNELS))
        record(
            dict(tool="state", result=state, arguments={}),
            dict(tool="set_lift", arguments=dict(height_mm=-100), result=dict(status="moved")),
        )
        if response == "state_before_lift":
            assert not sample(1160, 29)
        else:
            assert sample(1160, 32)["right"]["from_tick"] == 570
        return
    if response in ("after_reclose", "no_response"):
        record(pulse, send(1, 29, 29, 590))
        assert sample(590, 29)["right"]["from_tick"] == 570
        record()
        if response == "after_reclose":
            assert not sample(610, 36)
            record(send(1, 36, 32, 1160))
            measurement = sample(1160, 32)["right"]
            assert measurement["from_tick"] == 1160 and measurement["gap_then"] == 32
        else:
            assert sample(610, 29)["right"]["from_tick"] == 570
            record()
            # A later passive change cannot confirm the short command forever.
            assert sample(1160, 32)["right"]["from_tick"] == 570
        return
    if response == "during_reclose":
        record(pulse, send(1, 29, 36, 1130))
        measurement = sample(1130, 36)["right"]
        assert measurement["from_tick"] == 1130 and measurement["gap_then"] == 36
        return
    opened = response in ("opened", "before_reclose")
    record(pulse, send(1, 72 if opened else 29, 29, 1130))
    measurement = sample(1130, 29)["right"]
    assert measurement["from_tick"] == (1130 if opened else 570)
    assert measurement["pad_travel"][2] == 100


@pytest.mark.parametrize("angle", [-0.002812501, -1.812812501])
def test_angle_rounding_alone_cannot_clear_the_closed_hand_history(angle):
    from examples.hei_rebot.restocking.context import EpisodeContext
    from examples.hei_rebot.restocking.odometry import _gap_mm
    from examples.hei_rebot.robot.gripper import TRAVEL_RAD

    gap = _gap_mm(angle)
    context = EpisodeContext()

    def step(tick, command, z):
        tracking = dict(requested=[round((-TRAVEL_RAD if command == -1 else 0) - angle, 7)], measured=[0.0])
        result = dict(status="moved", tracking=tracking)
        if command == 1:
            result["close_sample"] = dict(tick=tick, gap_mm=gap, pad_xyz=[0, 0, z])
        call = dict(tool="set_gripper", arguments=dict(arm="right", gripper=command), result=result)
        context.record(dict(code="pass", feedback=dict(exception=None, call_results=[call])))
        robot = dict(ticks=tick, measured=[angle], target=[0])
        sensors = dict(
            base_from_start_m_rad=None,
            arm_fk={"right": dict(pad_xyz=[0, 0, z])},
            gripper_gap_mm={"right": dict(measured=gap)},
        )
        return context.observe(["f", "l", "r"], robot, sensors)["since_close_mm"]

    step(570, 1, 0.30)
    step(1120, -1, 0.40)
    hand = step(1720, 1, 0.40)["right"]
    assert hand["from_tick"] == 570 and hand["gap_then"] == gap
    assert hand["pad_travel"] == [0.0, 0.0, 100.0]


@pytest.mark.parametrize("angle", [-1.812812501, -1.81281256])
def test_delayed_open_at_reclose_uses_the_direct_encoder_gap(angle):
    from examples.hei_rebot.restocking.context import EpisodeContext
    from examples.hei_rebot.restocking.odometry import _gap_mm, tracking
    from examples.hei_rebot.robot.gripper import TRAVEL_RAD

    context = EpisodeContext()

    def grip(tick, command, start, end):
        target = -TRAVEL_RAD if command < 0 else 0.0
        track = tracking("gripper_encoder_rad", [round(target - start, 7)], [start], [end])
        result = dict(status="moved", tracking=track)
        if command > 0:
            result["close_sample"] = dict(tick=tick, gap_mm=_gap_mm(end), pad_xyz=[0, 0, 0.3])
        return dict(tool="set_gripper", arguments=dict(arm="right", gripper=command), result=result)

    initial = -1.8125
    calls = [grip(550, 1, -4.5, initial), grip(560, -1, initial, initial), grip(570, 1, initial, angle)]
    context.record(dict(code="pass", feedback=dict(exception=None, call_results=calls)))
    # Both encoder values display 29.01 mm. Rounded deltas can reconstruct 29.00 mm instead.
    robot = dict(ticks=570, measured=[angle], target=[0])
    sensors = dict(
        base_from_start_m_rad=None,
        arm_fk={"right": dict(pad_xyz=[0, 0, 0.3])},
        gripper_gap_mm={"right": dict(measured=_gap_mm(angle))},
    )
    hand = context.observe(["f", "l", "r"], robot, sensors)["since_close_mm"]["right"]
    assert (hand["from_tick"], hand["gap_then"]) == (570, 29.01)


def test_grip_receipt_distinguishes_a_zero_endpoint_from_out_of_range_measurements():
    from examples.hei_rebot.restocking.odometry import grip_endpoints_mm

    # The recorded seven-place deltas sum back to zero. Binary cancellation alone
    # would put the closing jaw a fraction of an ulp outside the encoder range.
    track = dict(requested=[-4.498], measured=[0.002])
    assert grip_endpoints_mm(-1, track) == (0.03, 0.0)
    assert grip_endpoints_mm(-1, dict(track, measured=[0.0020001])) == (0.03, None)


def test_close_records_only_the_single_proposal_preceding_that_command():
    from examples.hei_rebot.restocking.context import EpisodeContext

    context = EpisodeContext()
    robot = dict(ticks=11, measured=[0], target=[0])
    sensors = dict(
        base_from_start_m_rad=None,
        arm_fk={arm: dict(pad_xyz=[0.1, 0.2, 0.3]) for arm in ("left", "right")},
        gripper_gap_mm={arm: dict(measured=29.3) for arm in ("left", "right")},
    )

    def cell(*calls):
        context.record(dict(code="action", feedback=dict(exception=None, call_results=list(calls))))
        return context.observe(["f", "l", "r"], robot, sensors)["since_close_mm"]

    def proposal(*widths):
        pose = propose_grasps("Coke375", [0.1, 0.2, 0.0], approach="side")["candidates"][0]
        return dict(
            tool="propose_grasps",
            arguments={"sku": "Coke375"},
            result=dict(
                status="completed",
                candidates=[dict(pose, width_m=v, contact_xyz=[0.1, 0.2, v + 0.1]) for v in widths],
            ),
        )

    def close(arm):
        return dict(tool="set_gripper", arguments=dict(arm=arm, gripper=1), result=dict(status="moved"))

    context.observe(["f", "l", "r"], robot, sensors)
    cell(proposal(0.032))
    cell(close("left"), proposal(0.056), close("right"))
    for _ in range(7):
        state = cell()
    assert state["left"]["proposal_before_close"] == dict(
        turn=1, sku="Coke375", width_mm=32.0, contact_xyz=[0.1, 0.2, 0.132]
    )
    assert state["right"]["proposal_before_close"]["contact_xyz"] == pytest.approx([0.1, 0.2, 0.156])
    state["left"]["proposal_before_close"]["contact_xyz"][0] = -10
    state = cell(proposal(0.032, 0.056), close("left"))
    assert state["left"]["proposal_before_close"]["width_mm"] == 32.0
    assert state["left"]["proposal_before_close"]["contact_xyz"][0] == 0.1

    def reopen(arm):
        return dict(tool="set_gripper", arguments=dict(arm=arm, gripper=-1), result=dict(status="moved"))

    state = cell(reopen("left"), close("left"))
    assert "proposal_before_close" not in state["left"]
    assert state["right"]["proposal_before_close"]["width_mm"] == 56.0
    assert "proposal_before_close" not in cell(proposal(), reopen("right"), close("right"))["right"]


def test_recent_grasp_preserves_pose_and_width_across_cells_without_selecting_an_option(front_rgbd, tmp_path):
    from examples.hei_rebot.astra import _inputs
    from examples.hei_rebot.restocking.samples import _student_payload

    agent = Agent(front_rgbd)
    prompt, _ = observe(agent)
    query = 'result = robo.propose_grasps(sku="Coke375", bottom_xyz=[0.0219,-0.5548,0.0084], approach="side", top_k=1)'
    reply = agent.execute(query)
    assert not reply["exception"]
    original = deepcopy(reply["call_results"][0]["result"])
    observe(agent)
    agent.execute("print(result)")
    recent = observe(agent)[1]["episode_context"]["recent"]
    summary = recent[-2]["feedback"]
    (side,) = original["candidates"]
    assert "side width_mm 57.0" in summary
    assert "[0] side" in summary and "contact_xyz [0.0219, -0.5548, 0.1191]" in summary
    assert "quaternion_xyzw [0.7071, 0.0, 0.0, 0.7071]" in summary
    for key in ("xyz", "pre_xyz"):
        assert f" {key} {[round(x, 4) for x in side[key]]}" in summary
    assert "test lift" in prompt and "width_mm" in prompt and "Omitting quaternion_xyzw" in prompt
    assert agent.cells._locals["result"] == original
    assert all(word in prompt for word in ("contact_xyz", "cap", "body", "opposite", "torque", "slip"))
    agent.execute(query.replace('approach="side", top_k=1', 'approach="auto"'))
    body = fixture_observation(agent)
    data = _student_payload(body, agent.bridge.student.order, agent.history)
    options = data["episode_context"]["recent"][-1]["feedback"]
    assert "2 candidates" in options
    assert "[0] side width_mm 57.0 contact_xyz [0.0219, -0.5548, 0.1191]" in options
    assert "[1] side width_mm 32.0 contact_xyz [0.0219, -0.5548, 0.2044]" in options
    assert options in _inputs(body, tmp_path)[0]


def test_recent_keeps_the_last_proposal_even_before_three_later_calls():
    from examples.hei_rebot.restocking.context import EpisodeContext

    context = EpisodeContext()
    candidates = [
        dict(approach="side", width_m=0.052, contact_xyz=[-0.1234, -0.7891, z]) for z in (0.1111, 0.2222, 0.3333)
    ]
    query = dict(tool="propose_grasps", arguments=dict(sku="cola"), result=dict(candidates=candidates))
    other = dict(tool="state", result=dict(status="ok"))
    context.record(dict(code="action", feedback=dict(exception=None, call_results=[query, other, other, other])))
    summary = context.recent[-1]["feedback"]
    for i, option in enumerate(candidates):
        assert f"[{i}] side width_mm 52.0 contact_xyz {option['contact_xyz']}" in summary
    assert summary.count("state ok") == 3


def test_student_teacher_and_sft_share_the_choice_of_grasp_geometry(front_rgbd, tmp_path):
    from examples.hei_rebot.astra import _inputs
    from examples.hei_rebot.restocking.decision import student_prompt
    from examples.hei_rebot.restocking.samples import _student_payload

    agent = Agent(front_rgbd)
    body = fixture_observation(agent)
    _student_payload(body, agent.bridge.student.order, agent.history)
    prompt = body["messages"][0]["content"]
    teacher, _ = _inputs(body, tmp_path)
    assert prompt in teacher
    assert "Use CAD for a known upright product with an accurately located bottom centre" in prompt
    assert "Prefer front RGB-D for tilted, fallen or unknown bottles and cans" in prompt
    assert "even if the SKU is known" in prompt
    assert 'robo.propose_grasps(sku=h["query"], bottom_xyz=obj["bottom_xyz"]' in prompt
    assert "query is the requested SKU" in prompt
    assert 'robo.propose_grasps(frame_id=h["frame_id"], box_xyxy=obj["box_xyxy"]' in prompt
    assert 'arm=g["arm"]' in prompt
    assert "Use CAD" not in student_prompt(grasps=False)


def test_grasp_uses_one_original_candidate_for_approach_and_contact(front_rgbd):
    from examples.hei_rebot.restocking.samples import _student_payload

    front_rgbd.move_pose = lambda **kw: dict(status="moved", executed_steps=0)
    agent = Agent(front_rgbd)
    prompt, _ = observe(agent)
    assert "Use the original propose_grasps output as the source of truth for grasp geometry" in prompt
    assert "Never rebuild g from numbers" in prompt
    assert "Never mix candidates" in prompt and "rounded" in prompt
    assert "query again" in prompt
    reply = agent.execute(
        'p = robo.propose_grasps(sku="Coke375", bottom_xyz=[0.0172,-0.5444,0.0085], yaw_rad=0.37)\n'
        'g = p["candidates"][1]'
    )
    assert not reply["exception"]
    g = reply["call_results"][0]["result"]["candidates"][1]
    assert g["approach"] == "side" and g["contact_xyz"] != g["xyz"]
    assert g["xyz"][2] != round(g["xyz"][2], 4)
    for field in ("pre_xyz", "xyz"):
        body = fixture_observation(agent)
        _student_payload(body, agent.bridge.student.order, agent.history)
        command = f'robo.move_pose(arm="left", xyz=g["{field}"], quaternion_xyzw=g["quaternion_xyzw"])'
        assert command in prompt
        move = agent.execute(command)
        assert not move["exception"]
        args = move["call_results"][0]["arguments"]
        assert args["xyz"] == g[field]
        assert args["quaternion_xyzw"] == g["quaternion_xyzw"]


@pytest.mark.parametrize("count", [2, 11])
def test_recent_keeps_the_actual_saved_grasp_name_after_a_long_cell(front_rgbd, count):
    agent = Agent(front_rgbd)
    prompt, _ = observe(agent)
    previous = 'note = "Inspect the wrist and adjust position before the next grasp"\n' * count
    query = 'bottle_poses = robo.propose_grasps(sku="Coke375", bottom_xyz=[0.0172,-0.5444,0.0085], approach="side")'
    assert not agent.execute(previous + query)["exception"]
    last = observe(agent)[1]["episode_context"]["recent"][-1]
    assert query in last["code"] and len(last["code"]) <= 512
    assert "actual variable name" in prompt and "separate statement" in prompt
    assert "prior and episode_context are not Python variables" in prompt
    assert "prior" not in agent.cells._locals and "episode_context" not in agent.cells._locals
    next_cell = 'g = bottle_poses["candidates"][0]\nprint(g["contact_xyz"])'
    expected = agent.cells._locals["bottle_poses"]["candidates"][0]["contact_xyz"]
    assert json.loads(agent.execute(next_cell)["stdout"]) == expected


@pytest.mark.parametrize("skipped", [True, False])
def test_recent_proposal_excerpt_never_points_at_an_unexecuted_query(front_rgbd, skipped):
    agent = Agent(front_rgbd)
    observe(agent)
    query = 'robo.propose_grasps(sku="Coke375", bottom_xyz=[0.02, -0.55, 0.008])'
    cell = f"top = {query}\n" + "# " + "x" * 580 + "\n"
    if skipped:
        cell += f'if top["candidates"] == []:\n    side = {query}\n'
    else:
        cell += f"# side = {query}\n"
    reply = agent.execute(cell)
    assert not reply["exception"] and len(reply["call_results"]) == 1
    assert "side" not in agent.cells._locals
    latest = observe(agent)[1]["episode_context"]["recent"][-1]
    assert "contact_xyz" in latest["feedback"]
    assert len(latest["code"]) <= 512 and "side =" not in latest["code"]
    if not skipped:
        assert f"top = {query}" in latest["code"]


def test_grasp_note_points_to_saved_candidates_without_selecting_one(front_rgbd, tmp_path):
    from examples.hei_rebot.astra import _inputs
    from examples.hei_rebot.restocking.samples import _student_payload

    agent = Agent(front_rgbd)
    observe(agent)
    query = 'robo.propose_grasps(sku="Coke375", bottom_xyz=[0.02, -0.55, 0.008])'
    assert not agent.execute(f"p = {query}\nprint(p)")["exception"]
    body = fixture_observation(agent)
    note = body["messages"][1]["content"][-1]
    assert note["type"] == "text"
    assert 'p["candidates"][0]' in note["text"] and 'p["candidates"][1]' in note["text"]
    assert "move_pose(" not in note["text"] and "prior[" not in note["text"]
    assert 'g["arm"]' not in note["text"]
    assert note["text"] in _inputs(body, tmp_path)[0]
    _student_payload(body, agent.bridge.student.order, agent.history)
    side = query[:-1] + ', approach="side", top_k=1)'
    assert not agent.execute(f"if 1:\n    side = {side}\nall_poses = {query}")["exception"]
    references = fixture_observation(agent)["messages"][1]["content"][-1]["text"]
    assert 'side["candidates"][0]' in references and 'side["candidates"][1]' not in references
    assert 'all_poses["candidates"][1]' in references
    for code in (
        f"print({query})",
        f"q = {query}\nq = 0",
        f"if 0:\n    q = {query}\nprint({query})",
        f"for i in range(1):\n    q = {query}",
        "print(p)",
    ):
        assert not agent.execute(code)["exception"]
        blocks = fixture_observation(agent)["messages"][1]["content"]
        assert blocks[-1]["type"] != "text" or '["candidates"]' not in blocks[-1]["text"]


def test_only_saved_depth_candidates_suggest_reading_the_arm(front_rgbd):
    from examples.hei_rebot.restocking.context import measurement_note

    _, payload = observe(Agent(front_rgbd))
    cad = 'robo.propose_grasps(sku="Coke375", bottom_xyz=[0.02,-0.55,0.008])'
    depth = "robo.propose_grasps(frame_id=1, box_xyxy=[1,1,5,5])"
    calls = [
        dict(tool="propose_grasps", result=dict(candidates=[{}])),
        dict(tool="propose_grasps", result=dict(frame_id=1, candidates=[dict(arm="left"), dict(arm="right")])),
    ]

    def note(second):
        turn = dict(code=f"p = {cad}\n{second}", feedback=dict(call_results=calls, exception=None))
        return measurement_note(payload, [turn])["text"]

    text = note(f"options = {depth}")
    assert 'options["candidates"][1]' in text and 'arm=g["arm"]' in text
    assert 'xyz=g["pre_xyz"]' in text and 'quaternion_xyzw=g["quaternion_xyzw"]' in text
    assert 'g["arm"]' not in note(f"print({depth})")


def test_recent_points_keep_the_exposure_and_world_measurements_after_the_next_query(front_rgbd):
    agent = Agent(front_rgbd)
    observe(agent)
    agent.execute("robo.pixel_to_world(pixel_xy=[3,2])")
    observe(agent)
    agent.execute('robo.pixel_to_world(camera="right_wrist",pixel_xy=[3,2])')
    data = observe(agent)[1]
    a, b = data["episode_context"]["recent"]
    assert "front [3, 2] tick 42" in a["feedback"] and "surface_m [0.8333, 2.1667, 2.0]" in a["feedback"]
    assert "no_depth" in b["feedback"] and "surface_m" not in b["feedback"]
    assert data["prior"][0]["result"]["camera"] == "right_wrist"


def test_recent_tracks_keep_both_motion_requests_and_actual_travel_in_one_cell():
    from examples.hei_rebot.restocking.context import EpisodeContext
    from examples.hei_rebot.restocking.odometry import tracking

    context = EpisodeContext()
    calls = []
    for yaw, actual in [(-0.6, -0.003741), (-0.5, -0.0039415)]:
        track = tracking("velocity_integral", [0, 0, yaw], [0, 0, 0], [-0.0006836, 0.0005291, actual])
        calls.append(dict(tool="move_base", result=dict(status="moved", tracking=track)))
    context.record(
        dict(
            code="robo.move_base(dyaw=-0.6)\nrobo.move_base(dyaw=-0.5)",
            feedback=dict(call_results=calls, exception=None),
        )
    )
    recent = context.recent[-1]["feedback"]
    assert "-0.6" in recent and "-0.0037" in recent and "-0.5" in recent and "-0.0039" in recent
    assert "requested" in recent and "measured" in recent


def test_default_rig_reports_the_same_sources_in_requests_and_spatial_receipts(front_rgbd):
    def candidates(image, prompt):
        return dict(prompt=prompt, outlines=[[[0, 0], [1, 2], [2, 0]]])

    agent = Agent(front_rgbd, segment=candidates)
    expected = {"front": "sim_rgbd", "left_wrist": "none", "right_wrist": "none"}
    prompt, data = observe(agent)
    assert "depth_sources" in prompt and "no_depth" in prompt
    assert data["depth_sources"] == expected
    front_rgbd.renderer.render.assert_called_once()
    receipt = agent.execute(
        "p=robo.pixel_to_world(pixel_xy=[3,2])\n"
        'b=robo.find_object(query="Coke375",camera="left_wrist")\n'
        'r=robo.pixel_to_world(camera="right_wrist",pixel_xy=[3,2])'
    )
    assert not receipt["exception"]
    point, hints, wrist = [call["result"] for call in receipt["call_results"]]
    assert {r["camera"]: r["depth_source"] for r in (point, hints, wrist)} == expected
    assert point["world_xyz"] == pytest.approx([5 / 6, 13 / 6, 2])
    obj = hints["objects"][0]
    assert obj["box_xyxy"] == [0, 0, 3, 3] and obj["reason"] == "no_depth"
    assert obj["bottom_xyz"] is obj["center_xyz"] is None
    assert wrist["reason"] == "no_depth" and wrist["camera_xyz"] is wrist["world_xyz"] is None
    assert observe(agent)[1]["depth_sources"] == expected
    assert front_rgbd.renderer.render.call_count == 2


def test_planogram_is_semantic_reproducible_and_independent_of_the_hidden_assignment():
    seen = set()
    for seed in range(12):
        sim = Inputs()
        sim.episode = dict(seed=seed, sku=sim.sku)
        agent = Agent(sim)
        before = fixture_observation(agent)
        assert "robo.get_planogram()" in before["messages"][0]["content"]
        feedback = agent.execute("p=robo.get_planogram()")
        assert not feedback["exception"]
        plan = agent.cells._locals["p"]
        assert plan == dict(sku="Coke375", shelf="central", level="middle", depth="front half", side=plan["side"])
        seen.add(plan["side"])
        assert observe(agent)[1]["prior"][0]["result"] == plan
        assert sim.ticks == 42
        sim.slot, sim.source_index = (-9, 77), 11
        alternate = Agent(sim)
        assert fixture_observation(alternate) == before
        assert alternate.execute("p=robo.get_planogram()") == feedback
    assert seen == {"left", "right"}


def test_print_planogram_executes_once_and_returns_the_public_plan_in_the_next_turn():
    agent = Agent(Inputs())
    receipt = agent.execute("print(robo.get_planogram())")
    assert receipt["exception"] is None
    plan = agent.bridge.student.plan
    assert receipt["stdout"] == f"{plan}\n"
    assert receipt["call_results"] == [dict(call=1, tool="get_planogram", arguments={}, result=plan)]
    assert len(agent.bridge.ledger.records) == 1
    assert observe(agent)[1]["prior"] == receipt["call_results"]
    assert "stdout" not in agent.execute("p=robo.get_planogram()")
    assert agent.execute('print(robo.get_planogram(side="left"))')["exception"]


def test_print_local_plan_across_cells_does_not_query_twice():
    agent = Agent(Inputs())
    receipt = agent.execute("plan = robo.get_planogram()\nprint(plan)")
    assert not receipt["exception"]
    plan = receipt["call_results"][0]["result"]
    assert receipt["stdout"] == f"{plan}\n"
    receipt = agent.execute('print(plan["side"])')
    assert receipt["call_results"] == []
    assert observe(agent)[1]["prior"] == [{"printed": plan["side"] + "\n"}]
    assert len(agent.bridge.ledger.records) == 1


def test_episode_context_keeps_queried_plan_beyond_recent_window_without_auto_calls():
    agent = Agent(Inputs())
    _, first = observe(agent)
    assert first["episode_context"]["planogram"] is None
    assert first["episode_context"]["recent"] == []
    assert (
        first["episode_context"]["unchanged_observations"] == first["episode_context"]["turns_without_motion_call"] == 0
    )
    agent.execute('robo.get_planogram(side="left")')
    context = observe(agent)[1]["episode_context"]
    assert context["planogram"] is None and "ValueError" in context["recent"][-1]["feedback"]
    plan = agent.execute("plan = robo.get_planogram()")["call_results"][0]["result"]
    for n in range(8):
        observe(agent)
        agent.execute(f"n={n}\nrobo.image(camera='front')")
    _, last = observe(agent)
    context = last["episode_context"]
    assert context["planogram"] == plan
    assert [row["code"] for row in context["recent"]] == [f"n={n}\nrobo.image(camera='front')" for n in range(2, 8)]
    assert context["unchanged_observations"] == context["turns_without_motion_call"] == 10
    assert last["prior"][0]["tool"] == "image"
    assert "hidden" not in json.dumps(context)
    assert observe(agent)[1] == last
    assert agent.sim.ticks == 42
    assert observe(Agent(Inputs()))[1] == first


def test_all_camera_bounds_and_real_fov_precede_any_tool_call(front_rgbd):
    agent = Agent(front_rgbd)
    _, data = observe(agent)
    cameras = data["sensors"]["cameras"]
    assert cameras["front"]["width"] == 8 and cameras["front"]["height"] == 6
    assert cameras["front"]["fov_deg"] == [106.26, 90.0]
    assert cameras["front"]["floor_view"]["height_m"] == 3.0
    assert cameras["left_wrist"]["fov_deg"][1] == 60
    assert cameras["right_wrist"]["fov_deg"][1] == 80
    assert observe(Agent(Inputs()))[1]["sensors"]["cameras"]["front"]["fov_deg"] is None
    assert not agent.execute("robo.show(box_xyxy=[0,0,8,6])")["exception"]
    fixture_observation(agent)
    assert "8x6" in agent.execute("robo.show(box_xyxy=[0,0,8,7])")["exception"]["message"]


def test_velocity_odometry_tracks_each_call_without_using_hidden_pose_or_target():
    from examples.hei_rebot.restocking.motion import observed_step

    sim = Inputs()
    sim.dt = 0.1
    state = sim.state()

    def step():
        sim.ticks += 1
        state["ticks"] = sim.ticks
        state["measured"][-4:-1] = [0.01, -0.1, 0.5]
        state["base_xyyaw"] = [999, 999, 999]

    def move(**kwargs):
        observed_step(sim)
        observed_step(sim)
        return dict(status="moved", executed_steps=2)

    sim.state = lambda: state
    sim._step, sim.move_base = step, move
    agent = Agent(sim)
    sim.decisions.order_score = None
    observe(agent)
    calls = agent.execute("a=robo.move_base(dx=0.15)\nb=robo.move_base(dyaw=-0.2)")["call_results"]
    track = calls[0]["result"]["tracking"]
    assert track["requested"] == [0.15, 0, 0]
    assert track["measured"] == pytest.approx([0.002, -0.02, 0.1])
    assert track["error"] == pytest.approx([0.148, 0.02, -0.1])
    assert calls[1]["result"]["tracking"]["error"] == pytest.approx([-0.002, 0.02, -0.3])
    after = observe(agent)[1]
    assert after["prior"][0]["result"] == agent.cells._locals["a"]
    assert after["sensors"]["base_from_start_m_rad"] == pytest.approx([0.004, -0.04, 0.2])
    assert "999" not in json.dumps(after)
    sim.ticks += 1
    state["ticks"] = sim.ticks
    assert observe(agent)[1]["sensors"]["base_from_start_m_rad"] is None


@pytest.mark.parametrize("arm,offset", [("left", 7), ("right", 0)])
def test_arm_and_gripper_report_per_command_motor_deltas_without_pose_truth(arm, offset):
    from examples.hei_rebot.restocking.samples import _check_tracking

    sim = Inputs()
    state = sim.state()
    sim.state = lambda: state

    def move(**kwargs):
        assert kwargs["arm"] == arm
        state["target"][offset : offset + 7] = [0.5] * 6 + [0.0]
        state["measured"][offset : offset + 7] = [0.4] * 6 + [-0.05]
        return dict(status="moved", executed_steps=1)

    def open_gripper(**kwargs):
        assert kwargs["arm"] == arm
        state["target"][offset + 6] = -4.5
        state["measured"][offset + 6] = -4.25
        return dict(status="moved", executed_steps=1)

    sim.move_pose, sim.set_gripper = move, open_gripper
    agent = Agent(sim)
    observe(agent)
    receipt = agent.execute(
        f'robo.move_pose(arm="{arm}", xyz=[0.1,0.2,0.3])\nrobo.set_gripper(arm="{arm}", gripper=-1)'
    )
    assert not receipt["exception"]
    reach, grip = receipt["call_results"]
    assert reach["result"]["tracking"] == dict(
        source="arm_encoder_rad",
        requested=[0.25] * 6 + [-0.25],
        measured=[0.15] * 6 + [-0.3],
        error=[0.1] * 6 + [0.05],
    )
    assert grip["result"]["tracking"] == dict(
        source="gripper_encoder_rad",
        requested=[-4.45],
        measured=[-4.2],
        error=[-0.25],
    )
    for call in (reach, grip):
        _check_tracking(call)
    grip["result"]["tracking"]["source"] = "lift_encoder_mm"
    with pytest.raises(ValueError):
        _check_tracking(grip)


def test_print_state_after_lift_uses_native_motor_scalars_and_rejects_nonfinite():
    sim = Inputs()
    state = sim.state()
    sim.state = lambda: state
    agent = Agent(sim)
    state["target"][-1] = np.float64(-400)
    state["measured"][-1] = np.float64(-398.97)
    receipt = agent.execute("print(robo.state())")
    assert not receipt["exception"] and "-398.97" in receipt["stdout"]
    public = receipt["call_results"][0]["result"]
    for kind in ("measured", "target"):
        assert type(public[kind][-1]) is float
        assert isinstance(state[kind][-1], np.floating)
    state["target"][-1] = np.float64(np.inf)
    failure = agent.execute("print(robo.state())")
    assert failure["exception"] and not failure["call_results"]
    json.dumps(agent.history, allow_nan=False)


@pytest.mark.parametrize("error", [OSError, KeyboardInterrupt])
def test_failed_read_after_motion_keeps_the_partial_cell_and_propagates_the_device_error(error):
    sim = Inputs()
    sample = sim.state()
    outage = error("read /private/device failed")
    sim.state = Mock(side_effect=[sample, sample, outage])

    def lift(height_mm):
        sim.ticks += 20
        sample["ticks"] = sim.ticks
        return dict(status="moved", executed_steps=20, receipt_id="m01")

    sim.set_lift = lift
    agent = Agent(sim)
    code = 'r = robo.set_lift(height_mm=-100)\nprint(r["status"])\nrobo.state()\nrobo.set_lift(height_mm=-120)'
    with pytest.raises(error) as caught:
        agent.execute(code)
    assert caught.value is outage and sim.ticks == 62
    (turn,) = agent.history
    assert turn["code"] == code
    receipt = turn["feedback"]
    (move,) = receipt["call_results"]
    assert move["result"]["receipt_id"] == "m01" and move["result"]["executed_steps"] == 20
    assert receipt["stdout"] == "moved\n"
    assert receipt["exception"]["type"] == error.__name__
    assert "/private" not in json.dumps(agent.history, allow_nan=False)
    assert "set_lift" in json.dumps(agent.episode_context.recent[-1])
    assert agent.execute("print(r['status'])")["stdout"] == "moved\n"
    assert agent.history[-1]["feedback"]["call_results"] == []


@pytest.mark.parametrize("arm,index,focus", [("left", 13, False), ("right", 6, True)])
def test_pad_clearance_after_images_is_measured_only_and_validated(front_rgbd, arm, index, focus, tmp_path):
    from examples.hei_rebot.astra import _inputs
    from examples.hei_rebot.restocking.samples import _student_payload
    from examples.hei_rebot.training.policy import messages_from_body

    motor = front_rgbd.state()
    motor["target"][index] = motor["measured"][index] = 0.0
    front_rgbd.state = lambda: motor
    front_rgbd.set_gripper = lambda **kw: dict(status="moved", executed_steps=1)
    agent = Agent(front_rgbd)
    task = agent.bridge.student.order
    initial = fixture_observation(agent)
    assert initial["messages"][1]["content"][-1]["type"] == "image"
    assert not agent.execute(f'robo.set_gripper(arm="{arm}",gripper=1)')["exception"]
    if focus:
        agent.bridge.views.focus = initial["messages"][1]["content"][2]["image"]
    body = fixture_observation(agent)
    blocks = body["messages"][1]["content"]
    assert blocks[-1]["type"] == "text" and blocks[-2]["type"] == "image"
    assert f"{arm} fingers" in blocks[-1]["text"] and "0 mm" in blocks[-1]["text"]
    assert "robo." not in blocks[-1]["text"] and "empty" not in blocks[-1]["text"]
    _student_payload(body, task)
    prompt, images = _inputs(body, tmp_path)
    assert blocks[-1]["text"] in prompt and len(images) == 2 * (3 + focus)
    assert messages_from_body(body)[1]["content"][-1] == blocks[-1]
    blocks[-1]["text"] += "invented"
    with pytest.raises(ValueError):
        _student_payload(body, task)
    blocks.pop()
    with pytest.raises(ValueError):
        _student_payload(body, task)
    motor["measured"][index] = -0.001
    near_zero = fixture_observation(agent)
    note = near_zero["messages"][1]["content"][-1]
    assert note["type"] == "text" and f"{arm} encoder reads 0.02 mm" in note["text"]
    assert "no positive nominal clearance" in note["text"]
    _student_payload(near_zero, task)
    for value in (-0.004, -2.0, 0.01):
        motor["measured"][index] = value
        assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"


def test_first_upward_reach_compares_measured_rise_with_public_bottle_height():
    from examples.hei_rebot.restocking.context import measurement_note

    gap = dict(target=0.0, measured=30.08)
    reach = dict(arm="right", from_tick=16, requested=[0, 0, 50])
    grip = dict(from_tick=16, pad_travel=[0.2, 0.7, 40.9])
    context = dict(last_reach_mm=reach, since_close_mm={"right": grip})
    payload = dict(
        task=dict(package_height_m=0.2105), sensors=dict(gripper_gap_mm={"right": gap}), episode_context=context
    )
    text = measurement_note(payload, [])["text"]
    assert "right pads rose 40.9 mm" in text and "210.5 mm" in text
    assert "50 mm" not in text and "robo." not in text and "If" in text
    gap["measured"] = 0
    assert "pads have met" in measurement_note(payload, [])["text"]
    gap["measured"] = 30
    for tick, requested, measured in [(20, 50, 100), (16, -20, 1), (16, 50, -1)]:
        reach.update(from_tick=tick, requested=[0, 0, requested])
        grip["pad_travel"][2] = measured
        assert measurement_note(payload, []) is None


def test_zero_gap_after_reaching_without_a_close_does_not_fabricate_history(front_rgbd):
    from examples.hei_rebot.restocking.samples import _student_payload

    motor = front_rgbd.state()
    motor["measured"][13] = motor["target"][13] = 0.0
    front_rgbd.state = lambda: motor
    front_rgbd.move_delta = lambda **kw: dict(status="moved", executed_steps=1)
    agent = Agent(front_rgbd)
    fixture_observation(agent)
    assert not agent.execute('robo.move_delta(arm="left",dxyz=[0,0,0.05])')["exception"]
    body = fixture_observation(agent)
    blocks = body["messages"][1]["content"]
    assert blocks[-1]["type"] == "text" and "left fingers" in blocks[-1]["text"]
    payload = _student_payload(body, agent.bridge.student.order, agent.history)
    assert payload["episode_context"]["since_close_mm"] == {}
    motor["target"][13] = -4.5
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"


def test_opening_estimates_from_the_two_motors_are_checked_during_export():
    from examples.hei_rebot.restocking.samples import _student_payload

    sim = Inputs()
    state = sim.state()
    sim.state = lambda: state
    state["measured"][6], state["target"][6] = -2.0, 0.0
    state["measured"][13], state["target"][13] = 0.0, -4.5
    agent = Agent(sim)
    body = fixture_observation(agent)
    task = agent.bridge.student.order
    block = body["messages"][1]["content"][0]
    payload = json.loads(block["text"])
    _student_payload(body, task)
    gaps = payload["sensors"]["gripper_gap_mm"]
    assert gaps == dict(right=dict(measured=32, target=0), left=dict(measured=0, target=72))
    gaps["right"]["measured"] = 72
    block["text"] = json.dumps(payload)
    with pytest.raises(ValueError, match="public work order"):
        _student_payload(body, task)


@pytest.mark.parametrize("arm, channel", [("left", 13), ("right", 6)])
def test_multi_grasp_rounding_preserves_encoder_gap_at_single_exposure(arm, channel):
    from examples.hei_rebot.agents.protocol import observation_text
    from examples.hei_rebot.restocking.odometry import gripper_gap_mm

    robot = Inputs().state()
    robot["measured"][channel] = robot["target"][channel] = -2.000312499
    query = dict(tool="propose_grasps", result=dict(candidates=[{}] * 4))
    exposed = json.loads(observation_text(dict(robot=robot, prior=[query])))["robot"]
    assert gripper_gap_mm(robot)[arm] == dict(measured=32.0, target=32.0)
    assert gripper_gap_mm(exposed) == gripper_gap_mm(robot)


def test_lift_receipt_is_relative_to_the_measured_start_even_if_it_stops_short():
    sim = Inputs()
    state = sim.state()
    sim.state = lambda: state
    state["measured"][-1] = -100

    def move(height_mm):
        state["measured"][-1] = -143
        return dict(status="moved", executed_steps=1000)

    sim.set_lift = move
    agent = Agent(sim)
    result = agent.execute("robo.set_lift(height_mm=-150)")["call_results"][0]["result"]
    assert result["tracking"] == dict(source="lift_encoder_mm", requested=[-50], measured=[-43], error=[-7])


def test_chassis_feedback_compares_measured_hand_travel_without_assigning_contact():
    from examples.hei_rebot.restocking.context import measurement_note

    track = dict(requested=[0.3, 0, 0], measured=[0.04, 0, 0])
    call = dict(tool="move_base", result=dict(tracking=track))
    history = [dict(feedback=dict(call_results=[call]))]
    grip = dict(gap_then=29.5, gap_now=6.1, pad_travel=[10.2, -0.9, 44.1])
    gap = dict(measured=6.1)
    payload = dict(
        task=dict(package_height_m=0.2105),
        sensors=dict(gripper_gap_mm=dict(right=gap)),
        episode_context=dict(since_close_mm=dict(right=grip), last_reach_mm=None),
    )
    note = measurement_note(payload, history)["text"]
    assert "measured [40.0," in note and "right opening 29.5 to 6.1 mm" in note
    assert "[10.2, -0.9, 44.1]" in note and "210.5 mm" in note
    assert "robo." not in note and "holding" not in note
    grip["gap_then"] = None
    assert "Since closing" not in measurement_note(payload, history)["text"]
    track["measured"] = None
    assert measurement_note(payload, history) is None
    gap["measured"] = 0
    assert "pads have met" in measurement_note(payload, history)["text"]


def test_chassis_summary_uses_only_recent_known_travel_and_matches_sft(tmp_path):
    from examples.hei_rebot.astra import _inputs
    from examples.hei_rebot.restocking.samples import _student_payload

    sim = Inputs()
    sim.move_base = lambda **kwargs: dict(status="moved", executed_steps=0)
    agent = Agent(sim)
    for i in range(1, 5):
        fixture_observation(agent)
        agent.execute(f"robo.move_base(dx=0.0{i},dy=-0.05,dyaw=0.5)")
    body = fixture_observation(agent)
    blocks = body["messages"][1]["content"]
    note = blocks[-1]["text"]
    assert note.count("Requested") == 3 and "Requested [10.0," not in note
    assert "Requested [40.0, -50.0, 28.6], measured [0.0, 0.0, 0.0]" in note
    assert note in _inputs(body, tmp_path)[0]
    _student_payload(body, agent.bridge.student.order, agent.history)
    blocks[-1]["text"] = note.replace("40.0", "42.0")
    with pytest.raises(ValueError):
        _student_payload(body, agent.bridge.student.order, agent.history)
    agent.execute("robo.get_planogram()")
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"


@pytest.mark.parametrize("tick,fk,valid", [(42, True, True), (44, True, False), (42, False, False)])
def test_pad_ranges_require_a_shared_exposure_and_localization(tick, fk, valid):
    from examples.hei_rebot.restocking.context import _surface_heights

    point = dict(world_xyz=[0.1, 0.0, 0.3], pixel_xy=[1, 2], capture_tick=42)
    call = dict(tool="pixel_to_world", result=point)
    hands = {"right": dict(pad_xyz=[0, 0, 0.3])} if fk else None
    payload = dict(
        robot=dict(ticks=tick),
        sensors=dict(arm_fk=hands),
        prior=[call],
        episode_context=dict(since_close_mm={"right": {}}),
    )
    note = _surface_heights(payload, [dict(feedback=dict(call_results=[call]))])
    if valid:
        assert "100 mm from the right pad" in note["text"]
    else:
        assert note is None or "from the right pad" not in note["text"]
    assert payload["prior"][0]["result"] == point


def test_request_uses_the_same_clock_for_motors_and_all_views(front_rgbd):
    agent = Agent(front_rgbd)
    student = agent.bridge.student
    state = student.state()
    front_rgbd.ticks += 1
    with pytest.raises(ValueError, match="tick"):
        agent._format_observation(student.order, state)


def test_same_sensor_request_retry_keeps_the_causal_frame_sequence(front_rgbd, tmp_path):
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    front_rgbd.ticks = 0
    agent = Agent(front_rgbd)
    student = agent.bridge.student

    def motors():
        return {k: v for k, v in front_rgbd.state().items() if k in ("ticks", "names", "measured", "target")}

    student.sensors = SimpleNamespace(
        state=motors,
        capture=lambda camera, *, robot: front_rgbd.capture_frame(camera),
        odometry=SimpleNamespace(last_tick=0),
        displacement=lambda: None,
        fine_motion=None,
    )
    student.navigation = SimpleNamespace(
        observe=Mock(return_value=dict(pose=None)), record=Mock(), session=SimpleNamespace(view=None)
    )
    views = agent.bridge.views
    first = agent.request()
    first["max_tokens"] = 5120
    retry = agent.request()
    assert retry["max_tokens"] == 512
    assert first["messages"] == retry["messages"]
    assert not agent.execute("robo.image()")["exception"]
    assert _observation_ticks(tmp_path, agent.history, dict(steps=0)) == [0]
    assert student.navigation.observe.call_count == 1
    assert views.frame_id == 4
    agent.request()
    assert views.frame_id == 7
    front_rgbd.ticks += 1
    agent.request()
    assert views.frame_id == 10
    assert all(frame.tick == 1 for _, frame in views.frames.values())
    assert not agent.execute("robo.state()")["exception"]
    student.navigation.observe.side_effect = OSError("map sensor interrupted")
    with pytest.raises(OSError, match="interrupted"):
        agent.request()
    assert views.frame_id == 10 and not views.frames
    student.navigation.observe.side_effect = None
    agent.request()
    assert views.frame_id == 13


def test_retry_keeps_requested_crop_through_failed_recapture(front_rgbd):
    agent = Agent(front_rgbd)
    fixture_observation(agent)
    assert not agent.execute('robo.show(camera="right_wrist",box_xyxy=[1,0,4,2])')["exception"]
    views = agent.bridge.views
    expected = views.focus
    capture = views.capture

    def interrupted(camera, **kwargs):
        if camera == "right_wrist":
            raise OSError("wrist disconnected")
        return capture(camera, **kwargs)

    views.capture = interrupted
    with pytest.raises(OSError, match="disconnected"):
        fixture_observation(agent)
    assert not views.frames and views.front_measured is None
    assert views.frame_id == 3
    views.capture = capture
    for _ in range(2):
        blocks = fixture_observation(agent)["messages"][1]["content"]
        assert blocks[7:9] == [dict(type="text", text="focus"), dict(type="image", image=expected)]
    assert not agent.execute("robo.state()")["exception"]
    assert len([b for b in fixture_observation(agent)["messages"][1]["content"] if b["type"] == "image"]) == 3


def test_failed_camera_batch_expires_every_view_and_can_be_recaptured(front_rgbd):
    agent = Agent(front_rgbd)
    fixture_observation(agent)
    views = agent.bridge.views
    capture = views.capture

    def interrupted(camera, **kwargs):
        if camera == "right_wrist":
            raise OSError("wrist disconnected")
        return capture(camera, **kwargs)

    views.capture = interrupted
    front_rgbd.ticks += 1
    with pytest.raises(OSError, match="disconnected"):
        fixture_observation(agent)
    assert not views.frames and getattr(views, "front_measured", None) is None
    for cam in CAMERAS:
        with pytest.raises(ValueError, match="expired"):
            views.show(cam)
    views.capture = capture
    fixture_observation(agent)
    assert set(views.frames) == set(CAMERAS)
    assert {sample.tick for _, sample in views.frames.values()} == {front_rgbd.ticks}


@pytest.mark.parametrize(
    "method,args", [("set_lift", "height_mm=-350"), ("set_gripper", 'arm="right",gripper=1'), ("home", 'arm="right"')]
)
@pytest.mark.parametrize("fault", [OSError, ValueError, "stale"])
def test_post_motion_sensor_error_retains_receipt_and_stops_cell(front_rgbd, method, args, fault):
    agent = Agent(front_rgbd)
    fixture_observation(agent)
    before = front_rgbd.ticks
    state = front_rgbd.state

    def read():
        if front_rgbd.ticks == before:
            return state()
        if fault == "stale":
            return dict(state(), ticks=before)
        raise fault("failure on private channel")

    def move(**kwargs):
        front_rgbd.ticks += 20
        return dict(status="moved", receipt_id=77, executed_steps=20, stage=method)

    front_rgbd.state = read
    setattr(front_rgbd, method, move)
    feedback = agent.execute(f"robo.get_planogram()\nrobo.{method}({args})\nrobo.get_planogram()")
    assert feedback["exception"] is None and "private" not in str(feedback)
    assert [c["tool"] for c in feedback["call_results"]] == ["get_planogram", method]
    receipt = feedback["call_results"][-1]["result"]
    assert receipt["status"] == "execution_failed" and receipt["reason"] == "motor_feedback_unavailable"
    assert receipt["executed_steps"] == agent.bridge.ledger.records[-1].env_steps == 20
    assert receipt["receipt_id"] == 77 and not agent.bridge.views.frames
    assert receipt["tracking"]["measured"] is receipt["tracking"]["error"] is None
    assert "close_sample" not in receipt
    front_rgbd.state = state
    _, payload = observe(agent)
    assert payload["prior"][-1]["result"] == receipt


@pytest.mark.parametrize(
    "method,args", [("set_lift", "height_mm=-120"), ("set_gripper", 'arm="left",gripper=1'), ("home", 'arm="right"')]
)
def test_late_start_sample_never_counts_inference_drift_as_motion(front_rgbd, method, args):
    agent = Agent(front_rgbd)
    fixture_observation(agent)
    stale = front_rgbd.state()
    stale["measured"][-1] = -100
    front_rgbd.ticks += 2
    state = front_rgbd.state

    def delayed():
        if front_rgbd.ticks == 44:
            return stale
        current = state()
        current["measured"][-1] = -120
        return current

    def move(**kwargs):
        front_rgbd.ticks += 20
        return dict(status="moved", receipt_id=78, executed_steps=20, stage=method)

    front_rgbd.state = delayed
    setattr(front_rgbd, method, move)
    (call,) = agent.execute(f"robo.{method}({args})")["call_results"]
    result = call["result"]
    assert result["executed_steps"] == agent.bridge.ledger.records[-1].env_steps == 20
    assert result["receipt_id"] == 78 and front_rgbd.ticks == 64
    assert result["status"] == "execution_failed" and result["reason"] == "motor_feedback_unavailable"
    assert result["tracking"] == dict(source="unavailable", requested=None, measured=None, error=None)


@pytest.mark.parametrize("late", [True, False])
def test_focus_keeps_its_frame_when_inference_advances_the_robot(front_rgbd, late):
    agent = Agent(front_rgbd)
    fixture_observation(agent)
    state = front_rgbd.state
    if late:
        front_rgbd.state = Mock(return_value=state())
    front_rgbd.ticks += 2
    (call,) = agent.execute('robo.show(camera="right_wrist",box_xyxy=[0,0,3,2])')["call_results"]
    front_rgbd.state = state
    assert call["result"]["frame_id"] == 3 and call["result"]["capture_tick"] == 42
    blocks = fixture_observation(agent)["messages"][1]["content"]
    assert "focus" in [block.get("text") for block in blocks]
    data = json.loads(blocks[0]["text"])
    assert data["robot"]["ticks"] == 44 and data["prior"][0]["result"]["capture_tick"] == 42


def test_surface_heights_are_conditional_on_public_carton_fits_and_rebuilt_for_sft(front_rgbd):
    from examples.hei_rebot.restocking.samples import _student_payload

    front_rgbd.data.cam_xpos[0, 2] = 1.3229
    agent = Agent(front_rgbd)
    task = agent.bridge.student.order
    fixture_observation(agent)
    query = "robo.pixel_to_world(pixel_xy=[3,2])"
    assert not agent.execute(query)["exception"]
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"
    fits = agent.episode_context.findings
    fits[0] = dict(turn=1, query="Other", support_hint="possible_floor_carton", bottom_xyz=[0, 0, 0.03])
    fits[1] = dict(turn=2, query=task["sku"], support_hint="likely_shelf", bottom_xyz=[0, 0, 1.1])
    assert not agent.execute(query)["exception"]
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"
    fits[2] = dict(
        turn=3,
        frame_id=4,
        query=task["sku"],
        support_hint="possible_floor_carton",
        bottom_xyz=[0.7733, 2.0867, 0.0084],
    )
    assert not agent.execute(query)["exception"]
    body = fixture_observation(agent)
    note = body["messages"][1]["content"][-1]
    assert "322.9" in note["text"] and "314.5" in note["text"] and "210.5 mm" in note["text"]
    assert "112.4" not in note["text"]  # An arbitrary surface minus bottle height is not a measured bottom.
    assert "Turn 3 axis" in note["text"] and "[100] mm" in note["text"] and "rank" not in note["text"]
    assert "29.5 mm" in note["text"] and "may have moved" in note["text"]
    assert "If" in note["text"] and "1100" not in note["text"] and "robo." not in note["text"]
    _student_payload(body, task, agent.history)
    note["text"] = note["text"].replace("322.9", "200.0")
    with pytest.raises(ValueError):
        _student_payload(body, task, agent.history)
    agent.execute('robo.pixel_to_world(camera="left_wrist",pixel_xy=[3,2])')
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"
    front_rgbd.move_delta = lambda **kw: dict(status="moved", executed_steps=1)
    assert not agent.execute(query + '\nrobo.move_delta(arm="left",dxyz=[0,0,0.05])')["exception"]
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"


def test_candidate_range_uses_the_current_front_fit_and_mounts_in_both_prompts(front_rgbd, monkeypatch):
    from examples.hei_rebot.perception.spatial import Frame
    from examples.hei_rebot.restocking.samples import _student_payload

    def candidates(image, prompt):
        return dict(prompt=prompt, outlines=[[[0, 0], [1, 2], [2, 0]]])

    def locate(frame, region, query):
        return dict(pixel_xy=[1, 1], bottom_xyz=[1.25, 1.75, 0.009], visible_z_m=[0.05, 0.21])

    monkeypatch.setattr(Frame, "locate_bottle", locate)
    agent = Agent(front_rgbd, segment=candidates)
    task = agent.bridge.student.order
    fixture_observation(agent)
    query = 'robo.find_object(query="Coke375")'
    assert not agent.execute(query)["exception"]
    body = fixture_observation(agent)
    p = _student_payload(body, task, agent.history)
    mounts = p["sensors"]["arm_fk"]
    note = body["messages"][1]["content"][-1]
    assert note["type"] == "text"
    text = note["text"]
    for arm in ("left", "right"):
        distance = np.linalg.norm(np.subtract(mounts[arm]["mount_xyz"][:2], [1.25, 1.75]))
        assert f"{arm} {round(1000 * distance)} mm" in text
    assert "772 mm" in text and "front pixel [1, 1]" in text
    assert "cannot confirm the SKU" in text and "robo." not in text
    assert not agent.execute("robo.show(box_xyxy=[1, 1, 4, 3])")["exception"]
    crop = fixture_observation(agent)
    blocks = crop["messages"][1]["content"]
    assert blocks[-3]["text"] == "focus" and "3x2 px" in blocks[-1]["text"]
    retry = fixture_observation(agent)["messages"][1]["content"]
    assert retry[7:] == blocks[7:]
    _student_payload(crop, task, agent.history)
    blocks.pop()
    with pytest.raises(ValueError, match="measurement feedback"):
        _student_payload(crop, task, agent.history)
    assert not agent.execute("robo.show(box_xyxy=[1, 1, 4, 3])")["exception"]
    repeated = fixture_observation(agent)
    text = repeated["messages"][1]["content"][-1]["text"]
    assert "already inspected front crop" in text and "772 mm" not in text
    _student_payload(repeated, task, agent.history)


def test_front_crop_after_motion_uses_measured_views_and_keeps_the_model_in_control(front_rgbd):
    from examples.hei_rebot.restocking.samples import _student_payload

    def candidates(image, prompt):
        return dict(prompt=prompt, outlines=[[[0, 0], [1, 2], [2, 0]]])

    agent = Agent(front_rgbd, segment=candidates)
    task = agent.bridge.student.order
    search = 'robo.find_object(query="Coke375")'
    crop = 'robo.show(camera="front", box_xyxy=[1, 0, 6, 5])'
    fixture_observation(agent)
    assert not agent.execute(search)["exception"]
    fixture_observation(agent)
    assert not agent.execute(crop)["exception"]
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"

    front_rgbd.ticks += 1
    front_rgbd.decisions.odometry.sample(front_rgbd.state(), 0.1)
    fixture_observation(agent)
    assert not agent.execute(crop + '\nrobo.image(camera="front")')["exception"]
    body = fixture_observation(agent)
    blocks = body["messages"][1]["content"]
    assert blocks[-3]["text"] == "focus"
    text = blocks[-1]["text"]
    assert "Front crop [1, 0, 6, 5] in this 8x6 image" in text
    assert "Old pixel coordinates" in text and "robo." not in text
    _student_payload(body, task, agent.history)
    blocks.pop()
    with pytest.raises(ValueError, match="measurement feedback"):
        _student_payload(body, task, agent.history)

    assert not agent.execute('robo.show(camera="right_wrist")')["exception"]
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"
    assert not agent.execute(search)["exception"]
    fixture_observation(agent)
    assert not agent.execute(crop)["exception"]
    repeated = fixture_observation(agent)
    note = repeated["messages"][1]["content"][-1]["text"]
    assert "already inspected front crop" in note and "Old pixel coordinates" not in note
    _student_payload(repeated, task, agent.history)


def test_candidate_range_skips_stale_missing_and_unrelated_measurements():
    from examples.hei_rebot.restocking.context import measurement_note

    axis = dict(bottom_xyz=[0.5, 0.2, 0.01], support_hint="possible_floor_carton", pixel_xy=[12, 8])
    shelf = dict(bottom_xyz=[0.1, 0.2, 0.9], support_hint="likely_shelf", pixel_xy=[6, 8])
    result = dict(camera="front", capture_tick=5, objects=[axis, shelf], query="Coke375")
    search = dict(tool="find_object", result=result)
    show = dict(tool="show", result=dict(camera="front", box_xyxy=[0, 0, 12, 10]))
    history = [dict(feedback=dict(call_results=[c], exception=None)) for c in (search, show)]
    hands = {a: dict(mount_xyz=[x, 0.2, 0.7]) for a, x in (("left", 0.2), ("right", -0.2))}
    context = dict(last_reach_mm=None, since_close_mm={}, exploration=dict(findings=[]), unchanged_observations=2)
    p = dict(
        task=dict(sku="Coke375"),
        sensors=dict(gripper_gap_mm={}, arm_fk=hands),
        episode_context=context,
        robot=dict(ticks=5),
        prior=[show],
    )
    assert measurement_note(p, history) is None  # Right and bottom edges are exclusive.
    show["result"]["box_xyxy"][2] = 13
    note = measurement_note(p, history)["text"]
    assert "left 300 mm and right 700 mm" in note and "[6, 8]" not in note
    for key, value in (("capture_tick", 4), ("query", "other"), ("camera", "right_wrist")):
        old = result[key]
        result[key] = value
        assert measurement_note(p, history) is None
        result[key] = old
    p["sensors"]["arm_fk"] = None
    assert measurement_note(p, history) is None


def test_mixed_detections_keep_their_own_reason_and_saved_expression():
    from examples.hei_rebot.restocking.context import _candidate_range, _outcome

    miss = dict(pixel_xy=[2, 3], bottom_xyz=None, reason="insufficient_geometry", support_hint="unknown")
    fit = dict(pixel_xy=[8, 4], bottom_xyz=[0.25, -0.7, 0.009], support_hint="possible_floor_carton")
    result = dict(camera="front", capture_tick=9, query="Coke375", objects=[miss, fit])
    call = dict(tool="find_object", result=result)
    summary = _outcome(call)
    assert "[0] no bottom (insufficient_geometry)" in summary
    assert "[1] bottom_xyz [0.25, -0.7, 0.009]" in summary
    data = dict(
        task=dict(sku="Coke375"),
        sensors=dict(arm_fk={a: dict(mount_xyz=[0, 0, 0]) for a in ("left", "right")}),
        robot=dict(ticks=9),
        episode_context=dict(since_close_mm={}),
    )
    turn = dict(code='hits = robo.find_object(query="Coke375")', feedback=dict(call_results=[call], exception=None))
    note = _candidate_range(data, [turn])["text"]
    assert 'hits["objects"][1]["bottom_xyz"]' in note and 'hits["objects"][0]' not in note
    assert "nominal_ik_arms" in note
    turn["code"] += "\nhits = 1"
    assert 'hits["objects"]' not in _candidate_range(data, [turn])["text"]
    data["robot"]["ticks"] += 1
    assert _candidate_range(data, [turn]) is None


def test_find_and_propose_in_one_cell_keeps_measured_horizontal_reach():
    from examples.hei_rebot.restocking.context import measurement_note

    bottle = dict(pixel_xy=[357, 376], bottom_xyz=[0.256, -0.710, 0.009], support_hint="possible_floor_carton")
    search = dict(tool="find_object", result=dict(camera="front", capture_tick=25, query="Coke375", objects=[bottle]))
    cad = dict(tool="propose_grasps", result=dict(candidates=[dict(approach="top", nominal_ik_arms=[])]))
    turn = dict(
        code='h = robo.find_object(query="Coke375")\ng = robo.propose_grasps(sku="Coke375", bottom_xyz=h["objects"][0]["bottom_xyz"])',
        feedback=dict(call_results=[search, cad], exception=None),
    )
    arms = {arm: dict(mount_xyz=[x, -0.182, 0.36]) for arm, x in (("left", 0.531), ("right", 0.071))}
    data = dict(
        task=dict(sku="Coke375"),
        sensors=dict(gripper_gap_mm={}, arm_fk=arms),
        robot=dict(ticks=25),
        prior=[search, cad],
        episode_context=dict(last_reach_mm=None, since_close_mm={}, exploration=dict(findings=[])),
    )
    text = measurement_note(data, [turn])["text"]
    assert "left 595 mm and right 559 mm" in text and "772 mm" in text
    assert 'g["candidates"][0]' in text and 'h["objects"][0]["bottom_xyz"]' in text
    assert "can assess reach before moving" not in text
    for invalid in ([search, cad, dict(tool="set_lift", result={})], [search, search, cad]):
        turn["feedback"]["call_results"] = invalid
        assert "left 595 mm" not in measurement_note(data, [turn])["text"]
    turn["feedback"]["call_results"] = [search, cad]
    data["robot"]["ticks"] += 1
    assert "left 595 mm" not in measurement_note(data, [turn])["text"]


@pytest.mark.parametrize(("limit", "sign", "direction"), [(-700, 1, "lower"), (0, -1, "upper")])
def test_lift_travel_within_tolerance_after_full_motion_is_not_available(limit, sign, direction):
    from examples.hei_rebot.restocking.context import _active_view

    height = limit + sign * 0.989
    p = dict(
        robot=dict(measured=[height], target=[height]),
        task=dict(task="restock", sku="Coke375", package_height_m=0.21),
        sensors=dict(
            operation_frame="map",
            navigation=dict(pose=[0, 0, 0]),
            cameras=dict(front=dict(floor_view=dict(bottom_ray_m=0.41, height_m=0.613))),
        ),
        episode_context=dict(since_close_mm={}, unchanged_observations=0, exploration=dict(views=[])),
    )
    call = dict(
        tool="set_lift",
        arguments=dict(height_mm=limit),
        result=dict(status="moved", tracking=dict(source="lift_encoder_mm", measured=[-sign * 699.011])),
    )
    for history in ([], [dict(feedback=dict(call_results=[call]))]):
        note = _active_view(p, history)
        assert f"{direction} limit" in note and "1 mm" in note
        assert "remaining travel" not in note and "410 mm" in note
    # On the first full stroke, the motor target may already be at its limit
    # while the encoder still reads 1.052 mm away from it.
    p["robot"]["measured"][-1] = limit + sign * 1.052
    note = _active_view(p, [dict(feedback=dict(call_results=[call]))])
    assert f"{direction} limit" in note and "remaining travel" not in note
    assert f"{height:.2f} mm" in note and f"{p['robot']['measured'][-1]:.2f} mm" in note
    p["robot"]["target"][-1] = limit + sign
    assert "remaining travel" in _active_view(p, [])


def test_loaded_drive_stall_exposes_measurements_without_command_echo():
    from examples.hei_rebot.restocking.context import _active_view, _motion_echo

    track = dict(source="front_rgbd_map", requested=[0.3, 0, 0], visual=[0.00004, 0, 0], wheel=[0.264, 0, 0])
    history = [dict(feedback=dict(call_results=[dict(tool="move_base", result=dict(tracking=track))]))] * 3
    row = dict(code="robo.move_base(dx=0.3)", feedback="move_base requested [0.3, 0, 0] measured [0, 0, 0]")
    p = dict(
        task=dict(task="restock"),
        sensors=dict(operation_frame="map", navigation=dict(pose=[0, 0, 0])),
        episode_context=dict(since_close_mm=dict(right={}), recent=[row] * 3, unchanged_observations=0),
    )
    note = _active_view(p, history)
    assert all(t in note for t in ("3 drives", "900 mm", "0.1 mm", "792 mm"))
    assert "robo." not in note and "carton" not in note
    assert _motion_echo(p, history) == [dict(feedback=row["feedback"])] * 3
    assert "code" in row
    track["source"] = "wheel_odometry"
    assert not _active_view(p, history)
    assert _motion_echo(p, history) == [row] * 3


def test_drive_progress_does_not_count_lateral_or_reverse_slip_towards_the_request():
    from examples.hei_rebot.restocking.context import _stalled_drives

    request = [-0.3, 0.4, 0]

    def drive(visual, wheel):
        track = dict(source="front_rgbd_map", requested=request, visual=visual, wheel=wheel)
        return dict(feedback=dict(call_results=[dict(tool="move_base", result=dict(tracking=track))]))

    # The robot moved 50 mm, but only 14 mm of it was in the commanded direction.
    slipping = drive([0.03, 0.04, 0], [-0.27, 0.36, 0])
    note = _stalled_drives([slipping])
    assert "14.0 mm along" in note and "50.0 mm" in note and "450 mm" in note
    assert "500 mm requested" in note
    # Negative motion cannot be counted as forward travel even when its magnitude is large.
    reverse = drive([0.06, -0.08, 0], [0.08, 0.06, 0])
    combined = _stalled_drives([slipping, reverse])
    assert "-86.0 mm along" in combined and "150.0 mm" in combined and "450 mm" in combined
    assert not _stalled_drives([slipping, drive([-0.03, 0.04, 0], request)])


def test_reach_after_base_motion_labels_stale_ik_only_for_a_measured_fit():
    from examples.hei_rebot.restocking.context import _reach_after_motion

    xy = [0.25601, -0.71001, 0.00898]
    prior = dict(turn=20, query="Coke375", support_hint="possible_floor_carton", bottom_xyz=[0.256, -0.71, 0.009])
    data = dict(
        task=dict(sku="Coke375"),
        sensors=dict(arm_fk={a: dict(mount_xyz=[x, -0.326, 0.36]) for a, x in (("left", 0.531), ("right", 0.071))}),
        episode_context=dict(exploration=dict(turn=22, findings=[prior])),
    )
    g = dict(approach="top", nominal_ik_arms=[])
    proposal = dict(tool="propose_grasps", arguments=dict(sku="Coke375", bottom_xyz=xy), result=dict(candidates=[g]))
    drive = dict(tool="move_base", result=dict(tracking=dict(measured=[0, -0.144, 0])))
    turns = [dict(feedback=dict(exception=None, call_results=[a])) for a in (proposal, drive)]
    note = _reach_after_motion(data, turns)
    assert "turn 20" in note and "472 mm" in note and "426 mm" in note and "does not guarantee IK" in note
    assert "robo.move_base" not in note
    assert not _reach_after_motion(data, [*turns, dict(feedback=dict(call_results=[dict(tool="find_object")]))])
    g["nominal_ik_arms"] = ["right"]
    assert not _reach_after_motion(data, turns)
    g["nominal_ik_arms"] = []
    prior["bottom_xyz"][0] = 0.202
    assert not _reach_after_motion(data, turns)
    data["sensors"]["arm_fk"] = None
    assert not _reach_after_motion(data, turns)


def test_drive_echo_uses_receipts_only_for_repeated_stalled_single_calls():
    from examples.hei_rebot.restocking.context import _drive_echo

    code = "robo.move_base(dy=-0.15)"
    recent = [dict(code=code, feedback=f"move_base requested -0.15 measured {y}") for y in (-0.14, -0.0001, 0)]
    shortened = _drive_echo(recent)
    assert shortened == [dict(feedback=r["feedback"]) for r in recent]
    assert all(r["code"] == code for r in recent)
    for text in ("d=" + code, code + "\nx = 1", code + "; robo.state()", "robo.move_base(dy=-0.15) # changed"):
        assert _drive_echo([dict(r, code=text) for r in recent])[0].get("code") == text
    assert _drive_echo(recent[:1]) == recent[:1]
    assert _drive_echo([*recent, dict(code="robo.state()", feedback="state")])[-1]["code"] == "robo.state()"


@pytest.mark.parametrize(("end", "sign", "limit"), [(-700, 1, "lower"), (0, -1, "upper")])
def test_stalled_lift_does_not_advertise_motor_deadband_as_camera_travel(end, sign, limit):
    from examples.hei_rebot.restocking.context import _active_view, _motion_echo

    tracking = dict(source="lift_encoder_mm", measured=[-0.0015 * sign])
    prior = dict(tool="set_lift", arguments=dict(height_mm=end), result=dict(status="moved", tracking=tracking))
    code = f"robo.set_lift(height_mm={end})"
    row = dict(code=code, feedback="set_lift requested [1.04] measured [0.0015]")
    rows = [dict(code="a = 3", feedback=""), row, row]
    data = dict(
        task=dict(task="restock", sku="Coke375", package_height_m=0.21),
        robot=dict(measured=[end + sign * 1.05], target=[end + sign * 0.993]),
        sensors=dict(
            operation_frame="map",
            navigation=dict(pose=[0, 0, 0]),
            cameras=dict(front=dict(floor_view=dict(bottom_ray_m=0.41, height_m=0.613))),
        ),
        prior=[prior],
        episode_context=dict(since_close_mm={}, unchanged_observations=0, exploration=dict(views=[]), recent=rows),
    )
    last_lift = [dict(feedback=dict(call_results=[prior]))]
    note = _active_view(data, last_lift)
    assert f"already the {limit} limit" in note and "1 mm driver tolerance" in note
    assert "remaining travel" not in note and "410 mm" in note
    assert _motion_echo(data, last_lift) == [rows[0], {"feedback": row["feedback"]}, {"feedback": row["feedback"]}]
    assert row["code"] == code and data["prior"][0] is prior
    history = [*last_lift, dict(feedback=dict(call_results=[]))]
    after_query = deepcopy(data)
    after_query["prior"] = [dict(tool="show", result={})]
    after_query["episode_context"]["recent"].append(dict(code="robo.show()", feedback="show ok"))
    assert "driver tolerance" in _active_view(after_query, history)
    assert "code" not in _motion_echo(after_query, history)[2]
    assert _motion_echo(after_query, history)[-1]["code"] == "robo.show()"
    changed = dict(prior, arguments=dict(height_mm=end + 30 * sign))
    history.append(dict(feedback=dict(call_results=[changed])))
    assert "driver tolerance" not in _active_view(after_query, history)
    rows[1] = dict(row, code="z = " + code)
    assert _motion_echo(data, last_lift)[1] == rows[1]
    tracking["measured"] = [0.5]
    assert "driver tolerance" not in _active_view(data, last_lift)
    assert _motion_echo(data, last_lift) == rows
    tracking["measured"] = [0]
    data["robot"]["target"] = [end + sign]
    assert "driver tolerance" not in _active_view(data, last_lift)
    data["robot"]["target"] = [end]
    prior["arguments"]["height_mm"] = end + sign
    assert "driver tolerance" not in _active_view(data, last_lift)
    prior["arguments"]["height_mm"] = end
    tracking["source"] = "unavailable"
    assert "driver tolerance" not in _active_view(data, last_lift)


def test_repeat_lift_feedback_distinguishes_sent_target_from_actual_travel():
    from examples.hei_rebot.restocking.context import _active_view

    robot = dict(measured=[-457.508], target=[-499.1])
    payload = dict(
        robot=robot,
        task=dict(task="restock"),
        sensors=dict(operation_frame="map", navigation=dict(pose=[0, 0, 0]), cameras=dict(front={})),
        episode_context=dict(since_close_mm={}, unchanged_observations=0, exploration=dict(views=[])),
    )

    def lift(goal=-500, change=0.0, source="lift_encoder_mm", error=-42.492):
        tracking = dict(source=source, measured=[change], error=[error])
        result = dict(status="moved", tracking=tracking)
        call = dict(tool="set_lift", arguments=dict(height_mm=goal), result=result)
        return dict(feedback=dict(call_results=[call]))

    query = dict(feedback=dict(call_results=[dict(tool="show")]))
    history = [lift(), query, lift(change=-0.001)]
    before = deepcopy(history)
    note = _active_view(payload, history)
    assert "2 lift commands" in note and "-500 mm" in note and "-42.49 mm" in note
    assert "encoder" in note and "0.01 mm" in note and "robo." not in note
    assert history == before
    assert "6 lift commands" in _active_view(payload, [lift()] * 8)
    assert not _active_view(payload, [*history, query])
    assert not _active_view(payload, [lift(), *[query] * 5, lift()])
    other_motion = dict(feedback=dict(call_results=[dict(tool="home")]))
    assert not _active_view(payload, [lift(), other_motion, lift()])
    payload["sensors"]["navigation"]["pose"] = None
    assert "2 lift commands" in _active_view(payload, history)
    payload["sensors"]["navigation"]["pose"] = [0, 0, 0]
    payload["episode_context"]["since_close_mm"] = {"left": {}}
    assert "2 lift commands" in _active_view(payload, history)
    for other in (lift(-501), lift(change=0.01), lift(source="unavailable"), lift(error=-0.9)):
        assert not _active_view(payload, [lift(), other, lift()])
    robot["target"] = [-490]
    assert not _active_view(payload, history)
    robot.update(measured=[-499.1], target=[-500])
    assert not _active_view(payload, history)


def test_map_axes_use_only_recent_same_sku_fits_and_current_mounts():
    from examples.hei_rebot.restocking.context import _active_view
    from examples.hei_rebot.restocking.workspace import carton_span

    hands = dict(left=dict(mount_xyz=[0.39, 0.018, 0.26]), right=dict(mount_xyz=[-0.07, 0.016, 0.26]))
    fit = dict(
        turn=13, camera="front", query="Coke375", bottom_xyz=[0.265, -0.81, 0.009], support_hint="possible_floor_carton"
    )
    evidence = dict(turn=14, findings=[fit])
    text = carton_span(evidence, hands, "Coke375")
    assert "left [-125, -828]" in text and "right [335, -826]" in text and "Turn 13" in text
    assert "772 mm" in text and "robo." not in text and "still valid" in text
    assert not carton_span(evidence, hands, "other")
    assert not carton_span(dict(evidence, turn=20), hands, "Coke375")
    assert not carton_span(dict(evidence, findings=[dict(fit, support_hint="likely_shelf")]), hands, "Coke375")
    assert not carton_span(evidence, None, "Coke375")
    payload = dict(
        task=dict(task="restock", sku="Coke375"),
        prior=[dict(tool="move_base")],
        sensors=dict(operation_frame="map", navigation=dict(pose=[0, 0, 0]), cameras=dict(front={}), arm_fk=hands),
        episode_context=dict(since_close_mm={}, unchanged_observations=0, exploration=dict(evidence, views=[])),
    )
    assert "Which measured change" in _active_view(payload, [])
    at_shelf = _active_view(payload, [], lift_risk=True)
    assert "left [-125, -828]" in at_shelf and "Which measured change" not in at_shelf


@pytest.fixture
def shelf_views():
    from examples.hei_rebot.navigation.maps import Shelf, ShelfMap
    from examples.hei_rebot.restocking.order import work_order

    shelf = Shelf("central", "middle", (0.1, 0.2, 0.4), 0.0, 0.4, 0.2, 0.3)

    def request(tick, frame):
        grid = ShelfMap("aisle", "r1", [shelf]).summary()
        grid["view"] = dict(tick=tick, frame_id=frame, stamp=tick * 0.002, camera="front", source="rgbd")
        nav = dict(
            frame="map",
            stamp=tick * 0.002,
            pose=[0.0, 0.0, 0.0],
            localization="front_rgbd_survey_wheel_odometry",
            depth="rgbd",
            map=dict(name="aisle", revision="r1", origin=[0.0, 0.0, 0.0], resolution=0.05, width=40, height=40),
            shelf_map=grid,
        )
        return dict(
            task=work_order("Coke375"),
            robot=dict(ticks=tick, measured=[0.0] * 18, target=[0.0] * 18),
            sensors=dict(
                operation_frame="map",
                navigation=nav,
                front_pose_source="rgbd_survey_wheels_lift_urdf",
                cameras=dict(front=dict(fov_deg=[60, 45])),
                gripper_gap_mm={},
            ),
            images=["front", "left", "right"],
            depth_sources=dict(front="rgbd", left_wrist="none", right_wrist="none"),
        )

    first, second = request(20, 1), request(50, 4)
    first["sensors"]["navigation"]["shelf_map"]["shelves"][0]["occupied"] = [[0.1, 0.05, 0.2, 0.1]]
    second["sensors"]["navigation"]["shelf_map"]["shelves"][0]["free"] = [[0.15, 0.0, 0.4, 0.2]]
    return first, second


def test_sideways_carriage_near_shelf_warns_before_lowering_and_after_stall(shelf_views):
    from examples.hei_rebot.restocking.context import EpisodeContext
    from examples.hei_rebot.restocking.workspace import lift_clearance_note

    request, _ = shelf_views
    nav = request["sensors"]["navigation"]
    # On this heading the shoulder beam extends 303 mm toward the mapped edge.
    nav["pose"] = [0.25, -0.12, 0.0]
    robot = request["robot"]
    robot["measured"][-1] = robot["target"][-1] = -500.0

    def warning():
        _, notes = EpisodeContext().student_observation(history=[], **request)
        return " ".join(n["text"] for n in notes if "carriage" in n["text"])

    text = warning()
    assert "17 mm" in text and "58 mm" in text and "middle" in text
    assert "outward map XY [0.0, -1.0]" in text
    assert "negative dy" in text and "negative dx" not in text
    assert "robo." not in text and "contact confirmed" not in text
    robot["measured"][-1], robot["target"][-1] = -558, -600
    stalled = warning()
    assert "42 mm" in stalled and "raise" in stalled and "same obstruction" in stalled
    track = dict(source="lift_encoder_mm", requested=[-100], measured=[-58])
    descent = dict(tool="set_lift", arguments=dict(height_mm=-600), result=dict(status="moved", tracking=track))
    assert "started at -500 mm" in lift_clearance_note(nav, robot, [descent])["text"]
    assert "started at" not in lift_clearance_note(nav, robot, [descent, dict(tool="move_base")])["text"]
    track["source"] = "unavailable"
    assert "started at" not in lift_clearance_note(nav, robot, [descent])["text"]
    nav["pose"] = [0.25, -0.12, np.pi / 2]
    assert not warning()
    # Rotate shelf and robot a quarter turn about the map origin.
    shelf = nav["shelf_map"]["shelves"][0]
    original = shelf.copy()
    shelf.update(origin=[-0.2, 0.1, 0.4], yaw=np.pi / 2, right_xy=[0.0, 1.0], inward_xy=[-1.0, 0.0])
    nav["pose"] = [0.12, 0.25, np.pi / 2]
    assert "positive dx" in warning()
    shelf.update(original)
    nav["pose"] = [0.25, -0.22, 0.0]
    assert not warning()
    nav["pose"] = [1.0, -0.12, 0.0]
    assert not warning()
    nav["pose"] = [0.25, -0.12, 0.0]
    nav["map"]["revision"] = "r2"
    assert not warning()
    nav["map"]["revision"] = "r1"
    nav["shelf_map"]["view"]["tick"] -= 1
    assert not warning()
    nav["shelf_map"]["view"]["tick"] += 1
    nav["pose"] = None
    assert not warning()


def test_shelf_change_uses_only_the_previous_committed_view_and_rebuilds_for_sft(shelf_views):
    from examples.hei_rebot.restocking.context import EpisodeContext

    first, second = shelf_views
    # Keep the carriage clear so this test isolates changes in shelf occupancy.
    for frame in shelf_views:
        frame["sensors"]["navigation"]["pose"] = [0.0, -0.3, 0.0]
    turn = dict(code="pass", feedback=dict(call_results=[], exception=None))
    ctx = EpisodeContext()
    assert not ctx.student_observation(history=[], **first)[1]
    # A transport retry must neither commit a frame nor replace the previous baseline.
    assert not ctx.student_observation(history=[], **second)[1]
    ctx.student_observation(history=[], **first)
    ctx.record(turn)
    result = ctx.student_observation(history=[turn], **second)
    assert ctx.student_observation(history=[turn], **second) == result
    rebuilt = EpisodeContext()
    rebuilt.student_observation(history=[], **json.loads(json.dumps(first)))
    rebuilt.record(turn)
    assert rebuilt.student_observation(history=[turn], **json.loads(json.dumps(second))) == result
    changes = [note["text"] for note in result[1] if "measured free" in note["text"]]
    assert len(changes) == 1
    (text,) = changes
    assert "shelf_map.shelves[0]" in text and "[175, 75] mm" in text
    assert "frame 1" in text and "frame 4" in text and "possible" in text.lower()
    assert "fallen" not in text and "robo." not in text and "Coke375" not in text
    ctx.record(turn)
    assert not any("measured free" in n["text"] for n in ctx.student_observation(history=[turn, turn], **second)[1])


@pytest.mark.parametrize(
    "change",
    [
        "adjacent",
        "unknown",
        "partial",
        "history_only",
        "new_survey",
        "new_origin",
        "new_grid",
        "different_level",
        "lost_pose",
        "base_drift",
        "lift_drift",
        "stale",
        "no_depth",
        "move_base",
        "navigate",
        "set_lift",
    ],
)
def test_shelf_change_needs_matching_geometry_pose_and_two_fresh_measurements(shelf_views, change):
    from examples.hei_rebot.restocking.context import EpisodeContext

    first, second = shelf_views
    nav = second["sensors"]["navigation"]
    grid = nav["shelf_map"]
    deck = grid["shelves"][0]
    calls = []
    if change == "adjacent":
        deck["free"] = [[0.2, 0.05, 0.4, 0.1]]
    elif change == "unknown":
        deck["free"] = []
    elif change == "partial":
        deck["free"] = [[0.1999, 0.05, 0.4, 0.1]]
    elif change == "history_only":
        deck["history"] = [dict(free=deck["free"], occupied=[], products=[], view=grid["view"])]
        deck["free"] = []
    elif change == "new_survey":
        nav["map"]["revision"] = grid["revision"] = "r2"
    elif change == "new_origin":
        deck["origin"][0] += 0.1
    elif change == "new_grid":
        deck["cell_m"][0] /= 2
    elif change == "different_level":
        deck["level"] = "lower"
    elif change == "lost_pose":
        nav.update(pose=None, localization="unavailable")
    elif change == "base_drift":
        nav["pose"][0] += 0.02
    elif change == "lift_drift":
        second["robot"]["measured"][-1] -= 10
    elif change == "stale":
        grid["view"]["tick"] = 20
    elif change == "no_depth":
        nav["depth"] = "unavailable"
    else:
        calls.append(dict(tool=change, arguments={}, result=dict(status="execution_failed", executed_steps=30)))
    turn = dict(code="pass", feedback=dict(call_results=calls, exception=None))
    ctx = EpisodeContext()
    ctx.student_observation(history=[], **first)
    ctx.record(turn)
    _, notes = ctx.student_observation(history=[turn], **second)
    assert all("measured free" not in note["text"] for note in notes)


def test_neighbor_recovery_instructions_require_sensor_grasp_tools():
    from examples.hei_rebot.restocking.decision import student_prompt

    prompt = student_prompt(grasps=True, navigation=True, sensor_map=True)
    assert "neighbor" in prompt and "original shelf spot" in prompt and "before finish" in prompt
    assert "front RGB-D robo.propose_grasps" in prompt
    assert "original shelf spot" not in student_prompt(grasps=False, navigation=True, sensor_map=True)


def test_workspace_uses_survey_normal_without_picking_a_goal_or_inventing_a_grip():
    from examples.hei_rebot.restocking.workspace import shelf_span

    grip = dict(gap_now=54.0, proposal_before_close=dict(index=1))
    arm = dict(mount_xyz=[-0.2145, -0.58, 0.792], pad_xyz=[0.0336, -0.3927, 0.6079])
    shelf = dict(origin=[0.75, 0.25, 0.5], inward_xy=[1.0, 0.0])
    nav = dict(pose=[-0.31, -0.35, 0], shelf_map=dict(shelves=[shelf, dict(shelf, origin=[0.75, 0.25, 0.9])]))
    sensors = dict(operation_frame="map", arm_fk=dict(right=arm), navigation=nav)
    context = dict(since_close_mm=dict(right=grip), planogram=dict(side="right"))
    note = shelf_span(sensors, context)
    assert note.count("right mount") == 1 and "964 mm" in note and "716 mm" in note
    assert "739 mm" in note and "robo." not in note and "holding" not in note
    shelf.update(origin=[1.0, -1.5, 0.5], inward_xy=[0.0, -1.0])
    nav["shelf_map"]["shelves"] = [shelf]
    assert "920 mm" in shelf_span(sensors, context)
    arm["mount_xyz"][1] = -1.4
    assert not shelf_span(sensors, context)
    arm["mount_xyz"][1] = -0.58
    nav["pose"] = None
    assert not shelf_span(sensors, context)
    nav["pose"] = [0.0, 0.0, 0.0]
    grip["gap_now"] = 0.0
    assert not shelf_span(sensors, context)
    grip["gap_now"] = 54.0
    context["planogram"] = None
    assert not shelf_span(sensors, context)


def test_repeated_shelf_fits_do_not_count_as_a_carton_estimate():
    from examples.hei_rebot.restocking.context import _active_view

    last = dict(
        turn=18, camera="front", sku="Coke375", located=1, candidates=3, hints={"likely_shelf": 1, "unknown": 2}
    )
    ctx = dict(
        exploration=dict(turn=22, views=[dict(last_search=last)], findings=[]),
        unchanged_observations=4,
        since_close_mm={},
    )
    p = dict(
        episode_context=ctx,
        sensors=dict(operation_frame="map", navigation=dict(pose=[0, 0, 0]), cameras=dict(front={})),
        task=dict(task="restock", sku="Coke375"),
    )
    note = _active_view(p, [])
    assert "1 likely shelf" in note and "No floor-carton fit" in note and "robo." not in note
    last["hints"]["possible_floor_carton"] = 1
    assert "No floor-carton fit" not in _active_view(p, [])


def test_latest_translation_note_uses_only_the_synchronized_single_move():
    from examples.hei_rebot.restocking.context import translation_note

    sample = dict(tick=8, source="front_rgbd_map", visual_reason=None)
    sensors = dict(operation_frame="map", navigation=dict(pose=[0, 0, 0]), last_fine_motion=sample)
    data = dict(task=dict(task="restock"), robot=dict(ticks=8), sensors=sensors)
    track = dict(source="front_rgbd_map", requested=[-0.3, 0.4, 0], visual=[0.003, 0.004, 0], wheel=[-0.27, 0.36, 0])
    drive = dict(tool="move_base", result=dict(tracking=track))
    feedback = dict(call_results=[drive])
    history = [dict(feedback=feedback)]
    before = deepcopy(history)
    note = translation_note(data, history)
    assert note["type"] == "text"
    assert "500 mm requested, 5.0 mm observed by front RGB-D" in note["text"]
    assert "1.0% of the request" in note["text"] and "robo." not in note["text"]
    assert history == before
    for updates in (
        dict(requested=[-0.3, 0.4, 0.2]),
        dict(requested=[0, 0, 0]),
        dict(requested=[0.005, 0, 0]),
        dict(visual=[0.03, 0.04, 0]),
        dict(visual=None, source="wheel_odometry_map"),
        dict(visual=None, source="unavailable"),
    ):
        altered = dict(tool="move_base", result=dict(tracking=dict(track, **updates)))
        assert translation_note(data, [dict(feedback=dict(call_results=[altered]))]) is None
    for f in (
        dict(call_results=[]),
        dict(call_results=[drive, drive]),
        dict(feedback, exception="error"),
        dict(call_results=[dict(tool="state", result={})]),
    ):
        assert translation_note(data, [dict(feedback=f)]) is None
    assert translation_note(data, []) is None
    for delta in (
        dict(last_fine_motion=None),
        dict(last_fine_motion=dict(sample, tick=7)),
        dict(last_fine_motion=dict(sample, source="wheel_odometry_map")),
        dict(navigation=dict(pose=None)),
    ):
        assert translation_note(dict(data, sensors=dict(sensors, **delta)), history) is None
    assert translation_note(dict(data, task=dict(task="navigate")), history) is None


def test_active_view_reports_geometry_and_persistent_stalls_only_from_sensor_evidence():
    from examples.hei_rebot.restocking.context import _active_view

    def move(asked, actual):
        track = dict(requested=[asked, 0, 0], visual=[actual, 0, 0], wheel=[asked, 0, 0], source="front_rgbd_map")
        return dict(feedback=dict(call_results=[dict(tool="move_base", result=dict(tracking=track))]))

    data = dict(
        task=dict(task="restock", sku="Coke375", package_height_m=0.21),
        robot=dict(measured=[-699.1]),
        sensors=dict(
            operation_frame="map",
            navigation=dict(pose=[0, 0, 0]),
            cameras=dict(front=dict(floor_view=dict(bottom_ray_m=0.41, height_m=0.613))),
        ),
        episode_context=dict(
            since_close_mm={},
            unchanged_observations=3,
            exploration=dict(views=[dict(last_search=dict(sku="Coke375", camera="front", candidates=2, located=0))]),
        ),
    )
    history = [move(0.3, 0.00004), move(0, 0), dict(feedback=dict(call_results=[])), move(0.3, 0.00002)]
    note = _active_view(data, history)
    assert "2 drives" in note and "600 mm" in note and "0.1 mm" in note
    assert "2 regions" in note and "410 mm" in note and "1 mm down" in note and "699 mm up" in note
    assert "bottom centre ray" in note and "410 mm ahead" not in note
    assert "3 turns" in note
    assert "robo." not in note and "lowering" not in note.lower()
    assert "2 drives" in _active_view(data, history + [move(0, 0.00005)])
    assert "2 drives" not in _active_view(data, history + [move(0, 0.01)])
    assert "2 drives" not in _active_view(data, history + [move(0.3, 0.26)])
    assert "2 drives" not in _active_view(data, history[:1] + [move(-0.3, 0)])
    assert "2 drives" not in _active_view(data, history + [dict(feedback=dict(call_results=[dict(tool="navigate")]))])
    data["episode_context"]["since_close_mm"]["left"] = {}
    loaded = _active_view(data, history)
    assert "2 drives" in loaded and "2 regions" not in loaded and "410 mm" not in loaded
    assert not _active_view(data, [move(0.3, 0.26)])


def test_same_crop_after_a_turn_calls_out_the_missing_measurement_only_when_repeated():
    from examples.hei_rebot.restocking.context import measurement_note

    pose = dict(xy_m=[0.1, 0.2], lift_mm=-500, yaw_deg=45, turn=8)
    previous = dict(camera="front", query="Coke375", seen_from=dict(pose, yaw_deg=0))
    data = dict(
        task=dict(task="restock", sku="Coke375", package_height_m=0.21),
        sensors=dict(
            operation_frame="map",
            gripper_gap_mm={},
            navigation=dict(pose=[0, 0, 0]),
            cameras=dict(front=dict(width=640, height=480)),
        ),
        episode_context=dict(
            last_reach_mm=None,
            since_close_mm={},
            unchanged_observations=2,
            exploration=dict(views=[pose], turn=8, findings=[previous]),
        ),
    )

    def crop(x):
        call = dict(tool="show", result=dict(camera="front", box_xyxy=[x, 200, 640, 480]))
        return dict(code="robo.show()", feedback=dict(call_results=[call], exception=None))

    data["prior"] = crop(400)["feedback"]["call_results"]
    changed = measurement_note(data, [crop(300), crop(400)])["text"]
    assert "Old pixel coordinates" in changed and "robo.find_object" not in changed
    repeated = measurement_note(data, [crop(400), crop(400)])["text"]
    assert "cannot add new RGB or depth" in repeated and "robo.find_object" in repeated
    assert "robo.move_base(" not in repeated and "robo.set_lift(" not in repeated
    data["episode_context"]["unchanged_observations"] = 0
    assert "cannot add new RGB or depth" not in measurement_note(data, [crop(400), crop(400)])["text"]


def test_loaded_crop_summary_keeps_other_cameras_boxes_and_earlier_observations():
    from examples.hei_rebot.restocking.context import _motion_echo

    def crop(camera, x):
        kwargs = dict(camera=camera, box_xyxy=[x, 0, 60, 80])
        return dict(
            code=f'robo.show(camera="{camera}",box_xyxy=[{x},0,60,80])',
            feedback=dict(call_results=[dict(tool="show", result=kwargs)]),
        )

    history = [
        crop("right_wrist", 5),
        crop("right_wrist", 5),
        crop("front", 5),
        crop("right_wrist", 0),
        crop("right_wrist", 5),
    ]
    recent = [dict(code=r["code"], feedback="show ok") for r in history]
    ctx = dict(recent=recent, unchanged_observations=4, since_close_mm={"right": {}})
    payload = dict(sensors=dict(operation_frame="map"), episode_context=ctx)
    summary = _motion_echo(payload, history)
    assert [i for i, r in enumerate(summary) if "code" in r] == [0, 2, 3]
    assert all("code" in r for r in recent)
    ctx["unchanged_observations"] = 2
    assert _motion_echo(payload, history) == recent


def test_repeated_loaded_crops_use_camera_and_last_matched_geometry_not_a_grasp_label():
    from examples.hei_rebot.restocking.context import _motion_echo, _repeated_evidence

    def show(camera):
        result = dict(camera=camera, box_xyxy=[100, 120, 240, 290])
        return dict(feedback=dict(call_results=[dict(tool="show", result=result)]))

    grip = dict(
        gap_then=54.71,
        gap_now=54.64,
        pad_travel=[0, 0, 0],
        proposal_before_close=dict(approach="side", index=1, sku="Coke375", width_mm=57.0, pad_above_bottom_mm=128.9),
    )
    shelf = dict(name="aisle", level=2, origin=[0.75, 0.25, 0.5006])
    sensors = dict(
        operation_frame="map",
        arm_fk={"right": dict(pad_xyz=[0.0, 0.0, 0.6079])},
        navigation=dict(pose=[0.0, 0.0, 0.0], shelf_map=dict(shelves=[shelf])),
    )
    history = [show("right_wrist"), show("front"), show("right_wrist")]
    row = dict(code='robo.show(camera="right_wrist",box_xyxy=[100,120,240,290])', feedback="show ok")
    bound = dict(code="seen = " + row["code"], feedback=row["feedback"])
    ctx = dict(unchanged_observations=3, since_close_mm=dict(right=grip), recent=[row, bound, row])
    payload = dict(sensors=sensors, episode_context=ctx, task=dict(sku="Coke375"))
    assert not _repeated_evidence(payload, history[:2])
    note = _repeated_evidence(payload, history)["text"]
    assert "right_wrist" in note and "54.64" in note and "57" in note
    assert "479.0" in note and "-21.6" in note and "hypothesis" in note
    assert "robo." not in note and "held" not in note
    assert "small motion" in note
    grip["pad_travel"] = [1.0, 0.0, 389.8]
    raised = _repeated_evidence(payload, history)["text"]
    assert "right pad Z change since closing +389.8 mm" in raised
    assert "small motion" not in raised and "held" not in raised and "robo." not in raised
    assert "54.64" in raised and "hypothesis" in raised
    assert _motion_echo(payload, history) == [dict(feedback="show ok"), bound, dict(feedback="show ok")]
    assert all("code" in r for r in ctx["recent"])
    sensors["navigation"]["pose"] = None
    assert "479.0" not in _repeated_evidence(payload, history)["text"]
    ctx["unchanged_observations"] = 1
    assert not _repeated_evidence(payload, history)
    assert _motion_echo(payload, history) == ctx["recent"]


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("error", [None, dict(type="ValueError", message="invalid call")])
def test_measurement_note_preserves_printed_and_exception_rows_without_tools(closed, error):
    from examples.hei_rebot.restocking.context import measurement_note

    feedback = dict(stdout="need floor carton\n", exception=error, call_results=[])
    history = [dict(code="print('need floor carton')", feedback=feedback)]
    prior = Decisions.prior(history)
    expected = [dict(printed=feedback["stdout"])]
    if error:
        expected.append(dict(code=history[0]["code"], exception=str(error)))
    data = dict(
        task=dict(task="restock", sku="Coke375"),
        sensors=dict(operation_frame="map", navigation=dict(pose=[0, 0, 0]), cameras=dict(front={}), gripper_gap_mm={}),
        prior=prior,
        episode_context=dict(
            since_close_mm=dict(right={}) if closed else {},
            unchanged_observations=0,
            last_reach_mm=None,
            exploration=dict(views=[], findings=[]),
        ),
    )
    assert measurement_note(data, history) is None
    assert prior == expected


def test_lift_after_close_compares_actual_travel_and_conditional_geometry():
    from examples.hei_rebot.restocking.context import _lift_after_close

    grip = dict(
        gap_then=54.71,
        gap_now=54.17,
        pad_travel=[-32.3, 305.1, 67.6],
        proposal_before_close=dict(index=1, approach="side", width_mm=57.0, pad_above_bottom_mm=128.9),
    )
    ctx = dict(since_close_mm=dict(right=grip))
    sensors = dict(
        operation_frame="map",
        arm_fk={"right": dict(pad_xyz=[0.0, 0.0, 0.6079])},
        navigation=dict(pose=[0.0, 0.0, 0.0], shelf_map=dict(shelves=[])),
    )
    tracking = dict(source="lift_encoder_mm", requested=[69.25], measured=[64.94])
    call = dict(tool="set_lift", result=dict(tracking=tracking, status="moved"))
    data = dict(sensors=sensors, robot=dict(measured=[-104.29]), episode_context=ctx, prior=[call])
    note = _lift_after_close(data)
    assert "67.6" in note and "54.17" in note and "57" in note and "479.0" in note and "hypothesis" in note
    assert "-700 to 0" in note and "+69.2" in note and "+64.9" in note and "-104.3" in note
    assert "robo." not in note and "held" not in note
    call["result"].update(status="execution_failed", reason="invalid_lift_height")
    tracking["measured"] = [0.0]
    assert "invalid_lift_height" in _lift_after_close(data)
    call["result"]["tracking"] = None
    assert not _lift_after_close(data)
    call["result"]["tracking"] = tracking
    data["prior"] = [dict(omitted_call_results=2), call]
    assert "Last lift requested" in _lift_after_close(data)
    data["prior"].append(dict(code="bad()", exception="unknown function"))
    assert not _lift_after_close(data)
    data["prior"] = [call, dict(tool="image")]
    assert not _lift_after_close(data)
    data["prior"] = [call]
    ctx["since_close_mm"].clear()
    assert not _lift_after_close(data)


@pytest.mark.parametrize("gap", [0.0, 0.03, 0.055, None])
def test_lift_receipt_does_not_suggest_release_when_no_arm_has_measured_clearance(gap):
    from examples.hei_rebot.restocking.context import _lift_after_close

    grips = {"left": dict(gap_then=30.08, gap_now=gap, pad_travel=[0.0, 0.0, -489.0])}
    tracking = dict(source="lift_encoder_mm", requested=[-500.0], measured=[-497.5])
    data = dict(
        episode_context=dict(since_close_mm=grips),
        robot=dict(measured=[-597.5]),
        sensors=dict(operation_frame="map"),
        prior=[dict(tool="set_lift", result=dict(status="moved", tracking=tracking))],
    )
    note = _lift_after_close(data)
    assert "measured -497.5 mm" in note and "left pad Z change since closing -489.0 mm" in note
    assert "releasing" not in note and "advance the restocking order" not in note
    grips["right"] = dict(gap_then=51.0, gap_now=50.1, pad_travel=None)
    assert "releasing" in _lift_after_close(data)
    tracking["measured"] = None
    assert not _lift_after_close(data)


def test_arm_choice_is_tied_to_the_executed_candidate_and_never_inferred_from_rank():
    from examples.hei_rebot.restocking.context import EpisodeContext, measurement_note

    ctx = EpisodeContext()
    robot = dict(ticks=10, measured=[0], target=[0])
    sensors = dict(
        base_from_start_m_rad=None,
        arm_fk={a: dict(pad_xyz=[0.1, 0.2, 0.3]) for a in ("left", "right")},
        gripper_gap_mm={a: dict(measured=54.0, target=0.0) for a in ("left", "right")},
    )

    def cell(*calls):
        turn = dict(
            code="options=robo.propose_grasps()" if calls and calls[0]["tool"] == "propose_grasps" else "pass",
            feedback=dict(exception=None, call_results=list(calls)),
        )
        ctx.record(turn)
        return turn, ctx.observe(["f", "l", "r"], robot, sensors)

    ctx.observe(["f", "l", "r"], robot, sensors)
    g = propose_grasps("Coke375", [0.1, 0.2, 0.05], approach="side")["candidates"][0]
    g = dict(g, nominal_ik_arms=["right"], closing_axis=[0, 1, 0])
    a = dict(g, nominal_ik_arms=[], xyz=[0, 0, 0], pre_xyz=[0, 0.07, 0])
    call = dict(
        tool="propose_grasps",
        arguments=dict(sku="Coke375", bottom_xyz=[0.1, 0.2, 0.05]),
        result=dict(status="completed", candidates=[a, g]),
    )
    turn, state = cell(call)
    msg = measurement_note(
        dict(sensors=sensors, episode_context=state, prior=[call], task=dict(sku="Coke375")), [turn]
    )["text"]
    assert 'options["candidates"][0] neither arm' in msg
    assert 'options["candidates"][1] right' in msg
    assert "right gap 54" in msg
    for candidate, expected in ((a, "neither arm"), (g, "right")):
        single = dict(call, result=dict(status="completed", candidates=[candidate]))
        note = measurement_note(
            dict(sensors=sensors, episode_context=state, prior=[single], task=dict(sku="Coke375")),
            [dict(turn, feedback=dict(exception=None, call_results=[single]))],
        )["text"]
        assert f'options["candidates"][0] {expected}' in note
        assert "Package" in note and "IK" in note
        assert ("Changing the base or lift" in note) == (candidate is a)
    pose = dict(
        tool="move_pose",
        arguments=dict(arm="right", xyz=g["xyz"], quaternion_xyzw=g["quaternion_xyzw"]),
        result=dict(status="moved", executed_steps=1),
    )
    close = dict(tool="set_gripper", arguments=dict(arm="right", gripper=1), result=dict(status="moved"))
    opening = dict(close, arguments=dict(arm="right", gripper=-1))
    cell(pose)
    _, state = cell(close)
    chosen = state["since_close_mm"]["right"]["proposal_before_close"]
    assert chosen["turn"] == 1 and chosen["arm"] == "right" and chosen["index"] == 1
    assert chosen["contact_xyz"] == g["contact_xyz"]
    assert chosen["pad_above_bottom_mm"] == round((g["xyz"][2] - 0.05) * 1000, 1)
    cell(opening)
    wrong = dict(pose, arguments=dict(pose["arguments"], quaternion_xyzw=[0, 0, 0, 1]))
    for invalid in (
        wrong,
        dict(pose, result=dict(status="execution_failed")),
        dict(pose, arguments=dict(pose["arguments"], xyz=g["pre_xyz"])),
    ):
        cell(call, invalid)
        _, state = cell(close)
        assert "proposal_before_close" not in state["since_close_mm"]["right"]
        cell(opening)
    cell(call, pose)
    cell(dict(tool="move_base", arguments={}, result=dict(status="moved")))
    assert "proposal_before_close" not in cell(close)[1]["since_close_mm"]["right"]

    # A query can refresh the scene without moving the hand. Record what the hand actually targeted.
    update = dict(
        tool="find_object",
        result=dict(hint_only=True, objects=[], camera="front", query="Coke375", frame_id=7, capture_tick=10),
    )
    other = propose_grasps("Coke375", [0.101, 0.2, 0.05], approach="side")["candidates"][0]
    check = dict(call, result=dict(status="completed", candidates=[other, a]))
    pre = dict(pose, arguments=dict(pose["arguments"], xyz=g["pre_xyz"]))
    for before, after in (([pose], []), ([pre], [pose, pose])):
        cell(opening)
        cell(call)
        source = ctx.turn
        cell(*before)
        cell(update, check)
        for step in after:
            cell(step)
        pick = cell(close)[1]["since_close_mm"]["right"]["proposal_before_close"]
        assert (pick["turn"], pick["index"], pick["contact_xyz"]) == (source, 1, g["contact_xyz"])

    # Reusing the original variable or selecting a new candidate are both valid.
    cell(opening, call, pre)
    cell(update, check)
    refreshed = ctx.turn
    cell(dict(pose, arguments=dict(pose["arguments"], xyz=other["xyz"], quaternion_xyzw=other["quaternion_xyzw"])))
    pick = cell(close)[1]["since_close_mm"]["right"]["proposal_before_close"]
    assert (pick["turn"], pick["index"]) == (refreshed, 0)

    # If two independent proposals both explain the new command, do not guess the source.
    cell(opening, call, pre)
    cell(update, dict(call))
    cell(pose)
    assert "proposal_before_close" not in cell(close)[1]["since_close_mm"]["right"]

    for changed in (wrong, dict(tool="set_lift", arguments={}, result=dict(status="moved"))):
        cell(opening)
        cell(call, pre)
        cell(update, check)
        cell(changed, pose)
        assert "proposal_before_close" not in cell(close)[1]["since_close_mm"]["right"]


def test_grasp_approach_is_distinct_from_insertion_for_the_explicitly_commanded_candidate():
    from examples.hei_rebot.restocking.context import _approach_note

    def turn(tool, result=None, **arguments):
        call = dict(tool=tool, arguments=arguments, result=result or dict(status="moved"))
        return dict(feedback=dict(call_results=[call]))

    q = [0, 1, 0, 0]
    pre = [0.24, -0.42, 0.32]
    g = dict(
        pre_xyz=pre,
        xyz=[0.24, -0.42, 0.255],
        contact_xyz=[0.24, -0.42, 0.205],
        quaternion_xyzw=q,
        approach="side",
        width_m=0.057,
    )
    alt = dict(g, quaternion_xyzw=[1, 0, 0, 0], contact_xyz=[0.1, 0.2, 0.3])
    proposal = turn("propose_grasps", dict(candidates=[alt, g]))
    approach = turn("move_pose", arm="left", xyz=pre, quaternion_xyzw=q)
    opening = turn("set_gripper", arm="left", gripper=-1)
    history = [proposal, approach, opening]
    sensors = dict(
        operation_frame="map",
        navigation=dict(pose=[0, 0, 0]),
        arm_fk=dict(left=dict(pad_xyz=[0.239, -0.42, 0.32])),
        gripper_gap_mm=dict(left=dict(measured=72.0, target=72.0)),
    )
    payload = dict(sensors=sensors)
    before = deepcopy(history)
    text = _approach_note(payload, history)
    assert "left" in text and "pre_xyz" in text and "65.0 mm" in text
    assert "[1.0, 0.0, -65.0]" in text and "contact_xyz is [0.24, -0.42, 0.205]" in text
    assert "robo." not in text and history == before
    assert not _approach_note(payload, [proposal])
    assert not _approach_note(payload, [turn("propose_grasps", dict(candidates=[g, g])), approach])
    assert not _approach_note(payload, [proposal, turn("move_pose", arm="left", xyz=pre)])
    for action in [
        turn("move_pose", arm="left", xyz=g["xyz"], quaternion_xyzw=q),
        turn("find_object"),
        turn("move_base"),
        turn("set_lift"),
        turn("navigate"),
        turn("move_delta"),
        turn("propose_grasps", dict(candidates=[])),
    ]:
        assert not _approach_note(payload, [*history, action])
    sensors["arm_fk"]["left"]["pad_xyz"] = g["xyz"]
    assert not _approach_note(payload, history)
    sensors["arm_fk"]["left"]["pad_xyz"] = pre
    sensors["gripper_gap_mm"]["left"]["measured"] = 0
    empty = _approach_note(payload, history)
    assert "left encoder reads 0 mm" in empty and "side grasp spans 57 mm" in empty and "-1 opens" in empty
    for gap in [0.03, 31.7, 56.99]:
        sensors["gripper_gap_mm"]["left"]["measured"] = gap
        narrow = _approach_note(payload, history)
        assert f"left encoder reads {gap} mm" in narrow and "side grasp spans 57 mm" in narrow
        assert f"{max(0, gap - 0.055):g} mm nominal clearance" in narrow
        assert "contact_xyz is [0.24, -0.42, 0.205]" in narrow and "65.0 mm" in narrow
        assert "robo." not in narrow and "pads have met" not in narrow
    sensors["gripper_gap_mm"]["left"]["measured"] = None
    unknown = _approach_note(payload, history)
    assert "opening is unavailable" in unknown and "smaller than" not in unknown
    sensors["gripper_gap_mm"]["left"]["measured"] = 57.0
    narrow = _approach_note(payload, history)
    assert "56.945 mm nominal clearance" in narrow and "smaller than" in narrow
    assert "Closing here" not in narrow
    sensors["gripper_gap_mm"]["left"]["measured"] = 57.06
    assert "smaller than" not in _approach_note(payload, history)
    sensors["gripper_gap_mm"]["left"]["measured"] = 72
    sensors["navigation"]["pose"] = None
    assert not _approach_note(payload, history)


def test_repeated_front_fits_keep_sensor_estimates_and_report_horizontal_reach_without_selecting():
    from examples.hei_rebot.restocking.context import measurement_note

    bottle = dict(bottom_xyz=[0.256, -0.7103, 0.0088], pixel_xy=[357, 376], support_hint="possible_floor_carton")
    hit = dict(camera="front", query="Coke375", objects=[bottle], capture_tick=123)
    call = dict(tool="find_object", result=hit)
    turn = dict(code='h = robo.find_object(query="Coke375")', feedback=dict(call_results=[call], exception=None))
    data = dict(
        task=dict(task="restock", sku="Coke375", package_height_m=0.21),
        robot=dict(ticks=123),
        sensors=dict(
            operation_frame="map",
            gripper_gap_mm={},
            navigation=dict(pose=[0, 0, 0]),
            cameras=dict(front={}),
            arm_fk=dict(left=dict(mount_xyz=[0.531, 0.06, 0.36]), right=dict(mount_xyz=[0.071, 0.06, 0.36])),
        ),
        prior=[call],
        episode_context=dict(
            last_reach_mm=None,
            since_close_mm={},
            unchanged_observations=2,
            exploration=dict(views=[], findings=[]),
        ),
    )
    text = measurement_note(data, [turn, turn])["text"]
    assert "Both horizontal distances exceed" in text
    assert "already returned 1" in text and "[0.256, -0.7103, 0.0088]" in text
    assert 'h["objects"][0]["bottom_xyz"]' in text
    assert "robo.move_base(" not in text and "robo.move_pose(" not in text
    data["sensors"]["arm_fk"]["right"]["mount_xyz"][1] -= 0.05
    assert "Both horizontal distances exceed" not in measurement_note(data, [turn, turn])["text"]
    data["robot"]["ticks"] += 1
    assert "already returned" not in measurement_note(data, [turn, turn])["text"]


def test_find_object_compares_cap_heights_only_to_prior_floor_fits_for_the_order():
    from examples.hei_rebot.restocking.context import measurement_note

    fitted = dict(support_hint="likely_shelf", bottom_xyz=[0.02, -0.69, 0.1124])
    partial = dict(support_hint="unknown", bottom_xyz=None, cap_patch_xyz=[0.17, -0.69, 0.32316])
    result = dict(query="Coke375", objects=[fitted, partial])
    prior = [dict(tool="find_object", result=result)]
    history = [dict(feedback=dict(call_results=prior))]
    base = dict(query="Coke375", support_hint="possible_floor_carton", bottom_xyz=[0, 0, 0.0084])
    findings = [dict(base, query="other", bottom_xyz=[0, 0, 0.03])]
    context = dict(last_reach_mm=None, since_close_mm={}, exploration=dict(findings=findings))
    payload = dict(
        task=dict(sku="Coke375", package_height_m=0.2105),
        prior=prior,
        episode_context=context,
        sensors=dict(gripper_gap_mm={}),
    )
    assert measurement_note(payload, history) is None
    findings.extend([base, base.copy()])
    text = measurement_note(payload, history)["text"]
    assert "objects[0] top Z 322.9" in text and "objects[1] top Z 323.2" in text
    assert "[314.5]" in text and "[314.8]" in text and "If" in text
    assert "robo." not in text and "1.5L" not in text
    result["objects"].insert(0, dict(support_hint="unknown", bottom_xyz=None))
    sparse = measurement_note(payload, history)["text"]
    assert "objects[0]" not in sparse
    assert "objects[1] top Z 322.9" in sparse and "objects[2] top Z 323.2" in sparse
    result["query"] = "other"
    assert measurement_note(payload, history) is None
    result.update(query="Coke375", objects=[fitted, base])
    assert measurement_note(payload, history) is None
    result["objects"] = [dict(support_hint="unknown", bottom_xyz=None)]
    assert measurement_note(payload, history) is None
    result["objects"] = [dict(fitted, label="x" * 41000)]
    history[0]["feedback"]["call_results"] = [prior[0], dict(tool="image", result={})]
    payload["prior"] = Decisions.prior(history)
    assert payload["prior"][0]["result"]["objects"]["_omitted"] is True
    assert measurement_note(payload, history) is None


def test_closed_hand_surface_note_uses_measured_pad_distance_without_guessing_a_cap():
    from examples.hei_rebot.restocking.context import measurement_note

    call = dict(tool="pixel_to_world", result=dict(world_xyz=[0.34, 0.27, 0.70], pixel_xy=[450, 250], capture_tick=42))
    history = [dict(feedback=dict(call_results=[call]))]
    gap = dict(measured=30.2, target=0)
    sensors = dict(gripper_gap_mm=dict(left=gap), arm_fk=dict(left=dict(pad_xyz=[0.34, 0.24, 0.66])))
    context = dict(last_reach_mm=None, since_close_mm=dict(left=dict(gap_now=30.2)), exploration=dict(findings=[]))
    payload = dict(prior=[call], robot=dict(ticks=42), episode_context=context, sensors=sensors)
    text = measurement_note(payload, history)["text"]
    assert "[450, 250]" in text and "50 mm from the left pad" in text and "700 mm" in text
    assert "bottle top" not in text and "robo." not in text
    gap["measured"] = 0
    assert "pads have met" in measurement_note(payload, history)["text"]
    gap["measured"] = 30.2
    context["since_close_mm"].clear()
    assert measurement_note(payload, history) is None


def test_zero_command_and_missing_odometry_are_distinct():
    sim = Inputs()
    agent = Agent(sim)
    sim.move_base = lambda **kwargs: dict(status="moved", executed_steps=0)
    first = agent.execute("robo.move_base()")["call_results"][0]["result"]
    assert first["tracking"]["measured"] == [0, 0, 0]

    def missing(**kwargs):
        sim.ticks += 12
        return dict(status="moved", executed_steps=12)

    sim.move_base = missing
    result = agent.execute("robo.move_base(dx=0.1)")["call_results"][0]["result"]
    assert result["tracking"]["measured"] is result["tracking"]["error"] is None
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"


def test_teacher_notes_preserve_only_the_current_public_preamble_and_usage(tmp_path):
    from examples.hei_rebot.restocking import samples

    note = "瓶子仍在左腕画面内。" * 20
    agent = Agent(Inputs())
    observe(agent)
    agent.execute(f"# hypothesis: {note}\n# pending: test lift\nrobo.state()")
    assert observe(agent)[1]["episode_context"]["model_notes"]["hypothesis"] == note[:120]
    agent.execute("robo.state()\n# hypothesis: comment after the command")
    for index, turn in enumerate(agent.history, 1):
        folder = tmp_path / "astra" / f"{index:04d}"
        folder.mkdir(parents=True)
        meta = dict(model="gpt-6.3-astra", reasoning_effort="medium", usage=None)
        if index == 1:
            meta["usage"] = {"reasoning_output_tokens": 17}
        (folder / "metadata.json").write_text(json.dumps(meta))
        (folder / "response.txt").write_text(json.dumps({"code": turn["code"]}))
    samples.write_teacher_notes(tmp_path, agent.history)
    first, second = map(json.loads, (tmp_path / "teacher-notes.jsonl").read_text().splitlines())
    assert first["hypothesis"] == note and first["pending"] == "test lift"
    assert first["reasoning_output_tokens"] == 17 and first["source"] == "astra/0001/response.txt"
    assert first["code"] == agent.history[0]["code"]
    assert first["execution"] == agent.history[0]["feedback"]
    assert second["turn"] == 2 and second["hypothesis"] is None and second["pending"] is None
    assert second["reasoning_output_tokens"] is None
    assert not (tmp_path / "sft.jsonl").exists()


def test_teacher_notes_do_not_publish_an_incomplete_index(tmp_path):
    from examples.hei_rebot.restocking import samples

    turns = [dict(code="robo.state()", feedback={})] * 2
    for index, code in enumerate(("robo.state()", "robo.get_planogram()"), 1):
        folder = tmp_path / "astra" / f"{index:04d}"
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(json.dumps(dict(model="gpt-6.3-astra", reasoning_effort="medium")))
        (folder / "response.txt").write_text(json.dumps({"code": code}))
    with pytest.raises(ValueError, match="differs from the executed cell"):
        samples.write_teacher_notes(tmp_path, turns)
    assert not (tmp_path / "teacher-notes.jsonl").exists()


def test_hypothesis_pending_and_discovery_survive_six_turns_and_reset_per_order(front_rgbd):
    agent = Agent(front_rgbd, segment=lambda image, prompt: dict(prompt=prompt, outlines=[[[0, 0], [1, 2], [2, 0]]]))
    observe(agent)
    agent.execute('# hypothesis: carton out of view\n# pending: inspect floor\nrobo.find_object(query="Coke375")')
    for _ in range(8):
        observe(agent)
        agent.execute("robo.state()")
    data = observe(agent)[1]["episode_context"]
    assert data["model_notes"] == dict(hypothesis="carton out of view", pending="inspect floor")
    assert data["exploration"]["views"][0]["observations"] == 10
    assert data["exploration"]["findings"][0]["camera"] == "front"
    assert data == observe(agent)[1]["episode_context"]
    agent.execute("# pending: check label\nrobo.state()")
    assert observe(agent)[1]["episode_context"]["model_notes"]["pending"] == "check label"
    fresh = observe(Agent(Inputs()))[1]["episode_context"]
    assert fresh["model_notes"] == {} and fresh["exploration"]["findings"] == []


def test_literal_newlines_cannot_turn_a_comment_into_persistent_commands():
    agent = Agent(Inputs())
    observe(agent)
    agent.execute("# hypothesis: carton unseen\nrobo.state()")
    observe(agent)
    feedback = agent.execute(r"# hypothesis: found\n# pending: verify\nprint(robo.get_planogram())")
    assert not feedback["call_results"]
    assert "literal" in feedback["exception"]["message"]
    ctx = observe(agent)[1]["episode_context"]
    assert ctx["model_notes"] == {"hypothesis": "carton unseen"}
    assert ctx["planogram"] is None


def test_model_notes_dont_evict_the_actual_command_from_the_recent_window():
    agent = Agent(Inputs())
    observe(agent)
    note = "Need to find floor carton with Coke375 and identify shelf target location"
    code = "plan = robo.get_planogram()\nprint(plan)"
    agent.execute(
        f"# hypothesis: {note}\n# pending: Check planogram for Coke375 placement, locate floor carton\n{code}"
    )
    current = observe(agent)[1]["episode_context"]
    assert current["recent"][-1]["code"] == code
    assert current["model_notes"]["hypothesis"] == note


def test_search_evidence_survives_revisit_and_is_independent_of_model_notes():
    agent = Agent(Inputs(), segment=lambda image, prompt: dict(prompt=prompt, outlines=[]))
    first = observe(agent)[1]
    agent.execute('# hypothesis: carton found here\nrobo.find_object(query="Coke375")')
    for _ in range(7):
        observe(agent)
        agent.execute("robo.state()")
    ctx = observe(agent)[1]["episode_context"]
    assert ctx["model_notes"]["hypothesis"] == "carton found here"
    assert ctx["exploration"]["views"][-1]["last_search"] == dict(
        turn=1, camera="front", sku="Coke375", candidates=0, located=0, hints={}
    )
    assert "last_search" not in first["episode_context"]["exploration"]["views"][-1]


@pytest.mark.parametrize(("first", "revisit", "bearing"), [(20, 16, 45), (340, 344, 315)])
def test_same_heading_bucket_preserves_earlier_edge_coverage(first, revisit, bearing):
    from examples.hei_rebot.restocking.context import EpisodeContext

    ctx = EpisodeContext()
    sensors = dict(operation_frame="map", cameras=dict(front=dict(fov_deg=[54.81, 42.5])))

    def sample(yaw, *, height=0, commit=True):
        sensors["navigation"] = dict(pose=[0, 0, np.deg2rad(yaw)])
        robot = dict(ticks=ctx.turn, measured=[0] * 17 + [height], target=[0] * 18)
        state = ctx.observe([], robot, sensors)
        if commit:
            ctx.record(dict(code="robo.state()", feedback=dict(exception=None, call_results=[])))
        return state["exploration"]

    sample(first, commit=False)
    assert bearing in sample(revisit, commit=False)["unseen_bearings_deg"]
    assert bearing not in sample(first)["unseen_bearings_deg"]
    sample(180)
    state = sample(revisit)
    assert len(state["views"]) == 2
    assert state["views"][-1]["yaw_deg"] == revisit
    assert state["views"][-1]["observations"] == 2
    assert bearing not in state["unseen_bearings_deg"]
    assert bearing not in sample(180)["unseen_bearings_deg"]
    assert bearing in sample(revisit, height=-150)["unseen_bearings_deg"]


def test_map_view_uses_measured_optical_direction_without_changing_chassis_heading():
    from examples.hei_rebot.restocking.context import EpisodeContext

    ctx = EpisodeContext()
    robot = dict(ticks=1, measured=[0] * 18, target=[0] * 18)
    front = dict(fov_deg=[54.81, 42.5], floor_view=dict(forward_xy=[0, 1]))
    sensors = dict(operation_frame="map", cameras=dict(front=front), navigation=dict(pose=[0, 0, 0]))
    state = ctx.observe([], robot, sensors)["exploration"]
    assert state["views"][-1]["yaw_deg"] == 0
    assert state["unseen_bearings_deg"] == [0, 45, 135, 180, 225, 270, 315]
    ctx.record(dict(code="robo.state()", feedback=dict(exception=None, call_results=[])))

    # A vertical optical axis has no map heading and cannot claim new azimuth coverage.
    front["floor_view"]["forward_xy"] = None
    assert ctx.observe([], robot, sensors)["exploration"]["unseen_bearings_deg"] is None
    ctx.record(dict(code="robo.state()", feedback=dict(exception=None, call_results=[])))
    front["floor_view"]["forward_xy"] = [-1, 0]
    state = ctx.observe([], robot, sensors)["exploration"]
    assert state["unseen_bearings_deg"] == [0, 45, 135, 225, 270, 315]


def test_view_revisits_use_measured_heading_and_height_and_are_independent_of_ari_counts():
    from examples.hei_rebot.restocking.context import EpisodeContext

    ctx = EpisodeContext()

    def observe_view(yaw, lift=0, low=None):
        robot = dict(ticks=1, measured=[0] * 17 + [lift], target=[0] * 18)
        front = dict(fov_deg=[54.8, 42.5])
        if low is not None:
            front["floor_view"] = dict(low_surface_m=low)
        sensors = dict(cameras={"front": front}, base_from_start_m_rad=[0, 0, yaw])
        result = ctx.observe(["a", "b", "c"], robot, sensors)
        ctx.record(dict(code="robo.state()", feedback=dict(exception=None, call_results=[])))
        return result["exploration"]

    observe_view(0)
    observe_view(np.pi, low=0.4)
    again = observe_view(2 * np.pi)
    assert [v["low_surface_m"] for v in again["views"]] == [0.4, None]
    assert again["views"][-1]["observations"] == 2
    assert again["unseen_bearings_deg"] == [45, 90, 135, 225, 270, 315]
    lower = observe_view(0, -200, low=0.0)
    assert lower["unseen_bearings_deg"] == [45, 90, 135, 180, 225, 270, 315]
    assert lower["views"][-1]["low_surface_m"] == 0.0


def test_findings_retain_distinct_carton_candidates_without_inventing_current_locations():
    from examples.hei_rebot.perception.camera import png
    from examples.hei_rebot.restocking.context import EpisodeContext

    context = EpisodeContext()
    robot = dict(ticks=0, measured=[0.0] * 18, target=[0.0] * 18)
    sensors = dict(cameras={"front": dict(fov_deg=None)}, base_from_start_m_rad=[0, 0, 0])
    still = png(np.zeros((6, 8, 3), dtype=np.uint8))
    moved = png(np.ones((6, 8, 3), dtype=np.uint8))
    context.observe([still] * 3, robot, sensors)
    items = [
        dict(bottom_xyz=[x, 0.0, 0.01], support_hint="possible_floor_carton", pixel_xy=[u, 20])
        for x, u in [(0.2, 12), (0.35, 23)]
    ]
    items[0].update(closest_catalog_text="Fanta Zero Orange 500ml", rgb_query_rank=10, catalog_size=11)
    result = dict(hint_only=True, query="Coke375", camera="front", frame_id=2, capture_tick=0, objects=items)
    context.record(
        dict(
            code="robo.find_object(query='Coke375')",
            feedback=dict(call_results=[dict(tool="find_object", result=result)], exception=None),
        )
    )
    after = context.observe(
        [moved, still, still], robot | dict(ticks=12), dict(sensors, base_from_start_m_rad=[1, 0, 1.57])
    )
    findings = after["exploration"]["findings"]
    assert [item["bottom_xyz"][0] for item in findings] == [0.2, 0.35]
    assert all(item["query"] == "Coke375" and "sku" not in item for item in findings)
    assert all(not {"closest_catalog_text", "rgb_query_rank", "catalog_size"}.intersection(x) for x in findings)
    assert all(item["seen_from"]["xy_m"] == [0, 0] and item["turn"] == 1 for item in findings)
    assert len(after["exploration"]["views"]) == 2
    assert after["exploration"]["views"][0]["last_search"]["hints"] == {"possible_floor_carton": 2}
    assert "last_search" not in after["exploration"]["views"][1]


def test_state_only_feedback_explains_the_current_reading_without_choosing_an_action():
    from examples.hei_rebot.restocking.samples import _student_payload

    agent = Agent(Inputs())
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"
    assert agent.execute("s = robo.state()")["exception"] is None
    body = fixture_observation(agent)
    blocks = body["messages"][1]["content"]
    assert blocks[-1]["type"] == "text"
    text = blocks[-1]["text"]
    assert "only read robo.state()" in text and "robot field" in text
    assert "move_base" not in text and "set_lift" not in text
    task = agent.bridge.student.order
    data = _student_payload(body, task, agent.history)
    assert data["robot"] == agent.cells._locals["s"]
    assert data["prior"] == [] and len(agent.history) == 1
    blocks.pop()
    with pytest.raises(ValueError, match="measurement feedback"):
        _student_payload(body, task, agent.history)

    receipt = agent.execute("robo.state()\nprint(robo.get_planogram())")
    assert receipt["exception"] is None
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"
    assert agent.execute("robo.state()\nrobo.get_planogram(side=1)")["exception"]
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"


def test_repeated_front_evidence_uses_the_streak_and_the_same_six_cells_as_sft(front_rgbd):
    from examples.hei_rebot.restocking.samples import _student_payload

    def candidates(image, prompt):
        return dict(prompt=prompt, outlines=[[[0, 0], [1, 2], [2, 0]]])

    agent = Agent(front_rgbd, segment=candidates)
    fixture_observation(agent)
    search = 'robo.find_object(query="Coke375", camera="front")'
    crop = 'robo.show(camera="front", box_xyxy=[1, 0, 6, 5])'

    def submit(code):
        assert not agent.execute(code)["exception"]
        body = fixture_observation(agent)
        _student_payload(body, agent.bridge.student.order, agent.history[-6:])
        return body["messages"][1]["content"][-1]

    assert submit(search)["type"] == "image"
    assert submit(crop)["type"] == "image"
    message = submit(search)["text"]
    assert "same 1 candidate" in message and "0 3D fits" in message
    assert "robo." not in message
    prompt = submit(crop + '\nrobo.image(camera="front")')["text"]
    assert "already inspected front crop [1, 0, 6, 5]" in prompt and "resolution" in prompt
    assert submit(crop.replace("[1,", "[2,"))["type"] == "image"
    assert submit(crop.replace("front", "left_wrist"))["type"] == "image"
    for _ in range(4):
        submit("robo.get_planogram()")
    assert submit(crop)["type"] == "image"
    front_rgbd.rgb = lambda cam: np.full((6, 8, 3), 42, dtype=np.uint8)
    assert submit(crop)["type"] == "image"


def test_unchanged_observations_use_all_rgb_and_motors_without_ticks_or_frame_ids():
    sim = Inputs()
    agent = Agent(sim)
    observe(agent)
    agent.execute("robo.state()")
    sim.ticks += 10
    assert observe(agent)[1]["episode_context"]["unchanged_observations"] == 1
    agent.execute("robo.state()")
    sim.rgb = lambda cam: np.full((6, 8, 3), int(cam == "right_wrist"), dtype=np.uint8)
    assert observe(agent)[1]["episode_context"]["unchanged_observations"] == 0
    agent.execute("robo.state()")
    assert observe(agent)[1]["episode_context"]["unchanged_observations"] == 1
    agent.execute("robo.state()")
    state = sim.state()
    state["measured"][0] += 0.01
    sim.state = lambda: state
    assert observe(agent)[1]["episode_context"]["unchanged_observations"] == 0


def test_sparse_render_noise_does_not_erase_a_repeat_or_accumulate_as_drift():
    from examples.hei_rebot.perception.camera import png
    from examples.hei_rebot.restocking.context import EpisodeContext

    context = EpisodeContext()
    robot = dict(ticks=0, measured=[0.0] * 18, target=[0.0] * 18)
    sensors = dict(base_from_start_m_rad=None, gripper_gap_mm={})
    image = np.full((480, 640, 3), 100, dtype=np.uint8)
    clean = png(image)

    def count(front, wrist=clean):
        state = context.observe([front, clean, wrist], robot, sensors)
        context.record(dict(code="robo.state()", feedback=dict(call_results=[], exception=None)))
        return state["unchanged_observations"]

    assert count(clean) == 0
    assert count(clean) == 1
    assert count(clean) == 2
    image[310, :161] += 1
    assert count(png(image)) == 3
    assert count(png(image, compress_level=1)) == 4
    image[310, :614] = 101
    wrist = np.full_like(image, 100)
    wrist[204, :222, 2] += 2
    assert count(png(image), png(wrist)) == 5  # Each view has its own pixel budget.
    image[310, 100, 0] += 1
    assert count(png(image)) == 6  # Sparse wrist noise can span two levels.
    image[310, 100, 0] += 1
    assert count(png(image)) == 0  # A third step away from the original frame is real change.
    assert count(png(image)) == 1
    image[311, :615, 2] += 1
    assert count(png(image)) == 0  # 615 of 307200 pixels exceeds 0.2%.
    assert count(png(image), png(np.full_like(image, 101))) == 0
    robot["target"][0] = 0.001
    assert count(png(image), png(np.full_like(image, 101))) == 0


def test_gripper_roundoff_does_not_erase_repeats_or_swallow_drift_and_changed_targets():
    from examples.hei_rebot.restocking.context import EpisodeContext

    context = EpisodeContext()
    robot = dict(ticks=0, measured=[0.0] * 18, target=[0.0] * 18)

    def count(gap):
        robot["ticks"] += 4000
        robot["measured"][13] = gap
        state = context.observe(["f", "l", "r"], robot, dict(base_from_start_m_rad=None, gripper_gap_mm={}))
        context.record(dict(code="robo.state()", feedback=dict(call_results=[], exception=None)))
        assert robot["measured"][13] == gap
        return state["unchanged_observations"]

    assert count(-0.0035) == 0
    assert count(-0.0035 + 5.51e-17) == 1
    assert count(-0.0035 - 1.5e-16) == 2
    assert count(-0.0035 - 3e-16) == 0  # Compare to the start of the streak.
    robot["target"][13] = 1e-17
    assert count(-0.0035 - 3e-16) == 0
    assert count(-0.003501) == 0


def test_motion_resets_call_counter_even_if_view_and_motors_stay_identical():
    sim = Inputs()
    sim.move_base = lambda **kw: dict(status="execution_failed", reason="no tracking", executed_steps=0)
    agent = Agent(sim)
    observe(agent)
    agent.execute("robo.state()")
    observe(agent)
    agent.execute("robo.move_base(dx=0.05)")
    context = observe(agent)[1]["episode_context"]
    assert context["unchanged_observations"] == 2
    assert context["turns_without_motion_call"] == 0
    assert "no tracking" in context["recent"][-1]["feedback"]


def test_find_object_uses_public_name_and_same_wrist_image_without_depth():
    sim = Inputs()
    sim.sku = "REN2304-00381"
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[12, 21] = [54, 7, 8]
    sim.rgb = lambda camera: frame if camera == "left_wrist" else np.zeros_like(frame)

    def segment(image, prompt):
        assert prompt == "Fanta Zero Orange 500ml"
        assert image[12, 21].tolist() == [54, 7, 8]
        return dict(prompt=prompt, outlines=[[[19, 10], [41, 10], [41, 34], [19, 34]]])

    agent = Agent(sim, segment=segment)
    order = observe(agent)[1]["task"]
    assert order["product"] == "Fanta Zero Orange 500ml"
    assert order["package_height_m"] == 0.23
    agent.execute('im=robo.image(camera="left_wrist")')
    frame[:] = 0
    query = 'p=robo.find_object(query="REN2304-00381",camera="left_wrist",frame_id=im["frame_id"])'
    feedback = agent.execute(query)
    assert not feedback["exception"]
    hint = observe(agent)[1]["prior"][0]["result"]
    assert hint["hint_only"] and hint["count"] == 1
    obj = hint["objects"][0]
    assert "sku" not in obj and hint["query"] == "REN2304-00381"
    assert agent.cells._locals["p"]["objects"][0]["sku"] == "REN2304-00381"
    assert feedback["call_results"][0]["result"]["objects"][0]["sku"] == "REN2304-00381"
    assert obj["box_xyxy"] == [19, 10, 42, 35] and "polygon_xy" not in obj
    assert obj["bottom_xyz"] is None and obj["reason"] == "no_depth"
    agent.execute('robo.image(camera="left_wrist")')
    assert "expired" in agent.execute(query)["exception"]["message"]
    assert sim.ticks == 42


def test_empty_sku_hint_is_distinct_from_a_failed_service_or_malformed_outline():
    query = 'p=robo.find_object(query="Coke375")'

    def unavailable(frame, prompt):
        raise ValueError("Vision request failed")

    failure = Agent(Inputs(), segment=unavailable).execute(query)
    assert "request failed" in failure["exception"]["message"]
    for outline in ([[1, 1], [2, 2]], [[0, 1], [1, 1], [3, 6]], [[0.5, 1], [1, 1], [1, 2]]):
        agent = Agent(Inputs(), segment=lambda image, prompt, points=outline: dict(prompt=prompt, outlines=[points]))
        assert "outline" in agent.execute(query)["exception"]["message"]
    agent = Agent(Inputs(), segment=lambda image, prompt: dict(prompt=prompt, outlines=[]))
    assert not agent.execute(query)["exception"]
    assert agent.cells._locals["p"]["objects"] == []
    assert agent.cells._locals["p"]["count"] == 0
    assert agent.bridge.call("pixel_to_world", {"pixel_xy": [0, 0]})["reason"] == "no_depth"


def test_teacher_measurements_are_only_available_for_offline_replay():
    agent = Agent(Inputs(), privileged=True)
    with pytest.raises(ValueError, match="offline"):
        agent.request()
    assert {"recall", "tune_segment", "execute_segment"} <= set(agent.cells.tools)
    assert agent.bridge.call("state", {})["restock"]["object_mm"] == Inputs.secret


def test_expired_image_explains_same_cell_usage_without_substituting_the_new_frame(front_rgbd):
    agent = Agent(front_rgbd)
    observe(agent)
    agent.execute('old = robo.image(camera="front")')
    observe(agent)
    query = 'robo.pixel_to_world(pixel_xy=[0,0],frame_id=old["frame_id"])'
    failure = agent.execute(query)
    assert not failure["call_results"]
    message = failure["exception"]["message"]
    assert "expired" in message and "same cell" in message
    _, data = observe(agent)
    assert "same cell" in data["prior"][-1]["exception"]
    retry = agent.execute('old = robo.image(camera="front")\n' + query)
    assert not retry["exception"]
    first, second = retry["call_results"]
    assert first["result"]["frame_id"] == second["result"]["frame_id"]


def test_student_frame_survives_inference_delay_but_not_movement():
    from examples.hei_rebot.perception.spatial import Frame
    from examples.hei_rebot.restocking.online import advance_wait

    sim = Inputs()
    sim.timeline, sim.phase, sim.checks = [], "start", {}

    def step():
        sim.ticks += 1

    sim._step = step

    def move(**kwargs):
        step()
        return dict(status="moved")

    sim.move_base = move

    def capture(cam):
        rgb = sim.rgb(cam)
        rgb[:] = sim.ticks
        depth = np.full((6, 8), float(sim.ticks))
        return Frame(rgb, sim.ticks, depth, np.eye(3), np.eye(4), "predicted")

    def candidates(rgb, prompt):
        assert rgb[0, 0, 0] == 42
        return dict(prompt=prompt, outlines=[[[0, 0], [1, 2], [2, 0]], [[4, 0], [5, 2], [6, 0]]])

    agent = Agent(sim, segment=candidates, capture=capture)
    # This sensor-only fixture has no physical scene for independent order scoring.
    sim.decisions.order_score = None
    assert observe(agent)[1]["depth_sources"] == dict.fromkeys(CAMERAS, "predicted")
    advance_wait(agent, 2)
    result = agent.execute(
        'p=robo.pixel_to_world(pixel_xy=[0,0])\nb=robo.find_object(query="Coke375",frame_id=p["frame_id"])'
    )
    assert not result["exception"]
    p, b = [call["result"] for call in result["call_results"]]
    assert p["world_xyz"] == [21, 21, 42] and p["capture_tick"] == 42
    assert p["depth_source"] == b["depth_source"] == "predicted" and sim.ticks == 44
    assert b["count"] == 2 and all(o["reason"] == "insufficient_geometry" for o in b["objects"])
    assert agent.execute('robo.pixel_to_world(camera="right_wrist",pixel_xy=[0,0],frame_id=p["frame_id"])')["exception"]
    assert not agent.execute("robo.move_base(dx=0.02)")["exception"]
    assert "expired" in agent.execute("robo.pixel_to_world(pixel_xy=[0,0])")["exception"]["message"]
    assert (
        "expired" in agent.execute('robo.pixel_to_world(pixel_xy=[0,0],frame_id=p["frame_id"])')["exception"]["message"]
    )
    assert not agent.execute('im=robo.image()\np2=robo.pixel_to_world(pixel_xy=[0,0],frame_id=im["frame_id"])')[
        "exception"
    ]
    assert agent.cells._locals["p2"]["world_xyz"] == [22.5, 22.5, 45]


def test_motion_then_find_object_requires_new_exposure_in_same_cell():
    from examples.hei_rebot.perception.spatial import Frame

    sim = Inputs()

    def move(**kwargs):
        sim.ticks += 1
        return dict(status="moved")

    sim.move_base = move
    agent = Agent(
        sim,
        capture=lambda cam: Frame(sim.rgb(cam), sim.ticks),
        segment=lambda rgb, prompt: dict(prompt=prompt, outlines=[]),
    )
    prompt, _ = observe(agent)
    query = 'robo.find_object(query="Coke375")'
    failed = agent.execute("robo.move_base(dx=0.02)\n" + query)
    assert [c["tool"] for c in failed["call_results"]] == ["move_base"]
    assert sim.ticks == 43
    assert "robo.image" in failed["exception"]["message"]
    assert "Earlier motions still count" in failed["exception"]["message"]
    assert "motion refresh frames" not in prompt
    # Use the documented sequence after a second motion, without waiting for another model turn.
    cell = 'f = robo.image(camera="front")\nh = robo.find_object(query="Coke375", frame_id=f["frame_id"])'
    assert cell in prompt
    result = agent.execute("robo.move_base(dx=0.02)\n" + cell)
    assert not result["exception"]
    _, image, found = result["call_results"]
    assert found["result"]["frame_id"] == image["result"]["frame_id"]
    assert found["result"]["capture_tick"] == sim.ticks == 44


def test_capture_rejects_mixed_sources_and_wrong_tick():
    from examples.hei_rebot.perception.spatial import Frame

    sim = Inputs()

    def capture(cam):
        return Frame(sim.rgb(cam), tick, np.ones((6, 8)), np.eye(3), np.eye(4), source)

    source, tick = "rgbd", sim.ticks
    agent = Agent(sim, capture=capture)
    fixture_observation(agent)
    source = "predicted"
    assert "source" in agent.execute("robo.image()")["exception"]["message"]
    source, tick = "rgbd", sim.ticks - 1
    assert "tick" in agent.execute("robo.image()")["exception"]["message"]


def test_pixel_tilt_includes_zero_and_round_trips_into_training_without_prior_fits():
    from examples.hei_rebot.perception.spatial import Frame
    from examples.hei_rebot.restocking.samples import _check_measurement, _student_payload

    sim = Inputs()

    def capture(cam):
        return Frame(
            np.zeros((15, 15, 3), np.uint8),
            sim.ticks,
            np.full((15, 15), 0.6),
            [[500, 0, 7.5], [0, 500, 7.5], [0, 0, 1]],
            np.eye(4),
            "predicted",
        )

    agent = Agent(sim, capture=capture)
    fixture_observation(agent)
    call = agent.execute("robo.pixel_to_world(pixel_xy=[7,7])")["call_results"][0]
    assert call["result"]["surface_tilt_deg"] == 0
    body = fixture_observation(agent)
    note = body["messages"][1]["content"][-1]["text"]
    assert "pixel [7, 7] = 0" in note and "90 means vertical" in note
    _student_payload(body, agent.bridge.student.order, agent.history)
    report = dict(steps=42, depth_sources={"front": "predicted"})
    frames = {"front": (1, 42)}
    _check_measurement(call, report, frames)
    for deg in [-0.1, 90.1, float("nan"), None]:
        with pytest.raises(ValueError):
            _check_measurement(dict(call, result=call["result"] | dict(surface_tilt_deg=deg)), report, frames)


def test_training_receipt_must_match_exposure_and_cannot_invent_missing_depth():
    from examples.hei_rebot.restocking.samples import _check_measurement

    agent = Agent(Inputs())
    fixture_observation(agent)
    args = {"pixel_xy": [3, 2]}
    point = agent.bridge.call("pixel_to_world", args)
    report = dict(steps=250, depth_sources={"front": "none"})
    call = dict(tool="pixel_to_world", arguments=args, result=point)
    frames = {"front": (1, 42)}
    _check_measurement(call, report, frames)
    for patch in (
        dict(frame_id=999),
        dict(capture_tick=249),
        dict(camera_xyz=[1, 2, 3]),
        dict(depth_mad_mm=1),
        dict(surface_tilt_deg=0),
    ):
        with pytest.raises(ValueError):
            _check_measurement(dict(call, result=point | patch), report, frames)


def test_training_rejects_hidden_target_in_a_nested_candidate():
    from examples.hei_rebot.restocking.order import product_names
    from examples.hei_rebot.restocking.samples import _check_measurement

    def candidates(image, prompt):
        return dict(prompt=prompt, outlines=[[[0, 0], [1, 2], [2, 0]]])

    agent = Agent(Inputs(), segment=candidates)
    fixture_observation(agent)
    result = agent.execute('b=robo.find_object(query="Coke375")')
    call = result["call_results"][0]
    report = dict(steps=250, depth_sources={"front": "none"})
    frames = {"front": (1, 42)}
    _check_measurement(call, report, frames)
    obj = call["result"]["objects"][0]
    with pytest.raises(ValueError):
        _check_measurement(
            dict(call, result=dict(call["result"], objects=[obj | dict(cap_patch_xyz=[0, 0, 0.22])])), report, frames
        )
    size = len(set(product_names().values()))
    for patch in (
        dict(closest_catalog_text="Fanta Zero Orange 500ml", rgb_query_rank=3, catalog_size=size),
        dict(closest_catalog_text="secret"),
        dict(rgb_query_rank=1),
        dict(catalog_size=size + 1),
        dict(rgb_query_rank=size + 1),
    ):
        bad = dict(call, result=dict(call["result"], objects=[obj | patch]))
        with pytest.raises(ValueError):
            _check_measurement(bad, report, frames)
    call["result"]["objects"][0]["slot_xyz"] = [1, 2, 3]
    with pytest.raises(ValueError, match="slot_xyz"):
        _check_measurement(call, report, frames)


def test_truncated_vision_response_is_a_cell_error(monkeypatch):
    from http.client import IncompleteRead

    from examples.hei_rebot.perception import client

    def truncated(*args, **kwargs):
        raise IncompleteRead(b"broken")

    monkeypatch.setattr(client, "urlopen", truncated)
    agent = Agent(Inputs())
    failure = agent.execute('robo.find_object(query="Coke375")')
    assert "Vision request failed" in failure["exception"]["message"]
    assert agent.execute("p=robo.get_planogram()")["exception"] is None


@pytest.mark.parametrize("bad", [[0] * 17, [0] * 17 + [{"object_mm": [1, 2, 3]}]])
def test_export_rejects_non_motor_data_inside_public_channels(bad):
    from examples.hei_rebot.restocking.samples import _student_payload

    agent = Agent(Inputs())
    body = fixture_observation(agent)
    block = body["messages"][1]["content"][0]
    data = json.loads(block["text"])
    data["robot"]["measured"] = bad
    block["text"] = json.dumps(data)
    with pytest.raises(ValueError, match="public"):
        _student_payload(body, agent.bridge.student.order)


def test_tool_measurements_survive_the_next_request():
    sim = Inputs()
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[10:35, 19:42, 0] = 230
    sim.rgb = lambda camera: frame
    agent = Agent(
        sim, segment=lambda image, prompt: dict(prompt=prompt, outlines=[[[19, 10], [41, 10], [41, 34], [19, 34]]])
    )
    receipt = agent.execute(
        'im=robo.image(pixel_xy=[21,12])\nx=robo.find_object(query="Coke375",frame_id=im["frame_id"])'
    )
    assert not receipt["exception"]
    _, observation = observe(agent)
    before, after = observation["prior"]
    assert before["result"]["rgb"] == [230, 0, 0]
    assert after["result"]["objects"][0]["box_xyxy"] == [19, 10, 42, 35]


def test_bearing_reminder_only_reports_recent_same_place_revisits_in_map_coordinates():
    from examples.hei_rebot.restocking.context import EpisodeContext

    context = EpisodeContext()
    robot = dict(ticks=0, measured=[0.0] * 18, target=[0.0] * 18)
    sensors = dict(operation_frame="map", cameras=dict(front=dict(fov_deg=[65, 50])), gripper_gap_mm={})

    def visit(deg, *, x=0, lift=0, commit=True, held=False):
        robot["measured"][-1] = lift
        sensors["navigation"] = dict(pose=None if deg is None else [x, 0, np.deg2rad(deg)])
        state = context.observe([], robot, sensors)
        if held:
            state["since_close_mm"] = {"left": {}}
        note = context.bearing_note(dict(task=dict(task="restock"), sensors=sensors, episode_context=state))
        if commit:
            context.record(dict(code="robo.state()", feedback=dict(call_results=[], exception=None)))
        return note and note["text"]

    assert not visit(0)
    assert not visit(90)
    assert not visit(90)
    note = visit(0, commit=False)
    assert "headings in degrees were [0.0, 90.0, 0.0]" in note
    assert "[45, 135, 180, 225, 270, 315]" in note and "[0.785, 2.356, 3.142, -2.356, -1.571, -0.785]" in note
    assert "robo." not in note
    assert not visit(0, commit=False, held=True)
    assert visit(0) == note
    assert not visit(90, lift=-120)
    assert not visit(0, x=0.3)
    assert not visit(None)
    assert not visit(90)
    assert not visit(0)


def _search_observation(ctx, tick, height, pose=(0, 0, 0)):
    from examples.hei_rebot.perception.camera import png

    robot = dict(ticks=tick, measured=[0.0] * 17 + [height], target=[0.0] * 18)
    sensors = dict(operation_frame="map", navigation=dict(pose=pose), cameras={"front": dict(fov_deg=[60, 45])})
    photo = png(np.zeros((6, 8, 3), dtype=np.uint8))
    return dict(
        episode_context=ctx.observe([photo] * 3, robot, sensors),
        task=dict(task="restock", sku="Coke375"),
        sensors=sensors,
        robot=robot,
    )


def _search_result(ctx, tick, xyz=None):
    result = dict(
        hint_only=True,
        query="Coke375",
        camera="front",
        frame_id=ctx.turn * 3 + 1,
        capture_tick=tick,
        objects=[dict(bottom_xyz=xyz, pixel_xy=[1, 1], support_hint="possible_floor_carton")],
    )
    ctx.record(
        dict(
            code='robo.find_object(query="Coke375")',
            feedback=dict(call_results=[dict(tool="find_object", result=result)], exception=None),
        )
    )


def test_distinct_carton_fits_survive_one_grid_cell_and_repeated_searches():
    from examples.hei_rebot.restocking.context import EpisodeContext, _bottle_offsets

    ctx = EpisodeContext()
    _search_observation(ctx, 10, -200)
    points = [[0.076, 0.076, 0.009], [0.124, 0.124, 0.009]]
    items = [
        dict(bottom_xyz=xyz, pixel_xy=[i * 40 + 1, 1], support_hint="possible_floor_carton")
        for i, xyz in enumerate(points)
    ]
    result = dict(hint_only=True, query="Coke375", camera="front", frame_id=1, capture_tick=10, objects=items)
    call = dict(tool="find_object", result=result)
    ctx.record(dict(code="pass", feedback=dict(call_results=[call, call], exception=None)))
    payload = _search_observation(ctx, 11, -200)
    payload["task"].update(package_height_m=0.21, max_diameter_mm=60)
    found = payload["episode_context"]["exploration"]["findings"]
    assert [f["bottom_xyz"] for f in found] == points
    note = _bottle_offsets(payload, [dict(frame_id=4, world_xyz=[0.076, 0.076, 0.21])], [])["text"]
    assert "[0] mm" in note and "[68] mm" in note
    # A same-frame candidate must not hide an earlier, distinct bottle in the same carton.
    current = dict(result, frame_id=4, objects=[dict(items[0], bottom_xyz=[0.176, 0.076, 0.009])])
    point = dict(frame_id=4, world_xyz=[0.076, 0.076, 0.21])
    note = _bottle_offsets(payload, [point], [dict(tool="find_object", result=current)])["text"]
    assert "[0] mm" in note and "[68] mm" in note and "[100] mm" in note

    # Crossing a grid boundary by 2 mm is not a third bottle.
    _search_result(ctx, 11, [0.074, 0.076, 0.009])
    after = _search_observation(ctx, 12, -200)["episode_context"]["exploration"]["findings"]
    assert [(item["frame_id"], item["bottom_xyz"][0]) for item in after] == [(1, 0.124), (4, 0.074)]


@pytest.mark.parametrize("empty", [False, True])
def test_requery_of_one_exposure_replaces_its_candidate_list(empty):
    from examples.hei_rebot.restocking.context import EpisodeContext, _low_fits

    ctx = EpisodeContext()
    _search_observation(ctx, 10, -200)

    def fit(x, pixel):
        return dict(bottom_xyz=[x, 0, 0.01], pixel_xy=[pixel, 100], support_hint="possible_floor_carton")

    def search(sku, items):
        result = dict(hint_only=True, camera="front", query=sku, frame_id=1, capture_tick=10, objects=items)
        return dict(tool="find_object", result=result)

    a, b = fit(0.15, 100), fit(0.35, 200)
    unseen = dict(a, bottom_xyz=None, support_hint="unknown")
    calls = [
        search("Coke375", [a, b]),
        search("other", [fit(0.6, 300)]),
        search("Coke375", [] if empty else [b, unseen]),
    ]
    ctx.record(dict(code="pass", feedback=dict(call_results=calls, exception=None)))
    payload = _search_observation(ctx, 11, -200)
    assert [f["pixel_xy"] for f in _low_fits(payload)] == ([] if empty else [[200, 100]])
    findings = payload["episode_context"]["exploration"]["findings"]
    assert [f["query"] for f in findings] == (["other"] if empty else ["other", "Coke375", "Coke375"])


@pytest.mark.parametrize("earlier", [True, False])
def test_recaptured_bottom_never_changes_an_earlier_pixel_height(earlier):
    from examples.hei_rebot.restocking.context import EpisodeContext, _surface_heights

    ctx = EpisodeContext()
    _search_observation(ctx, 42, -100)

    def fit(frame, tick, z):
        obj = dict(bottom_xyz=[0.1, 0, z], pixel_xy=[7, 7], support_hint="possible_floor_carton")
        result = dict(hint_only=True, query="Coke375", camera="front", frame_id=frame, capture_tick=tick, objects=[obj])
        return dict(tool="find_object", result=result)

    def point(frame, tick):
        return dict(
            tool="pixel_to_world",
            result=dict(camera="front", frame_id=frame, capture_tick=tick, pixel_xy=[7, 7], world_xyz=[0.1, 0, 0.2195]),
        )

    calls = [point(1, 42), dict(tool="image", result={}), fit(4, 46, 0.017)]
    if earlier:
        calls.insert(0, fit(1, 42, 0.009))
    turn = dict(code="pass", feedback=dict(call_results=calls, exception=None))
    ctx.record(turn)
    payload = _search_observation(ctx, 46, -100)
    payload["prior"] = calls
    payload["task"].update(package_height_m=0.2105, max_diameter_mm=59)
    note = _surface_heights(payload, [turn])
    if earlier:
        assert "210.5" in note["text"] and "202.5" not in note["text"]
        assert "[9.0]" in note["text"] and "[17.0]" not in note["text"]
    else:
        assert note is None
    calls.append(point(4, 46))
    both = _surface_heights(payload, [turn])["text"]
    assert "202.5" in both
    if earlier:
        assert "[210.5]" in both and both.index("[210.5]") < both.index("[202.5]")


def test_surface_notes_respect_recapture_while_holding_and_label_mixed_frames():
    from examples.hei_rebot.restocking.context import _surface_heights

    def point(frame, tick, angle):
        return dict(
            tool="pixel_to_world",
            result=dict(
                frame_id=frame,
                capture_tick=tick,
                camera="front",
                pixel_xy=[7, 7],
                surface_tilt_deg=angle,
                world_xyz=[0.1, 0.0, 0.3],
            ),
        )

    calls = [point(1, 42, 0), dict(tool="image", result={}), point(4, 46, 45)]
    history = [dict(feedback=dict(call_results=calls))]
    payload = dict(
        robot=dict(ticks=46),
        sensors=dict(arm_fk={"right": dict(pad_xyz=[0, 0, 0.3])}),
        prior=calls,
        episode_context=dict(since_close_mm={"right": {}}, exploration=dict(findings=[])),
    )
    note = _surface_heights(payload, history)["text"]
    assert "pixel [7, 7] = 0" not in note
    assert "pixel [7, 7] = 45" in note and note.count("100 mm from") == 1
    payload["robot"]["ticks"] = 47
    assert _surface_heights(payload, history) is None
    payload["episode_context"]["since_close_mm"].clear()
    note = _surface_heights(payload, history)["text"]
    assert "frame 1 tick 42" in note and "frame 4 tick 46" in note
    assert "pixel [7, 7] = 0" in note and "pixel [7, 7] = 45" in note
    # One old depth query followed by recapture is still old, even without a second depth query.
    calls.pop()
    note = _surface_heights(payload, history)["text"]
    assert "front frame 1 tick 42" in note and "pixel [7, 7] = 0" in note
    payload["task"] = dict(sku="Coke375", max_diameter_mm=59, package_height_m=0.2105)
    payload["episode_context"]["exploration"]["findings"].append(
        dict(query="Coke375", turn=1, frame_id=1, support_hint="possible_floor_carton", bottom_xyz=[0.1, 0, 0.05])
    )
    del calls[0]["result"]["surface_tilt_deg"]
    note = _surface_heights(payload, history)["text"]
    assert "front frame 1 tick 42" in note and "Measured surface Z" in note


def test_two_search_cameras_after_wait_retain_their_capture_site():
    from examples.hei_rebot.restocking.context import EpisodeContext

    ctx = EpisodeContext()
    _search_observation(ctx, 42, -100)
    calls = []
    for camera, frame, tick in (("right_wrist", 4, 44), ("front", 5, 46), ("left_wrist", 6, 46)):
        calls.append(
            dict(
                tool="find_object",
                result=dict(
                    hint_only=True,
                    query="Coke375",
                    camera=camera,
                    frame_id=frame,
                    capture_tick=tick,
                    objects=[dict(bottom_xyz=None, pixel_xy=[1, 1], support_hint=None)],
                ),
            )
        )
    ctx.record(dict(code="pass", feedback=dict(call_results=calls, exception=None)))
    body = _search_observation(ctx, 46, -100, (0.2, 0, 0))
    evidence = body["episode_context"]["exploration"]
    by_camera = {item["camera"]: item["seen_from"] for item in evidence["findings"]}
    assert by_camera["front"] == by_camera["left_wrist"] == dict(xy_m=[0.2, 0], yaw_deg=0, lift_mm=-100)
    assert by_camera["right_wrist"] is None
    assert evidence["views"][-1]["last_search"]["camera"] == "left_wrist"
    assert body == _search_observation(ctx, 46, -100, (0.2, 0, 0))
    ctx.record(dict(code="pass", feedback=dict(call_results=[], exception=None)))
    later = _search_observation(ctx, 48, -100, (0.7, 0, 0))
    assert later["episode_context"]["exploration"]["findings"] == evidence["findings"]


@pytest.mark.parametrize("next_tick", [46, 47])
def test_new_search_after_inference_does_not_repeat_older_missing_bottom(next_tick):
    from examples.hei_rebot.restocking.context import EpisodeContext, _active_view

    ctx = EpisodeContext()
    _search_observation(ctx, 42, -100)
    _search_result(ctx, 42)
    prior = _search_observation(ctx, 44, -100)
    assert "no 3D bottoms" in _active_view(prior, [])
    _search_result(ctx, 46, xyz=[1, 0, 0])
    current = _search_observation(ctx, next_tick, -100)
    assert "no 3D bottoms" not in _active_view(current, [])
    evidence = current["episode_context"]["exploration"]
    view = evidence["views"][-1]
    finding = evidence["findings"][-1]
    if next_tick == 46:
        assert view["last_search"]["located"] == 1 and view["last_search"]["turn"] == 2
        assert finding["seen_from"]["lift_mm"] == -100
    else:
        assert "last_search" not in view and finding["seen_from"] is None
    assert "no 3D bottoms" in _active_view(prior, [])
    assert current == _search_observation(ctx, next_tick, -100)


@pytest.mark.parametrize(("height", "pose"), [(-220, (0, 0, 0)), (-188, (0.018, 0, 0)), (-188, (0, 0, 0.1))])
def test_search_reading_is_never_relocated_within_a_view_bin(height, pose):
    from examples.hei_rebot.restocking.context import EpisodeContext, height_note

    ctx = EpisodeContext()
    for tick, lift in [(42, -100), (44, -188)]:
        _search_observation(ctx, tick, lift)
        _search_result(ctx, tick)
    data = _search_observation(ctx, 46, height, pose)
    assert height_note(data) is None
    evidence = data["episode_context"]["exploration"]
    assert "last_search" not in evidence["views"][-1]
    assert evidence["findings"][-1]["seen_from"]["lift_mm"] == -188


def test_lift_search_interval_uses_recent_failed_depth_fits_without_picking_a_height():
    from examples.hei_rebot.restocking.context import height_note

    def view(height, *, yaw=359, x=0, camera="front", sku="Coke375", count=2, located=0):
        search = dict(camera=camera, sku=sku, candidates=count, located=located)
        return dict(xy_m=[x, 0], yaw_deg=yaw, lift_mm=height, last_search=search)

    def note(*views, held=False, pose=(0, 0, 0)):
        context = dict(exploration=dict(views=views), since_close_mm={"right": {}} if held else {})
        obs = dict(operation_frame="map", navigation=dict(pose=pose))
        return height_note(dict(task=dict(task="restock", sku="Coke375"), episode_context=context, sensors=obs))

    a, b = view(-699), view(-401, yaw=1)
    hint = note(a, b)
    assert "[-699, -401] mm" in hint["text"] and "298 mm" in hint["text"]
    assert "robo." not in hint["text"] and "-550" not in hint["text"]
    assert note(a, b, held=True) is note(a, b, pose=None) is None
    assert note(a, view(-500, count=0), b) is None
    assert note(a, {k: v for k, v in b.items() if k != "last_search"}) is None
    for changes in (dict(yaw=90), dict(x=0.25), dict(camera="left_wrist"), dict(sku="water"), dict(located=1)):
        assert note(a, view(-401, **changes)) is None
    assert note(a, view(-650)) is None
    assert note(a, b, view(-560))["text"].count("159 mm") == 1


def test_current_encoder_gap_supersedes_prior_grip_belief_without_assigning_a_state():
    from examples.hei_rebot.restocking.context import grip_note

    close = dict(gap_then=54.72, gap_now=0.0)
    ctx = dict(since_close_mm=dict(right=close), turns_without_motion_call=3)
    data = dict(episode_context=ctx, robot=dict(ticks=55))
    text = grip_note(data)["text"]
    assert "54.72 mm" in text and "now 0.0 mm" in text and "hypothesis" in text
    assert "robo." not in text and "dropped" not in text and "lost" not in text
    close["gap_now"] = 0.3
    assert grip_note(data) is None
    close["gap_now"] = None
    assert grip_note(data) is None
    close["gap_now"] = 0.0
    ctx["since_close_mm"]["left"] = dict(gap_then=32, gap_now=32)
    assert "left" not in grip_note(data)["text"]
    close["gap_then"] = 0
    assert grip_note(data) is None


def test_lift_uses_measured_height_when_the_motor_is_far_from_the_setpoint():
    from examples.hei_rebot.restocking.context import _lift_travel

    note = _lift_travel(dict(measured=[-39.74], target=[-699.01]))
    assert "encoder -39.74 mm" in note and "target -699.01 mm" in note
    assert "-659.27 mm" in note and "remaining travel" not in note
    assert "obstruction" not in note and "robo." not in note
    assert "remaining travel" in _lift_travel(dict(measured=[-499.5], target=[-500.0]))


@pytest.mark.parametrize("gap_now", [0.01, 0.03, 0.05])
def test_nominal_jaw_overlap_keeps_raw_gap_without_assuming_contact(gap_now):
    from examples.hei_rebot.restocking.context import _grip_geometry, grip_note, measurement_note
    from examples.hei_rebot.restocking.workspace import shelf_span

    grip = dict(
        from_tick=274136,
        to_tick=312783,
        gap_then=30.08,
        gap_now=gap_now,
        pad_travel=[0.1, -0.1, 98.0],
        proposal_before_close=dict(index=1, arm="right", approach="top", width_mm=32.0, pad_above_bottom_mm=245.5),
    )
    ctx = dict(
        since_close_mm=dict(right=grip), last_reach_mm=None, turns_without_motion_call=8, planogram=dict(side="right")
    )
    shelf = dict(name="window", level=2, origin=[0.75, 0.25, 0.5], inward_xy=[1.0, 0.0])
    sensors = dict(
        operation_frame="map",
        navigation=dict(pose=[0, 0, 0], shelf_map=dict(shelves=[shelf])),
        gripper_gap_mm=dict(right=dict(target=0, measured=gap_now)),
        arm_fk=dict(right=dict(mount_xyz=[-0.4, -0.05, 0.4], pad_xyz=[0.02, -0.1, 0.35])),
    )
    payload = dict(episode_context=ctx, sensors=sensors, task={})
    assert not shelf_span(sensors, ctx)
    assert not _grip_geometry(payload)
    diagnostic = measurement_note(payload, [])["text"]
    assert f"{gap_now} mm" in diagnostic and "0.055 mm" in diagnostic and "32 mm" in diagnostic
    assert "nominal" in diagnostic and "pads have met" not in diagnostic
    note = grip_note(payload)["text"]
    assert f"now {gap_now} mm" in note and "30.08 mm" in note
    assert not any(s in diagnostic + note for s in ("dropped", "lost", "robo.", "held", "implied bottom"))
    assert sensors["gripper_gap_mm"]["right"]["measured"] == gap_now == grip["gap_now"]
    for measured in (0.06, 0.3, None):
        grip["gap_now"] = sensors["gripper_gap_mm"]["right"]["measured"] = measured
        assert grip_note(payload) is None
        assert bool(shelf_span(sensors, ctx)) == (measured is not None)
        assert bool(_grip_geometry(payload)) == (measured is not None)


def test_positive_gap_after_a_matched_top_close_is_evidence_not_a_grasp_verdict():
    from examples.hei_rebot.restocking.context import grip_note

    proposal = dict(approach="top", arm="left", width_mm=32, index=0)
    sample = dict(
        from_tick=39746, gap_then=30.07, gap_now=30.04, pad_travel=[0.1, 0.2, 0.0], proposal_before_close=proposal
    )
    data = dict(
        episode_context=dict(since_close_mm=dict(left=sample), turns_without_motion_call=0),
        sensors=dict(operation_frame="map"),
    )
    text = grip_note(data)["text"]
    assert "left close executed at tick 39746" in text
    assert "30.07 mm then, 30.04 mm now" in text and "[0.1, 0.2, 0.0]" in text
    assert "width 32 mm" in text and "contact_xyz" in text and "robo." not in text
    assert "holding" not in text and "success" not in text
    sample["pad_travel"][-1] = 50.0
    assert grip_note(data) is None
    sample["pad_travel"][-1] = 0.0
    proposal["arm"] = "right"
    assert grip_note(data) is None
    proposal["arm"] = "left"
    proposal["approach"] = "side"
    assert "Side proposal width" in grip_note(data)["text"]
    proposal["approach"] = "top"
    del proposal["index"]
    assert grip_note(data) is None
    proposal["index"] = 0
    sample["gap_now"] = 0.0
    assert "current zero gap" in grip_note(data)["text"]


def test_out_of_reach_is_conditioned_on_measured_motion_since_latest_sku_proposal():
    from examples.hei_rebot.restocking.context import _stale_ik

    data = dict(
        task=dict(sku="Coke375"),
        sensors=dict(operation_frame="map", navigation=dict(pose=[0, 0, 0]), arm_fk={"left": {}}),
        episode_context=dict(since_close_mm={}),
    )
    opts = [dict(nominal_ik_arms=[]) for _ in range(2)]
    proposal = dict(
        tool="propose_grasps", arguments=dict(sku="Coke375", bottom_xyz=[1, 2, 3]), result=dict(candidates=opts)
    )
    drive = dict(tool="move_base", result=dict(tracking=dict(measured=[0, 0.04, 0])))
    no_op = dict(tool="move_base", result=dict(tracking=dict(measured=[0, 0, 0])))
    rise = dict(tool="set_lift", result=dict(tracking=dict(measured=[-203.0])))

    def note(*steps):
        hist = [dict(feedback=dict(exception=None, call_results=[s])) for s in (proposal, *steps)]
        return _stale_ik(data, hist)

    assert "Current reach is untested" in note(dict(tool="state"), drive, no_op)
    assert "propose_grasps" in note(rise)
    reverse = dict(tool="move_base", result=dict(tracking=dict(measured=[0, -0.04, 0])))
    assert not note(drive, reverse)
    assert not note(rise, dict(tool="set_lift", result=dict(tracking=dict(measured=[202.9]))))
    assert "Current reach is untested" in note(drive, rise, reverse)
    assert not note(drive, dict(tool="navigate", result=dict(status="reached")))
    assert not note(drive, dict(tool="move_base", result=dict(tracking=dict(measured=None))))
    yaw = dict(tool="move_base", result=dict(tracking=dict(measured=[0.0, 0.0, np.pi])))
    assert not note(yaw, yaw)

    def joint_step(side, angle, tool):
        return dict(
            tool=tool, arguments=dict(arm=side), result=dict(tracking=dict(measured=[angle] + [0.0] * 5 + [0.2]))
        )

    left = joint_step("left", 0.04, "move_pose")
    assert not note(left, joint_step("left", -0.04, "home"))
    assert "Current reach is untested" in note(left, joint_step("right", -0.04, "move_delta"))
    for arm_tool in ("move_pose", "move_delta", "home"):
        joints = [0.0] * 6 + [0.2]
        arm = dict(tool=arm_tool, result=dict(tracking=dict(measured=joints)))
        assert not note(arm)  # Gripper movement alone does not change the IK seed.
        joints[5] = 0.02
        assert "Current reach is untested" in note(arm)
    assert not note(no_op)
    assert not note(dict(tool="move_base", result=dict(tracking=dict(measured=None))))
    for new in ("find_object", "set_gripper", "propose_grasps"):
        assert not note(drive, dict(tool=new, result={}))
    assert not note(drive, *[dict(tool="state") for _ in range(8)])
    opts[1]["nominal_ik_arms"] = ["right"]
    assert not note(drive)
    opts[1]["nominal_ik_arms"] = []
    data["task"]["sku"] = "other"
    assert not note(drive)
    data["task"]["sku"] = "Coke375"
    data["episode_context"]["since_close_mm"] = {"right": {}}
    assert not note(rise)
    data["episode_context"]["since_close_mm"] = {}
    data["sensors"]["navigation"]["pose"] = None
    assert not note(drive)


def test_repeated_front_positions_keep_new_data_despite_unlocated_region_jitter():
    from examples.hei_rebot.restocking.context import _repeated_query

    p = dict(
        task=dict(sku="Coke375"),
        robot=dict(ticks=120),
        episode_context=dict(unchanged_observations=2, since_close_mm={}),
    )

    def turn(*objects, tick=120, query="Coke375", camera="front"):
        r = dict(camera=camera, query=query, objects=objects, capture_tick=tick)
        return dict(feedback=dict(call_results=[dict(tool="find_object", result=r)]))

    bottle = dict(bottom_xyz=[0.26, -0.71, 0.0088], support_hint="possible_floor_carton")
    other = dict(bottom_xyz=None, box_xyxy=[316, 224, 408, 427], visible_z_m=[0.1, 0.2673])
    now = turn(bottle, dict(other, box_xyxy=[316, 225, 408, 426], visible_z_m=[0.1, 0.2675]))
    crop = dict(
        feedback=dict(call_results=[dict(tool="show", result=dict(camera="front", box_xyxy=[327, 374, 390, 480]))])
    )
    # Two fitted positions on the very same tick, separated by an RGB crop.
    assert _repeated_query(p, [turn(bottle, other), crop, now]) is now["feedback"]["call_results"][0]
    assert _repeated_query(p, [turn(bottle, other), crop, now])["result"]["objects"][1]["visible_z_m"] == [0.1, 0.2675]
    for previous in (
        turn(other),
        turn(bottle, other, tick=119),
        turn(bottle, query="other"),
        turn(bottle, camera="right_wrist"),
        turn(dict(bottle, bottom_xyz=[0.261, -0.71, 0.0088])),
        turn(bottle, dict(bottle, bottom_xyz=[0.36, -0.71, 0.0088])),
    ):
        assert _repeated_query(p, [previous, crop, now]) is None
    assert _repeated_query(p, [turn(other), crop, turn(other)]) is None
    # The same camera and SKU must be compared with their last measurement,
    # including a query issued after one or more explicit recaptures.
    earlier = turn(bottle)
    for changed in (turn(other), turn(dict(bottle, bottom_xyz=[0.261, -0.71, 0.0088])), turn()):
        assert _repeated_query(p, [earlier, changed, now]) is None
        changed["feedback"]["call_results"][:0] = [
            dict(tool="image", result=dict(camera=camera)) for camera in ("left_wrist", "front")
        ]
        assert _repeated_query(p, [earlier, changed, now]) is None
    recaptured = turn(bottle)
    recaptured["feedback"]["call_results"].insert(0, dict(tool="image", result=dict(camera="front")))
    assert _repeated_query(p, [recaptured, crop, now]) is now["feedback"]["call_results"][0]
    for unrelated in (turn(other, query="other"), turn(other, camera="right_wrist")):
        assert _repeated_query(p, [earlier, unrelated, now]) is now["feedback"]["call_results"][0]
    p["episode_context"]["since_close_mm"] = {"left": {}}
    assert _repeated_query(p, [turn(bottle), crop, now]) is None


def test_handoff_uses_the_executed_pose_from_the_same_cells_earlier_query():
    from examples.hei_rebot.restocking.context import EpisodeContext, _approach_note, _measurement_note

    bottom = [0.48, -0.3, 0.5]
    pose = propose_grasps("Coke375", bottom, approach="side", yaw_rad=2.35)["candidates"][0]
    other = propose_grasps("Coke375", bottom, approach="side", yaw_rad=1.57)["candidates"][0]
    sensors = dict(
        base_from_start_m_rad=None,
        operation_frame="map",
        navigation=dict(pose=[0, 0, 0]),
        cameras=dict(front=dict(fov_deg=None)),
        arm_fk={"right": dict(pad_xyz=pose["pre_xyz"])},
        gripper_gap_mm={"right": dict(measured=54.0)},
    )
    robot = dict(ticks=10, measured=[0], target=[0])

    def query(*items):
        return dict(
            tool="propose_grasps",
            arguments=dict(sku="Coke375", bottom_xyz=bottom),
            result=dict(status="completed", candidates=list(items)),
        )

    def move(key):
        return dict(
            tool="move_pose",
            arguments=dict(arm="right", xyz=pose[key], quaternion_xyzw=pose["quaternion_xyzw"]),
            result=dict(status="moved"),
        )

    def run(*queries):
        ctx = EpisodeContext()
        history = []
        ctx.observe(["f", "l", "r"], robot, sensors)

        def cell(*calls):
            turn = dict(code="pass", feedback=dict(exception=None, call_results=list(calls)))
            history.append(turn)
            ctx.record(turn)
            return ctx.observe(["f", "l", "r"], robot, sensors)

        cell(*queries)
        cell(move("pre_xyz"))
        note = _approach_note(dict(sensors=sensors), history)
        cell(move("xyz"))
        state = cell(dict(tool="set_gripper", arguments=dict(arm="right", gripper=1), result=dict(status="moved")))
        return note, state["since_close_mm"]["right"].get("proposal_before_close")

    note, chosen = run(query(other, pose), query(other))
    assert "contact_xyz" in note
    assert chosen["index"] == 1 and chosen["turn"] == 1
    assert chosen["contact_xyz"] == pose["contact_xyz"]
    assert chosen["pad_above_bottom_mm"] == round(1000 * (pose["xyz"][2] - bottom[2]), 1)
    latest = propose_grasps("Coke375", bottom, approach="side")["candidates"][1]
    _, chosen = run(query(pose), query(latest))
    assert chosen["width_mm"] != 1000 * latest["width_m"]
    payload = dict(
        sensors=dict(gripper_gap_mm={"right": dict(measured=0.03)}),
        episode_context=dict(last_reach_mm=None, since_close_mm={"right": dict(proposal_before_close=chosen)}),
    )
    note = _measurement_note(payload, [])["text"]
    assert f"before the right gripper closed was {chosen['width_mm']:g} mm wide" in note
    assert "last grasp proposal" not in note
    assert run(query(pose), query(pose)) == ("", None)
    assert run(query(other)) == ("", None)
    assert run(query(pose), dict(tool="set_lift", arguments={}, result=dict(status="moved")), query(other)) == (
        "",
        None,
    )


def test_only_compact_grasp_turns_archive_exact_public_motors_before_execution(front_rgbd):
    agent = Agent(front_rgbd)
    _, initial = observe(agent)
    query = 'robo.propose_grasps(sku="Coke375",bottom_xyz=[0.0172,-0.5444,0.0085],yaw_rad=0.37)'
    reply = agent.execute(f"a={query}\nb={query}")
    assert not reply["exception"]
    assert "observation_motors" not in agent.history[-1]
    raw = agent.bridge.student.state()
    raw["measured"][0] = 0.123456789
    expected = deepcopy(raw)
    body = agent._format_observation(agent.bridge.student.order, raw)
    data = json.loads(body["messages"][1]["content"][0]["text"])
    assert sum(len(c["result"]["candidates"]) for c in data["prior"]) > 3
    assert data["robot"]["measured"][0] == 0.1234568
    raw["measured"][0] = 0.88
    agent.execute("print(1)")
    assert agent.history[-1]["observation_motors"] == expected
    assert set(expected) == set(initial["robot"]) == {"ticks", "names", "measured", "target"}
    assert "observation_motors" not in json.dumps(fixture_observation(agent))
    agent.execute("print(2)")
    assert "observation_motors" not in agent.history[-1]


def test_dense_grasp_prompt_keeps_full_contact_and_execution_geometry():
    from examples.hei_rebot.agent import observation_text

    point = [0.4884123124, -0.3044444432, 0.6392369668246445]
    candidate = dict(
        approach="side",
        contact_xyz=point,
        xyz=point,
        pre_xyz=point,
        closing_axis=point,
        quaternion_xyzw=[0.12345678901, 0.0, 0.0, 0.99234938219],
        nominal_ik_arms=["right"],
        tilt_rad=0.5235987755982988,
        width_m=0.057,
        tcp_offset_m=0.0325,
    )
    first = dict(tool="propose_grasps", result=dict(candidates=[candidate] * 3))
    payload = dict(
        task=dict(sku="Coke375"),
        robot=dict(ticks=42000, names=["j"], measured=[0.123456789], target=[-0.000123456789]),
        prior=[first, dict(tool="state", result={}), dict(omitted_call_results=1)],
        episode_context=dict(recent=[dict(feedback="contact_xyz for all candidates")]),
    )
    assert json.loads(observation_text(payload)) == payload
    payload["prior"].append(dict(tool="propose_grasps", result=dict(candidates=[candidate] * 2)))
    original = deepcopy(payload)
    obj = json.loads(observation_text(payload))
    assert payload == original
    assert obj["episode_context"] == original["episode_context"]
    assert obj["prior"][1:3] == original["prior"][1:3]
    assert json.loads(observation_text(obj)) == obj
    assert obj["robot"]["ticks"] == payload["robot"]["ticks"]
    assert obj["robot"]["measured"] == [0.1234568]
    for i in (0, 3):
        rows = obj["prior"][i]["result"]["candidates"]
        assert len(rows) == len(payload["prior"][i]["result"]["candidates"])
        for item in rows:
            assert item["contact_xyz"] == point
            assert item["nominal_ik_arms"] == ["right"]
            assert item["xyz"] != point
            for field in ("xyz", "pre_xyz", "quaternion_xyzw", "closing_axis", "tilt_rad"):
                np.testing.assert_allclose(item[field], candidate[field], atol=5.1e-8, rtol=0)
