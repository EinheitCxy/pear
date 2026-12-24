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


def observe(agent):
    body = agent.request()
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
    interact(agent, policy, tmp_path)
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
    previous = agent.request()
    sim.secret = "another hidden value"
    sim.slot = (0.535, -0.12)
    sim.source_index = 11
    assert agent.request() == previous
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
    assert "passed/total" in prompt and "0.613 m" in prompt
    assert "passed/total" not in student_prompt(grasps=False)
    for _, links, pad in _chains().values():
        # Vertical J1 and pad axes allow only their horizontal offsets to add to the span.
        (j1, axis), (j2, _), (j3, _), (j4, _), (j5, wrist_axis), (j6, _) = links
        assert j1[:3, :3] @ axis == pytest.approx([0, 0, 1])
        radius = np.linalg.norm(j1[:2, 3]) + np.linalg.norm((j1[:3, :3] @ j2[:3, 3])[:2])
        radius += np.linalg.norm(j3[:3, 3]) + np.linalg.norm(j4[:3, 3])
        # The axial part of J5->J6 stays fixed through J5 rotation.
        # Combine it with J4->J5 before bounding the remaining transverse component.
        assert np.linalg.norm(wrist_axis) == pytest.approx(1)
        offset = j6[:3, 3]
        axial = wrist_axis * (wrist_axis @ offset)
        radius += np.linalg.norm(j5[:3, 3] + j5[:3, :3] @ axial) + np.linalg.norm(offset - axial)
        radius += np.linalg.norm((pad[:3, :3].T @ pad[:3, 3])[:2])
        assert 0.612 < radius <= 0.613


def test_arm_fk_uses_encoder_angles_and_front_calibration_only(front_rgbd):
    from examples.hei_rebot.restocking.samples import _public_sensors

    assert observe(Agent(Inputs()))[1]["sensors"]["arm_fk"] is None
    state = front_rgbd.state()
    state["target"][:] = state["measured"]
    front_rgbd.state = lambda: state
    agent = Agent(front_rgbd)
    body = agent.request()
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
        pose = propose_grasps("Coke375", [0.1, 0.2, 0.0], approach="top")["candidates"][0]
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
    query = 'result = robo.propose_grasps(sku="Coke375", bottom_xyz=[0.0219,-0.5548,0.0084], approach="top")'
    reply = agent.execute(query)
    assert not reply["exception"]
    original = deepcopy(reply["call_results"][0]["result"])
    observe(agent)
    agent.execute("print(result)")
    recent = observe(agent)[1]["episode_context"]["recent"]
    summary = recent[-2]["feedback"]
    assert "top width_mm 32.0" in summary and "xyz [0.0219, -0.5548, 0.2539]" in summary
    assert "[0] top" in summary and "contact_xyz [0.0219, -0.5548, 0.2024]" in summary
    assert "quaternion_xyzw [1.0, 0.0, 0.0, 0.0]" in summary
    assert "pre_xyz [0.0219, -0.5548, 0.3189]" in summary
    assert "test lift" in prompt and "width_mm" in prompt and "Omitting quaternion_xyzw" in prompt
    assert agent.cells._locals["result"] == original
    assert all(word in prompt for word in ("contact_xyz", "cap", "body", "opposite", "torque", "slip"))
    agent.execute(query.replace('"top"', '"auto"'))
    body = agent.request()
    data = _student_payload(body, agent.bridge.student.order, agent.history)
    options = data["episode_context"]["recent"][-1]["feedback"]
    assert "2 candidates" in options
    assert "[0] side width_mm 56.0 contact_xyz [0.0219, -0.5548, 0.1196]" in options
    assert "[1] top width_mm 32.0 contact_xyz [0.0219, -0.5548, 0.2024]" in options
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
    body = agent.request()
    _student_payload(body, agent.bridge.student.order, agent.history)
    prompt = body["messages"][0]["content"]
    teacher, _ = _inputs(body, tmp_path)
    assert prompt in teacher
    assert "Use CAD for a known upright product with an accurately located bottom centre" in prompt
    assert "Prefer front RGB-D for tilted, fallen or unknown bottles and cans" in prompt
    assert "even if the SKU is known" in prompt
    assert 'robo.propose_grasps(sku=obj["sku"], bottom_xyz=obj["bottom_xyz"]' in prompt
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
    assert g["approach"] == "top" and g["contact_xyz"] != g["xyz"]
    assert g["xyz"][2] != round(g["xyz"][2], 4)
    for field in ("pre_xyz", "xyz"):
        body = agent.request()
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
    query = 'bottle_poses = robo.propose_grasps(sku="Coke375", bottom_xyz=[0.0172,-0.5444,0.0085], approach="top")'
    assert not agent.execute(previous + query)["exception"]
    last = observe(agent)[1]["episode_context"]["recent"][-1]
    assert query in last["code"] and len(last["code"]) <= 512
    assert "actual variable name" in prompt and "separate statement" in prompt
    assert "prior and episode_context are not Python variables" in prompt
    assert "prior" not in agent.cells._locals and "episode_context" not in agent.cells._locals
    next_cell = 'g = bottle_poses["candidates"][0]\nprint(g["contact_xyz"])'
    expected = agent.cells._locals["bottle_poses"]["candidates"][0]["contact_xyz"]
    assert json.loads(agent.execute(next_cell)["stdout"]) == expected


def test_grasp_note_points_to_saved_candidates_without_selecting_one(front_rgbd, tmp_path):
    from examples.hei_rebot.astra import _inputs
    from examples.hei_rebot.restocking.samples import _student_payload

    agent = Agent(front_rgbd)
    observe(agent)
    query = 'robo.propose_grasps(sku="Coke375", bottom_xyz=[0.02, -0.55, 0.008])'
    assert not agent.execute(f"p = {query}\nprint(p)")["exception"]
    body = agent.request()
    note = body["messages"][1]["content"][-1]
    assert note["type"] == "text"
    assert 'p["candidates"][0]' in note["text"] and 'p["candidates"][1]' in note["text"]
    assert "move_pose(" not in note["text"] and "prior[" not in note["text"]
    assert 'g["arm"]' not in note["text"]
    assert note["text"] in _inputs(body, tmp_path)[0]
    _student_payload(body, agent.bridge.student.order, agent.history)
    side = query[:-1] + ', approach="side")'
    assert not agent.execute(f"if 1:\n    side = {side}\nall_poses = {query}")["exception"]
    references = agent.request()["messages"][1]["content"][-1]["text"]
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
        blocks = agent.request()["messages"][1]["content"]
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
        before = agent.request()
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
        assert alternate.request() == before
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
    agent.request()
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
    assert agent.execute("print(robo.state())")["exception"]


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
    initial = agent.request()
    assert initial["messages"][1]["content"][-1]["type"] == "image"
    assert not agent.execute(f'robo.set_gripper(arm="{arm}",gripper=1)')["exception"]
    if focus:
        agent.bridge.views.focus = initial["messages"][1]["content"][2]["image"]
    body = agent.request()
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
    for value in (-0.001, -2.0, 0.01):
        motor["measured"][index] = value
        assert agent.request()["messages"][1]["content"][-1]["type"] == "image"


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
    agent.request()
    assert not agent.execute('robo.move_delta(arm="left",dxyz=[0,0,0.05])')["exception"]
    body = agent.request()
    blocks = body["messages"][1]["content"]
    assert blocks[-1]["type"] == "text" and "left fingers" in blocks[-1]["text"]
    payload = _student_payload(body, agent.bridge.student.order, agent.history)
    assert payload["episode_context"]["since_close_mm"] == {}
    motor["target"][13] = -4.5
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"


def test_opening_estimates_from_the_two_motors_are_checked_during_export():
    from examples.hei_rebot.restocking.samples import _student_payload

    sim = Inputs()
    state = sim.state()
    sim.state = lambda: state
    state["measured"][6], state["target"][6] = -2.0, 0.0
    state["measured"][13], state["target"][13] = 0.0, -4.5
    agent = Agent(sim)
    body = agent.request()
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
        agent.request()
        agent.execute(f"robo.move_base(dx=0.0{i},dy=-0.05,dyaw=0.5)")
    body = agent.request()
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
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"


def test_surface_heights_are_conditional_on_public_carton_fits_and_rebuilt_for_sft(front_rgbd):
    from examples.hei_rebot.restocking.samples import _student_payload

    front_rgbd.data.cam_xpos[0, 2] = 1.3229
    agent = Agent(front_rgbd)
    task = agent.bridge.student.order
    agent.request()
    query = "robo.pixel_to_world(pixel_xy=[3,2])"
    assert not agent.execute(query)["exception"]
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"
    fits = agent.episode_context.findings
    fits[0] = dict(turn=1, query="Other", support_hint="possible_floor_carton", bottom_xyz=[0, 0, 0.03])
    fits[1] = dict(turn=2, query=task["sku"], support_hint="likely_shelf", bottom_xyz=[0, 0, 1.1])
    assert not agent.execute(query)["exception"]
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"
    fits[2] = dict(
        turn=3,
        query=task["sku"],
        support_hint="possible_floor_carton",
        bottom_xyz=[0.7733, 2.0867, 0.0084],
    )
    assert not agent.execute(query)["exception"]
    body = agent.request()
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
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"
    front_rgbd.move_delta = lambda **kw: dict(status="moved", executed_steps=1)
    assert not agent.execute(query + '\nrobo.move_delta(arm="left",dxyz=[0,0,0.05])')["exception"]
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"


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
    agent.request()
    query = 'robo.find_object(query="Coke375")'
    assert not agent.execute(query)["exception"]
    body = agent.request()
    p = _student_payload(body, task, agent.history)
    mounts = p["sensors"]["arm_fk"]
    note = body["messages"][1]["content"][-1]
    assert note["type"] == "text"
    text = note["text"]
    for arm in ("left", "right"):
        distance = np.linalg.norm(np.subtract(mounts[arm]["mount_xyz"][:2], [1.25, 1.75]))
        assert f"{arm} {round(1000 * distance)} mm" in text
    assert "613 mm" in text and "front pixel [1, 1]" in text
    assert "cannot confirm the SKU" in text and "robo." not in text
    assert not agent.execute("robo.show(box_xyxy=[1, 1, 4, 3])")["exception"]
    crop = agent.request()
    blocks = crop["messages"][1]["content"]
    assert blocks[-3]["text"] == "focus" and "3x2 px" in blocks[-1]["text"]
    _student_payload(crop, task, agent.history)
    blocks.pop()
    with pytest.raises(ValueError, match="measurement feedback"):
        _student_payload(crop, task, agent.history)
    assert not agent.execute("robo.show(box_xyxy=[1, 1, 4, 3])")["exception"]
    repeated = agent.request()
    text = repeated["messages"][1]["content"][-1]["text"]
    assert "already inspected front crop" in text and "613 mm" not in text
    _student_payload(repeated, task, agent.history)


def test_front_crop_after_motion_uses_measured_views_and_keeps_the_model_in_control(front_rgbd):
    from examples.hei_rebot.restocking.samples import _student_payload

    def candidates(image, prompt):
        return dict(prompt=prompt, outlines=[[[0, 0], [1, 2], [2, 0]]])

    agent = Agent(front_rgbd, segment=candidates)
    task = agent.bridge.student.order
    search = 'robo.find_object(query="Coke375")'
    crop = 'robo.show(camera="front", box_xyxy=[1, 0, 6, 5])'
    agent.request()
    assert not agent.execute(search)["exception"]
    agent.request()
    assert not agent.execute(crop)["exception"]
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"

    front_rgbd.ticks += 1
    front_rgbd.decisions.odometry.sample(front_rgbd.state(), 0.1)
    agent.request()
    assert not agent.execute(crop + '\nrobo.image(camera="front")')["exception"]
    body = agent.request()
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
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"
    assert not agent.execute(search)["exception"]
    agent.request()
    assert not agent.execute(crop)["exception"]
    repeated = agent.request()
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
    assert "Box 1: top Z 322.9" in text and "Box 2: top Z 323.2" in text
    assert "[314.5]" in text and "[314.8]" in text and "If" in text
    assert "robo." not in text and "1.5L" not in text
    result["query"] = "other"
    assert measurement_note(payload, history) is None
    result.update(query="Coke375", objects=[fitted, base])
    assert measurement_note(payload, history) is None
    result["objects"] = [dict(support_hint="unknown", bottom_xyz=None)]
    assert measurement_note(payload, history) is None


def test_closed_hand_surface_note_uses_measured_pad_distance_without_guessing_a_cap():
    from examples.hei_rebot.restocking.context import measurement_note

    call = dict(tool="pixel_to_world", result=dict(world_xyz=[0.34, 0.27, 0.70], pixel_xy=[450, 250]))
    history = [dict(feedback=dict(call_results=[call]))]
    gap = dict(measured=30.2, target=0)
    sensors = dict(gripper_gap_mm=dict(left=gap), arm_fk=dict(left=dict(pad_xyz=[0.34, 0.24, 0.66])))
    context = dict(last_reach_mm=None, since_close_mm=dict(left=dict(gap_now=30.2)), exploration=dict(findings=[]))
    payload = dict(prior=[call], episode_context=context, sensors=sensors)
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
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"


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
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"
    assert agent.execute("s = robo.state()")["exception"] is None
    body = agent.request()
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
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"
    assert agent.execute("robo.state()\nrobo.get_planogram(side=1)")["exception"]
    assert agent.request()["messages"][1]["content"][-1]["type"] == "image"


def test_repeated_front_evidence_uses_the_streak_and_the_same_six_cells_as_sft(front_rgbd):
    from examples.hei_rebot.restocking.samples import _student_payload

    def candidates(image, prompt):
        return dict(prompt=prompt, outlines=[[[0, 0], [1, 2], [2, 0]]])

    agent = Agent(front_rgbd, segment=candidates)
    agent.request()
    search = 'robo.find_object(query="Coke375", camera="front")'
    crop = 'robo.show(camera="front", box_xyxy=[1, 0, 6, 5])'

    def submit(code):
        assert not agent.execute(code)["exception"]
        body = agent.request()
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


def test_teacher_keeps_private_measurements_and_references():
    agent = Agent(Inputs(), privileged=True)
    _, data = observe(agent)
    assert "depth_sources" not in data
    assert data["robot"]["restock"]["object_mm"] == Inputs.secret
    assert {"recall", "tune_segment", "execute_segment"} <= set(agent.cells.tools)
    assert agent.bridge.call("state", {})["restock"] == data["robot"]["restock"]
    assert {"segment", "locate"} <= set(agent.cells.tools)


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


def test_capture_rejects_mixed_sources_and_wrong_tick():
    from examples.hei_rebot.perception.spatial import Frame

    sim = Inputs()

    def capture(cam):
        return Frame(sim.rgb(cam), tick, np.ones((6, 8)), np.eye(3), np.eye(4), source)

    source, tick = "rgbd", sim.ticks
    agent = Agent(sim, capture=capture)
    agent.request()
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
    agent.request()
    call = agent.execute("robo.pixel_to_world(pixel_xy=[7,7])")["call_results"][0]
    assert call["result"]["surface_tilt_deg"] == 0
    body = agent.request()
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
    agent.request()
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
    agent.request()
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
    body = agent.request()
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


def test_export_keeps_student_inputs_and_rejects_privileged_data(tmp_path, front_rgbd):
    from examples.hei_rebot.evaluation.order import CHECKS
    from examples.hei_rebot.restocking.samples import export_verified

    agent = Agent(front_rgbd)
    body = agent.request()
    code = 'p=robo.get_planogram()\nh=robo.recall(segment="insert")\nrobo.finish(status="success",summary="Released")'
    checks = dict.fromkeys(CHECKS, True)
    matched = "hei_object_stock_Coke375_18"
    report = dict(
        controller="astra_student_tools",
        depth_sources=agent.bridge.views.depth_sources.copy(),
        privileged=False,
        grasp_assist=False,
        success=True,
        physical_success=True,
        steps=250,
        ledger_steps=250,
        cells=1,
        claim="success",
        scoring="order",
        episode=Inputs.episode,
        elapsed_s=0.5000000000000003,
        checks=checks,
        order=agent.bridge.student.order,
        planogram=agent.bridge.student.plan,
        order_score=dict(
            success=True,
            samples=250,
            checks=checks,
            matched_object=matched,
            supported_objects=[matched],
            max_quantity=1,
        ),
    )
    calls = [
        dict(tool="get_planogram", arguments={}, result=report["planogram"]),
        dict(tool="recall", result=None),
        dict(tool="finish", arguments=dict(status="success", summary="Released"), result=dict(status="finished")),
    ]
    turn = dict(code=code, feedback=dict(exception=None, call_results=calls))
    source = tmp_path / "astra" / "0001"
    source.mkdir(parents=True)
    meta = dict(model="gpt-6.3-astra", reasoning_effort="medium", returncode=0)
    (source / "metadata.json").write_text(json.dumps(meta))
    (source / "response.txt").write_text(json.dumps(dict(code=code)))
    (tmp_path / "turns.json").write_text(json.dumps([turn]))
    (tmp_path / "report.json").write_text(json.dumps(report))
    requests = tmp_path / "requests.jsonl"
    requests.write_text(json.dumps(Agent(Inputs(), privileged=True).request()))
    with pytest.raises(ValueError, match="public"):
        export_verified(tmp_path)
    assert not (tmp_path / "sft.jsonl").exists()
    for patch in (
        {"sensors": {"slot_xyz_m": [0.53, -0.14, 0.6]}},
        {"task": "Move Coke375 from floor carton row 1, column 1 to world XY [0.535, 0.13]"},
        {"task": dict(report["order"], source_index=0)},
        {"slot_mm": [535, 130, 605]},
        {"reviewed_notes": "hidden pose"},
        {"depth_sources": {"front": "sim_rgbd"}},
        {"depth_sources": dict.fromkeys(CAMERAS, "hidden pose")},
    ):
        stale = deepcopy(body)
        text = stale["messages"][1]["content"][0]
        text["text"] = json.dumps(json.loads(text["text"]) | patch)
        requests.write_text(json.dumps(stale))
        with pytest.raises(ValueError, match="public"):
            export_verified(tmp_path)
    stale = deepcopy(body)
    stale["messages"][0]["content"] += "\nUse the designated bottle at row 1."
    requests.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="public"):
        export_verified(tmp_path)
    stale = deepcopy(body)
    text = stale["messages"][1]["content"][0]
    payload = json.loads(text["text"])
    payload["prior"] = [dict(tool="recall", result=dict(pads=2, speed_scale=1.0))]
    text["text"] = json.dumps(payload)
    requests.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="prior"):
        export_verified(tmp_path)
    stale = deepcopy(body)
    text = stale["messages"][1]["content"][0]
    payload = json.loads(text["text"])
    payload["episode_context"]["planogram"] = report["planogram"]
    text["text"] = json.dumps(payload)
    requests.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="episode context"):
        export_verified(tmp_path)
    requests.write_text(json.dumps(body))
    calls[-1]["arguments"]["status"] = "stuck"
    (tmp_path / "turns.json").write_text(json.dumps([turn]))
    with pytest.raises(ValueError, match="finish"):
        export_verified(tmp_path)
    calls[-1]["arguments"]["status"] = "success"
    calls.insert(
        1,
        dict(
            tool="segment",
            arguments={"query": "Coke375"},
            result=dict(
                query="Coke375",
                camera="front",
                source="SAM 3.1",
                hint_only=True,
                instances=[dict(box_xyxy=[1, 1, 3, 3], pixel_xy=[2, 2], polygon_xy=[], object_mm=[1, 2, 3])],
            ),
        ),
    )
    (tmp_path / "turns.json").write_text(json.dumps([turn]))
    with pytest.raises(ValueError, match="privileged"):
        export_verified(tmp_path)
    calls.pop(1)
    point = agent.bridge.call("pixel_to_world", {"pixel_xy": [0, 0]})
    calls.insert(1, dict(tool="pixel_to_world", arguments={"pixel_xy": [0, 0]}, result=dict(point, slot_xyz=[0, 1, 2])))
    (tmp_path / "turns.json").write_text(json.dumps([turn]))
    with pytest.raises(ValueError, match="slot_xyz"):
        export_verified(tmp_path)
    calls.pop(1)
    calls[0]["result"] = dict(report["planogram"], slot_xyz_m=[0.535, 0.13, 0.6])
    (tmp_path / "turns.json").write_text(json.dumps([turn]))
    with pytest.raises(ValueError, match="planogram"):
        export_verified(tmp_path)
    calls[0]["result"] = report["planogram"]
    calls[1]["result"] = {"source": "default", "offset_xyz": [0, 0, 0]}
    (tmp_path / "turns.json").write_text(json.dumps([turn]))
    with pytest.raises(ValueError, match="trajectory"):
        export_verified(tmp_path)
    calls[1]["result"] = None
    (tmp_path / "turns.json").write_text(json.dumps([turn]))
    for patch in (
        dict(scoring="designated"),
        dict(elapsed_s=None),
        dict(elapsed_s=0.25),
        dict(elapsed_s=0.49995),
        dict(order_score=dict(report["order_score"], samples=249)),
        dict(order_score=dict(report["order_score"], checks=dict(checks, vacant=False))),
        dict(order_score=dict(report["order_score"], matched_object="hei_object_stock_Coke375XL_18")),
        dict(planogram=dict(report["planogram"], side="right")),
    ):
        (tmp_path / "report.json").write_text(json.dumps(report | patch))
        with pytest.raises(ValueError, match="order"):
            export_verified(tmp_path)
    assert not (tmp_path / "sft.jsonl").exists()
    other_sources = dict(report["depth_sources"], right_wrist="predicted")
    (tmp_path / "report.json").write_text(json.dumps(dict(report, depth_sources=other_sources)))
    with pytest.raises(ValueError, match="depth sources"):
        export_verified(tmp_path)
    (tmp_path / "report.json").write_text(json.dumps(report))
    export_verified(tmp_path)
    sample = json.loads((tmp_path / "sft.jsonl").read_text())
    assert sample["body"] == body and sample["code"] == code

    # Rebuild a later request from a successful query, a failed cell and a local print.
    multi = tmp_path / "multi"
    student = Agent(front_rgbd)
    bodies = []
    for command in ("plan=robo.get_planogram()", "print(missing)", "print(plan)"):
        bodies.append(student.request())
        student.execute(command)
    bodies.append(student.request())
    turns = [*student.history, turn]
    for index, entry in enumerate(turns, 1):
        source = multi / "astra" / f"{index:04d}"
        source.mkdir(parents=True)
        (source / "metadata.json").write_text(json.dumps(meta))
        (source / "response.txt").write_text(json.dumps(dict(code=entry["code"])))
    (multi / "report.json").write_text(json.dumps(report | {"cells": len(turns)}))
    (multi / "turns.json").write_text(json.dumps(turns))
    (multi / "requests.jsonl").write_text("\n".join(map(json.dumps, bodies)))
    export_verified(multi)
    rows = [json.loads(line) for line in (multi / "sft.jsonl").read_text().splitlines()]
    assert [row["turn"] for row in rows] == [1, 4]
    assert rows[-1]["body"] == bodies[-1]

    (tmp_path / "report.json").write_text(json.dumps(dict(report, physical_success=False)))
    with pytest.raises(ValueError, match="physically"):
        export_verified(tmp_path)
