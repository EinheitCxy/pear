"""Navigation shares the public HEI Cell path and stays out of teacher exports."""

import json

import pytest
from test_hei_restock_observation_on_cpu import Inputs, fixture_observation, observe

from examples.hei_rebot.agent import Agent
from examples.hei_rebot.astra import _inputs
from examples.hei_rebot.navigation.control import receipt

COMMAND = "n=robo.navigate(x=1.5,y=-0.2,yaw=0)"


class Navigation:
    """Script the external action result while exercising the real ARI and ledger."""

    def __init__(self, sim, *, status="reached", steps=8):
        self.sim = sim
        self.status = status
        self.steps = steps
        self.receipts = []
        self.released = True

    def observe(self, frame, robot, *, frame_id=None):
        self.frame, self.robot = frame, robot
        return dict(frame="map", revision="aisle-2", tick=frame.tick, frame_id=frame_id)

    def navigate(self, *, x, y, yaw):
        self.sim.ticks += self.steps
        reached = self.status == "reached"
        self.released = reached
        return receipt(
            status=self.status,
            reason=None if reached else "pose_lost",
            target=[x, y, yaw],
            measured=[1.49, -0.2, 0] if reached else None,
            stopped=True if reached else None,
            receipt_id="nav-1",
        )

    def record(self, receipt):
        self.receipts.append(receipt)

    def candidates(self, frame_id, query, regions):
        self.detections = frame_id, query, regions

    def check_released(self):
        if not self.released:
            raise ValueError("stop unconfirmed")


def test_navigation_absent_for_default_and_privileged_cells():
    student = Agent(Inputs())
    assert fixture_observation(student) == fixture_observation(Agent(Inputs(), navigation=None))
    sim = Inputs()
    nav = Navigation(sim)
    privileged = Agent(sim, privileged=True, navigation=nav)
    for agent in (student, privileged):
        with pytest.raises(ValueError, match="offline"):
            agent.request()
        assert "navigate" not in agent.cells.tools
        assert agent.execute(COMMAND)["exception"]
    assert not nav.receipts and sim.ticks == 42


def test_navigation_uses_student_exposure_and_public_motors_for_both_policies(tmp_path):
    sim = Inputs()
    nav = Navigation(sim)
    agent = Agent(sim, navigation=nav)
    body = fixture_observation(agent)
    system, user = body["messages"]
    prompt, images = _inputs(body, tmp_path)
    payload = json.loads(user["content"][0]["text"])
    assert len(images) == 6 and system["content"] in prompt and user["content"][0]["text"] in prompt
    assert "robo.navigate(x=" in system["content"] and "sensors.navigation" in system["content"]
    assert "input JSON" in system["content"] and "robo.state() returns only" in system["content"]
    assert "one variable per line" in system["content"]
    assert "area_rows" in system["content"]
    assert "robo.move_base(" in system["content"]
    assert nav.robot == payload["robot"] and set(nav.robot) == {"ticks", "names", "measured", "target"}
    assert agent.bridge.views.frame_id == 3 and nav.frame is agent.bridge.views.frames["front"][1]
    assert payload["sensors"]["navigation"] == {"frame": "map", "revision": "aisle-2", "tick": 42, "frame_id": 1}
    assert observe(agent)[1]["sensors"]["navigation"]["frame_id"] == 4
    assert "hidden" not in prompt and "base_xyyaw" not in prompt
    reply = agent.execute("s = robo.state()")
    assert set(reply["call_results"][0]["result"]) == {"ticks", "names", "measured", "target"}


@pytest.mark.parametrize(
    "part, expected",
    [("", [-0.1, -0.9]), ("left_half_", [0.1, -0.9]), ("right_half_", [-0.3, -0.9])],
)
def test_navigation_prompt_arithmetic_executes_in_a_cell_with_signed_coordinates(part, expected):
    import math

    from examples.hei_rebot.navigation.maps import Shelf, ShelfMap

    shelf = Shelf("A", 2, (0.3, -1.95, 0.8), math.pi, 0.8, 0.3, 0.3)
    level = ShelfMap("store", "v1", [shelf]).summary()["shelves"][0]
    sim = Inputs()
    agent = Agent(sim, navigation=Navigation(sim))
    examples = [line for line in agent.system.splitlines() if line.startswith("robo.navigate(") and line.endswith(")")]
    marker = "front_" + part + "midpoint_xy"
    assert marker in agent.system
    mx, my = level[marker]
    nx, ny = level["inward_xy"]
    inputs = f"mx = {mx}\nmy = {my}\nnx = {nx}\nny = {ny}\nd = 1.05\na = -1.57\n"
    result = agent.execute(inputs + examples[-1])
    assert result["exception"] is None
    assert result["call_results"][0]["result"]["target"] == pytest.approx([*expected, -1.57])


def test_planogram_does_not_select_or_override_the_policy_navigation_goal():
    from examples.hei_rebot.navigation.maps import Shelf, ShelfMap

    survey = ShelfMap("store", "v1", [Shelf("central", "middle", (0, 1, 0.8), 0, 1, 0.3, 0.3)]).summary()
    spans = {key: [[0.5, 1.2]] for key in ("left", "whole", "right")}
    survey["shelves"][0]["static_standoff_m"] = spans
    sim = Inputs()
    nav = Navigation(sim)
    nav.observe = lambda *args, **kwargs: dict(frame="map", pose=[0, 0, 0], static_envelope_m=0.45, shelf_map=survey)
    agent = Agent(sim, navigation=nav)
    agent.execute("p=robo.get_planogram()")
    prompt, payload = observe(agent)
    assert "Choose the chassis goal x, y and yaw" in prompt
    assert payload["episode_context"]["planogram"]["shelf"] == "central"
    assert payload["sensors"]["navigation"]["shelf_map"] == survey
    assert "navigation_goal" not in payload["episode_context"]
    assert sim.ticks == 42
    for x, y, yaw in [(0.15, -0.2, 0.0), (-0.08, 0.31, -0.6)]:
        result = agent.execute(f"robo.navigate(x={x}, y={y}, yaw={yaw})")
        assert result["exception"] is None
        assert result["call_results"][0]["result"]["target"] == [x, y, yaw]
    assert sim.ticks == 42 + 2 * nav.steps


@pytest.mark.parametrize(
    "status,reason,stopped,has_note",
    [
        ("failed", "no_valid_path", True, True),
        ("failed", "no_valid_control", True, True),
        ("failed", "timeout", True, False),
        ("failed", "no_valid_path", None, False),
        ("canceled", "no_valid_path", True, False),
    ],
)
def test_navigation_measurement_after_images_keeps_hypothesis_and_leaves_next_action_open(
    status, reason, stopped, has_note
):
    sim = Inputs()
    nav = Navigation(sim)
    nav.navigate = lambda **kwargs: receipt(
        status=status,
        reason=reason,
        stopped=stopped,
        receipt_id="nav-2",
        target=[kwargs[k] for k in ("x", "y", "yaw")],
        measured=[0.08, 0.04, -0.03],
    )
    agent = Agent(sim, navigation=nav)
    fixture_observation(agent)
    agent.execute("# hypothesis: The aisle is open\n" + COMMAND)
    blocks = fixture_observation(agent)["messages"][1]["content"]
    payload = json.loads(blocks[0]["text"])
    assert payload["episode_context"]["model_notes"]["hypothesis"] == "The aisle is open"
    assert payload["prior"][-1]["result"]["reason"] == reason
    assert (blocks[-1]["type"] == "text") == has_note
    if has_note:
        text = blocks[-1]["text"]
        expected = "no valid path" if reason == "no_valid_path" else "no valid control"
        assert expected in text and "[1.5, -0.2, 0.0]" in text and "[0.08, 0.04, -0.03]" in text
        if reason == "no_valid_control":
            assert "this particular stance" in text and "remaining options" in text
        assert "robo." not in text
    assert len(nav.receipts) == 1
    agent.execute("print(1)")
    assert fixture_observation(agent)["messages"][1]["content"][-1]["type"] == "image"


@pytest.mark.parametrize(
    "suffix,expected",
    [("robo.state()", True), ("print(robo.get_planogram())", True), ("robo.move_base(dx=0.02)", False)],
)
def test_post_navigation_reads_keep_failed_motion_but_fine_adjustment_supersedes_it(suffix, expected):
    sim = Inputs()
    nav = Navigation(sim)
    sim.move_base = lambda **kwargs: dict(status="moved")
    nav.navigate = lambda **kwargs: receipt(
        status="failed",
        reason="no_valid_path",
        stopped=True,
        receipt_id="nav-1",
        target=[1.5, -0.2, 0],
        measured=[0.1, 0, 0],
    )
    agent = Agent(sim, navigation=nav)
    fixture_observation(agent)
    result = agent.execute(COMMAND + "\n" + suffix)
    assert not result["exception"]
    last = fixture_observation(agent)["messages"][1]["content"][-1]
    assert ("no valid path" in last.get("text", "")) == expected


def test_world_delta_summary_does_not_bridge_an_absolute_navigation_goal():
    sim = Inputs()
    sim.move_base = lambda **kwargs: dict(status="moved")
    agent = Agent(sim, navigation=Navigation(sim, steps=0))
    fixture_observation(agent)
    result = agent.execute("robo.move_base(dx=0.032)\n" + COMMAND)
    assert not result["exception"]
    after = fixture_observation(agent)["messages"][1]["content"][-1]
    assert "Recent chassis motions" not in after.get("text", "")
    result = agent.execute("robo.move_base(dx=0.015)")
    assert not result["exception"]
    text = fixture_observation(agent)["messages"][1]["content"][-1]["text"]
    assert "Requested [15.0" in text and "Requested [32.0" not in text


@pytest.mark.parametrize("steps", [0, 8])
def test_navigation_counts_ticks_expires_frames_and_records_measurements(steps):
    sim = Inputs()
    nav = Navigation(sim, steps=steps)
    agent = Agent(sim, navigation=nav)
    fixture_observation(agent)
    receipt = agent.execute("robo.show(frame_id=1)\n" + COMMAND)
    assert receipt["exception"] is None
    result = receipt["call_results"][-1]["result"]
    assert result["target"] == [1.5, -0.2, 0.0] and result["status"] == "reached"
    assert nav.receipts == [receipt] and agent.history[-1]["feedback"] == receipt
    record = agent.bridge.ledger.records[-1]
    assert record.tool == "navigate" and record.stateful and record.env_steps == steps
    assert record.ok and record.summary["status"] == "reached"
    assert record.summary.get("receipt_id") == "nav-1" and record.summary.get("stopped") is True
    assert not agent.bridge.views.frames and agent.bridge.views.focus is None
    assert not agent.physical_success
    _, after = observe(agent)
    assert after["prior"][-1]["result"] == result
    assert after["sensors"]["navigation"]["tick"] == 42 + steps
    context = after["episode_context"]
    assert context["turns_without_motion_call"] == 0
    summary = context["recent"][-1]["feedback"]
    assert "navigate reached" in summary and "1.49" in summary and "0.01" in summary
    assert "None" not in summary
    assert "expired" in agent.execute("robo.show(frame_id=1)")["exception"]["message"]


@pytest.mark.parametrize("status", ["failed", "canceled", "unavailable"])
def test_navigation_preserves_missing_telemetry_and_allows_policy_to_branch(status):
    sim = Inputs()
    agent = Agent(sim, navigation=Navigation(sim, status=status))
    fixture_observation(agent)
    receipt = agent.execute(COMMAND + '\nif n["status"] != "reached":\n    robo.state()')
    assert receipt["exception"] is None
    nav, state = receipt["call_results"]
    assert state["tool"] == "state" and nav["result"]["status"] == status
    assert not agent.bridge.views.frames
    _, after = observe(agent)
    result = after["prior"][0]["result"]
    assert result["measured"] is result["stopped"] is result["error"] is None
    summary = after["episode_context"]["recent"][-1]["feedback"]
    assert status in summary and "pose_lost" in summary


def test_move_base_waits_for_navigation_release_and_keeps_world_delta_tracking():
    sim = Inputs()

    def move_base(**kwargs):
        sim.ticks += 1
        return dict(status="moved")

    sim.move_base = move_base
    nav = Navigation(sim, status="failed")
    agent = Agent(sim, navigation=nav)
    command = "robo.move_base(dx=0.03,dy=-0.02,dyaw=0.1)"
    blocked = agent.execute(COMMAND + "\n" + command)
    assert blocked["exception"] and "stop unconfirmed" in blocked["exception"]["message"]
    assert sim.ticks == 50 and len(blocked["call_results"]) == 1
    nav.released = True
    (moved,) = agent.execute(command)["call_results"]
    assert sim.ticks == 51
    assert moved["result"]["tracking"]["requested"] == [0.03, -0.02, 0.1]


@pytest.mark.parametrize(
    "args",
    ["1, 0, 0", "x=0,y=0", "x=0,y=0,yaw=1,frame='odom'", "x=True,y=0,yaw=0", "x=0,y=0,yaw=1e999"],
)
def test_only_finite_named_navigation_arguments_can_move(args):
    sim = Inputs()
    nav = Navigation(sim)
    agent = Agent(sim, navigation=nav)
    feedback = agent.execute(f"robo.navigate({args})")
    assert feedback["exception"] and not feedback["call_results"]
    assert sim.ticks == 42 and nav.receipts == [feedback]


def test_find_object_results_reach_navigation_even_when_a_later_call_fails():
    sim = Inputs()
    nav = Navigation(sim)
    agent = Agent(sim, navigation=nav, segment=lambda rgb, prompt: dict(prompt=prompt, outlines=[]))
    fixture_observation(agent)
    feedback = agent.execute('robo.find_object(query="Coke375")\nrobo.navigate(x=0,y=0)')
    assert feedback["exception"] and nav.receipts == [feedback]
    (call,) = feedback["call_results"]
    assert call["tool"] == "find_object" and call["result"]["frame_id"] == 1
    assert call["result"]["capture_tick"] == 42 and call["result"]["objects"] == []
