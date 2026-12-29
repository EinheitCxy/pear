"""Retail ARI through real cells. The RGB fixture does not need EGL."""

import json

import numpy as np
import pytest

pytest.importorskip("pyrualean")
pytest.importorskip("rpent")

from examples.hei_rebot.agent import Agent, png
from examples.hei_rebot.cells import Cells


def test_count_from_observation_is_bounded_and_branches_short_circuit():
    events = []
    cells = Cells(("read", "act"))
    code = """row = robo.read()
if row["count"] > 0 and row["count"] <= 3:
    for k in range(row["count"]):
        robo.act(i=k)
if False and missing:
    robo.act(i=3)"""
    cells.execute(code, lambda tool, args: {"count": 2} if tool == "read" else events.append(args["i"]) or {})
    assert events == [0, 1]
    for n in [True, -1, 4, 1.5, "2"]:
        with pytest.raises(ValueError):
            cells.execute(
                "n = robo.read()\nfor k in range(n['count']):\n    robo.act(i=k)",
                lambda tool, args, n=n: {"count": n} if tool == "read" else events.append(args["i"]) or {},
            )
    with pytest.raises(ValueError):
        cells.execute(
            "for i in range(11):\n    for j in range(row['count']):\n        robo.act(i=i)",
            lambda tool, args: events.append(3) or {},
        )
    assert events == [0, 1]


def front():
    frame = np.full((480, 640, 3), 255, np.uint8)
    frame[:140] = [208, 208, 201]
    frame[381:405, 207:268] = [0, 230, 230]
    frame[381:405, 371:432] = [230, 0, 230]
    frame[130:165, 214:249] = [75, 31, 182]
    frame[111:136, 211:277] = [141, 147, 159]
    frame[145:170, 80:122] = [75, 31, 182]
    return frame


def test_rgb_and_plan_are_separate_from_evaluator_and_hidden_slots(tmp_path):
    from examples.hei_rebot.stock_program import decide
    from examples.hei_rebot.stock_teacher import scenario

    case = scenario(4)[0]
    body = stock_body(front())
    code = """p = robo.get_planogram()
stock = robo.get_inventory(sku="spring")
row = robo.scan_sku(lane="A")
if row["items"][1] == p["lanes"]["B"] and stock["status"] == "unknown":
    robo.pick(source="A",tool="grip")
    robo.place(target="buffer")
    robo.pick(source="A",tool="suction")
    robo.place(target="B")
    robo.pick(source="buffer",tool="grip")
    robo.place(target="A")
    robo.finish(finding="misplaced")"""
    ledger = tmp_path / "calls"
    out, _ = decide(case, body, lambda _: code, ledger, turns=1)
    assert out["ok"], out
    before = out["feedback"]["call_results"][:3]
    assert before[2]["result"]["items"] == ["spring", "lager"]
    assert [json.loads(r)["stateful"] for r in ledger.read_text().splitlines()][:4] == [False] * 3 + [True]
    # Swap the scoring fixture without touching the policy observation.
    other, _ = decide(scenario(2)[0], body, lambda _: code, turns=1)
    assert not other["ok"] and other["feedback"]["call_results"][:3] == before
    invalid, _ = decide(case, body, lambda _: "robo.camera_meta()", turns=1)
    assert not invalid["ok"]


def stock_body(frame):
    from examples.hei_rebot.stock_teacher import SYSTEM, brief, scenario

    blocks = [dict(type="text", text=brief(scenario(4)[0]))]
    for camera in ("front", "left_wrist", "right_wrist"):
        blocks.extend([dict(type="text", text=camera), dict(type="image", image=png(frame))])
    return dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=blocks)], max_tokens=512)


@pytest.mark.parametrize(
    "change",
    [
        "system",
        "role",
        "extra_message",
        "raw_text",
        "wrong_case",
        "hidden_field",
        "spoofed_sku",
        "camera_order",
        "missing_view",
        "extra_image_field",
        "alpha",
        "wrong_size",
        "invalid_png",
        "history",
        "max_tokens",
    ],
)
def test_invalid_initial_observation_never_reaches_policy(change):
    from examples.hei_rebot.stock_program import decide
    from examples.hei_rebot.stock_teacher import brief, scenario

    case = scenario(4)[0]
    body = stock_body(front())
    system, user = body["messages"]
    blocks = user["content"]
    if change == "system":
        system["content"] += " hidden slot"
    elif change == "role":
        user["role"] = "assistant"
    elif change == "extra_message":
        body["messages"].append(dict(role="user", content="private"))
    elif change == "raw_text":
        blocks[0]["text"] = "hidden inventory"
    elif change == "wrong_case":
        blocks[0]["text"] = brief(scenario(12)[0])
    elif change == "hidden_field":
        body["seed"] = 12
    elif change == "spoofed_sku":
        case["sku"] = "spring with lot 123"
        blocks[0]["text"] = brief(case)
    elif change == "camera_order":
        blocks[3], blocks[5] = blocks[5], blocks[3]
    elif change == "missing_view":
        del blocks[-2:]
    elif change == "extra_image_field":
        blocks[2]["mask"] = [1, 2]
    elif change == "alpha":
        blocks[2]["image"] = png(np.zeros((480, 640, 4), np.uint8))
    elif change == "wrong_size":
        blocks[2]["image"] = png(front()[:40])
    elif change == "invalid_png":
        blocks[2]["image"] = "data:image/png;base64,AA=="
    elif change == "history":
        blocks[0]["text"] += "\nPrevious cells and receipts: hidden"
    elif change == "max_tokens":
        body["max_tokens"] = 520
    with pytest.raises(ValueError):
        decide(case, body, lambda _: pytest.fail("invalid observation sent to model"))


def test_stock_program_rejects_a_legacy_unstructured_brief():
    from examples.hei_rebot.stock_program import StockProgram

    body = stock_body(front())
    body["messages"][1]["content"][0]["text"] = "stock=2"
    with pytest.raises(ValueError, match="brief"):
        StockProgram(body)


def test_stock_camera_rejects_embedded_inventory_annotations():
    import base64
    from io import BytesIO

    from PIL import Image

    from examples.hei_rebot.stock_program import validate_observation
    from examples.hei_rebot.stock_teacher import scenario

    body = stock_body(front())
    buf = BytesIO()
    exif = Image.Exif()
    exif[270] = "hidden inventory"
    Image.fromarray(front()).save(buf, format="PNG", exif=exif)
    body["messages"][1]["content"][2]["image"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    with pytest.raises(ValueError, match="RGB"):
        validate_observation(scenario(4)[0], body)


def test_stock_program_only_uses_the_validated_copy_of_the_initial_request():
    from examples.hei_rebot.stock_program import StockProgram, validate_observation
    from examples.hei_rebot.stock_teacher import scenario

    body = stock_body(front())
    public, frames = validate_observation(scenario(4)[0], body)
    assert public["sku"] == "spring"
    np.testing.assert_array_equal(frames["front"], front())
    program = StockProgram(body)
    try:
        body["messages"][0]["content"] += " hidden slots"
        program.request()["messages"][0]["content"] += " hidden evaluator"
        assert program.request() == stock_body(front())
    finally:
        program.close()


def test_snapshot_tools_get_rgb_boxes_and_crop_without_hidden_geometry(tmp_path):
    from examples.hei_rebot.astra import _inputs
    from examples.hei_rebot.learning import messages_from_body
    from examples.hei_rebot.stock_program import StockProgram

    program = StockProgram(stock_body(front()))
    receipt = program.execute("""s = robo.state()
im = robo.image(camera="front",pixel_xy=[230,145])
caps = robo.segment(query="spring",camera="front")
pt = robo.locate(query="spring")
robo.show(camera="front",box_xyxy=[280,80,360,200])""")
    assert not receipt["exception"], receipt
    state, image, caps, pt, show = [c["result"] for c in receipt["call_results"]]
    assert state["holding"] is False and "slots" not in state
    assert image["rgb"] == [75, 31, 182]
    assert len(caps["instances"]) == 2 and caps["instances"][0]["polygon_xy"]
    assert pt["xyz"] == pytest.approx([0.565, 0.070426829, 1.095])
    assert show["camera"] == "front"
    next_body = program.request()
    assert "polygon_xy" in next_body["messages"][1]["content"][0]["text"]
    assert len(_inputs(next_body, tmp_path)[1]) == 8
    assert messages_from_body(next_body)[1]["content"][-1]["image"].size == (80, 120)
    assert program.execute("robo.finish(finding='misplaced')")["exception"] is None
    assert program.finding == "misplaced"


def test_unreadable_scan_is_unknown_and_ambiguous_location_stops_cell():
    from examples.hei_rebot.stock_program import StockProgram

    for frame in [np.zeros_like(front()), np.full_like(front(), 255)]:
        out = StockProgram(stock_body(frame)).execute("robo.scan_sku(lane='A')")
        scan = out["call_results"][0]["result"]
        assert scan["status"] == "unknown" and scan["count"] is None
    frame = front()
    frame[110:137, 202:277] = [208, 208, 201]
    frame[86:116, 225:260] = [75, 31, 182]
    program = StockProgram(stock_body(frame))
    out = program.execute('robo.locate(query="spring")\nrobo.finish(finding="ok")')
    assert out["call_results"][0]["result"]["status"] == "execution_failed"
    assert program.finding is None


def test_hei_motion_and_fixture_tools_are_isolated():
    pytest.importorskip("hei_robot_mujoco_physics_scene")
    from examples.hei_rebot.sim import Station

    sim = Station("left")
    agent = Agent(sim)
    for call in ["set_lift(height_mm=-10)", "move_base(dx=0.02)", "set_suction(enabled=True)", "camera_meta()"]:
        assert agent.execute("robo." + call)["exception"]
    assert sim.ticks == 0
    start = sim.pose("left")[0]
    receipt = agent.execute("""s=robo.state()
robo.move_delta(arm="left",dxyz=[0,0,0.02])
robo.home(arm="left")""")
    assert not receipt["exception"], receipt
    assert len(receipt["call_results"][0]["result"]["measured"]) == 18
    np.testing.assert_allclose(sim.pose("left")[0], start, atol=0.001)
    assert sim.ticks >= 84 and not agent.bridge.ledger.records[0].stateful
    sim.close()


def test_mobile_pose_feedback_limits_and_ik_follow_base():
    pytest.importorskip("mujoco", minversion="3.5.0")
    pytest.importorskip("hei_robot_mujoco_physics_scene")
    from examples.hei_rebot.retail import ASSETS, build
    from examples.hei_rebot.sim import Station

    if not all((ASSETS / f"{key}.jpg").is_file() for key in ("drinks", "pegboard")):
        pytest.skip("requires retail reference images")
    from examples.hei_rebot.stock_teacher import brief, scenario

    case, scene = scenario(4)
    sim = Station("right", model=build("sparse", mobile=True, inspection=scene), records=json.loads(brief(case)))
    agent = Agent(sim)
    assert set(agent.cells.tools) == {
        "state",
        "image",
        "show",
        "segment",
        "locate",
        "get_planogram",
        "get_inventory",
        "get_sku",
        "scan_sku",
        "propose_grasps",
        "move_pose",
        "move_delta",
        "set_gripper",
        "move_base",
        "set_lift",
        "home",
        "finish",
    }
    assert agent.execute("robo.get_inventory()")["call_results"][0]["result"]["status"] == "unknown"
    assert agent.execute("robo.set_suction(enabled=True)")["exception"]
    initial = sim.pose("right")[0]
    out = agent.execute("robo.move_base(dx=-0.03,dy=0.01)\nrobo.set_lift(height_mm=-30)\nrobo.state()")
    assert not out["exception"], out
    state = out["call_results"][-1]["result"]
    assert state["base_xyyaw"] == pytest.approx([-0.03, 0.01, 0])
    assert state["measured"][-4:] == pytest.approx([0, 0, 0, -30])
    np.testing.assert_allclose(sim.pose("right")[0], initial + [-0.03, 0.01, -0.03], atol=0.0001)
    assert max(abs(row[0][14]) for row in sim.trace) > 0
    out = agent.execute('robo.move_delta(arm="right",dxyz=[0,0,-0.005])')
    assert out["call_results"][0]["result"]["status"] == "completed", out
    np.testing.assert_allclose(sim.pose("right")[0], initial + [-0.03, 0.01, -0.035], atol=0.001)
    before = sim.ticks
    for bad in ["robo.set_lift(height_mm=-701)", "robo.move_base(dx=9)", "robo.move_base(dx=True)"]:
        out = agent.execute(bad)
        assert out["exception"] or out["call_results"][0]["result"]["status"] == "execution_failed"
    assert sim.ticks == before and len(sim.trace) == before
    assert agent.execute("robo.scan_sku(lane='A')")["call_results"][0]["result"]["status"] == "unknown"
    blocked = agent.execute("robo.move_base(dx=0.45)\nrobo.set_lift(height_mm=-70)")
    assert blocked["call_results"][0]["result"]["reason"] == "fixture_overlap"
    assert sim.ticks == before
    turn = agent.execute("robo.move_base(dyaw=0.1)\nrobo.state()")
    assert turn["call_results"][-1]["result"]["base_xyyaw"] == pytest.approx([-0.03, 0.01, 0.1])
    assert not agent.success
    sim.close()


def test_teacher_student_and_export_replay_same_public_history(tmp_path, monkeypatch):
    from examples.hei_rebot import stock_teacher as teacher
    from examples.hei_rebot.stock_dataset import export, verified_program
    from examples.hei_rebot.student import evaluate

    root = tmp_path / "cases"
    code = [
        "plan=robo.get_planogram()",
        "row=robo.scan_sku(lane='A')\nrobo.get_sku(sku='spring')",
        """if row["items"][1]=="lager":
    robo.pick(source="A",tool="grip")
    robo.place(target="buffer")
    robo.pick(source="A",tool="suction")
    robo.place(target="B")
    robo.pick(source="buffer",tool="grip")
    robo.place(target="A")
    robo.finish(finding="misplaced",visible_stock=3)""",
    ]

    class Recorded:
        def __init__(self, folder, effort):
            self.path = folder
            self.i = 0
            self.effort = effort

        def __call__(self, request):
            text = code[self.i]
            self.i += 1
            folder = self.path / "astra" / f"{self.i:04}"
            folder.mkdir(parents=True)
            (folder / "response.txt").write_text(json.dumps(dict(code=text)))
            (folder / "metadata.json").write_text(
                json.dumps(
                    dict(model="gpt-6.3-astra", reasoning_effort=self.effort, returncode=0, elapsed_s=1, usage={})
                )
            )
            return text

    monkeypatch.setattr(teacher, "Astra", Recorded)
    monkeypatch.setattr(teacher, "weekly", lambda: dict(usedPercent=31))
    monkeypatch.setattr(teacher, "observe", lambda *args, **kwargs: (stock_body(front()), front()))

    def segment(frame, prompt):
        return dict(prompt=prompt, outline=[[310, 125], [330, 125], [330, 160]])

    teacher.collect(root, 4, segment=segment)
    out = tmp_path / "sft"
    assert export(root, out, viewer=out)["accepted"] == 1
    viewer = (out / "programs.html").read_text()
    assert '"quota"' not in viewer and '"usage"' not in viewer
    audit_row = json.loads((out / "report.json").read_text())["episodes"][0]
    assert audit_row["quota"] == {"usedPercent": 31} and audit_row["usage"] == [{}, {}, {}]
    turns = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    split, examples, audit = verified_program(root / "case-0004")
    assert split == "train" and examples == turns
    assert "case" in audit and all("case" not in turn for turn in turns)
    assert [t["code"] for t in turns] == code
    assert len(turns[2]["body"]["messages"][1]["content"]) == 9
    assert not any("warehouse" in t["body"]["messages"][1]["content"][0]["text"] for t in turns)

    class Student:
        health = {}
        i = 0

        def sample(self, body):
            i = self.i
            self.i += 1
            assert body == turns[i]["body"]
            return dict(seconds=1, code=code[i])

        def code(self, reply):
            return reply["code"]

    assert evaluate(root, tmp_path / "eval", Student(), segment=segment)["accepted"] == 1
    code[-1] = code[-1].replace("visible_stock=3", "visible_stock=2")
    failed = tmp_path / "failed"
    teacher.collect(failed, 4, segment=segment)
    split, examples, audit = verified_program(failed / "case-0004")
    assert split == "train" and not examples and audit["reason"] == "wrong_stock_count"
    assert export(failed, tmp_path / "failed_export")["samples"] == 0
    path = root / "case-0004" / "turns.jsonl"
    path.write_text(path.read_text().replace("initial images unchanged", "tampered"))
    with pytest.raises(ValueError, match="Replay mismatch"):
        export(root, tmp_path / "bad")

    path = root / "case-0004" / "request.json"
    invalid = json.loads(path.read_text())
    invalid["messages"][0]["content"] += " target=3"
    path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError):
        evaluate(root, tmp_path / "bad_eval", Student(), segment=segment)


def test_optional_vacuum_does_not_install_a_gripper_on_hei():
    pytest.importorskip("mujoco")
    from examples.hei_rebot import suction

    demo = suction.VacuumFixture("can")
    out = demo.execute("robo.set_suction(enabled=True)")
    assert out["call_results"][0]["result"]["held"]
    out = demo.execute("robo.set_suction(enabled=False)")
    assert out["call_results"][0]["result"]["final_lift_m"] < 0.002
    assert demo.execute("robo.set_gripper(arm='left',gripper=1)")["exception"]
    miss = suction.VacuumFixture("bottle").execute("robo.set_suction(enabled=True)")
    assert miss["call_results"][0]["result"]["status"] == "execution_failed"


def test_captured_image_can_be_inspected_after_motion_without_reusing_stale_ids():
    from examples.hei_rebot.ari import Views

    rgb = front()
    views = Views(lambda cam: rgb)
    saved = views.image()
    rgb[:] = 0
    assert views.segment("spring", frame_id=saved["frame_id"])["instances"]
    assert not views.segment("spring")["instances"]
    views.image()
    with pytest.raises(ValueError, match="expired"):
        views.show(frame_id=saved["frame_id"])


def test_shelf_source_is_resolved_from_plan_and_visible_tags():
    from examples.hei_rebot.stock_program import EXECUTION_PROMPT, StockProgram
    from examples.hei_rebot.stock_teacher import SYSTEM, brief, scenario

    cases = [scenario(i)[0] for i in range(40)]
    assert {case["lane"] for case in cases} == {"A", "B"}
    for case in cases:
        public = json.loads(brief(case))
        assert "lane" not in public and public["source"] in ("shelf", "stock")
    assert "central column" not in SYSTEM and "lane A" not in EXECUTION_PROMPT
    frame = front()
    frame[370:410] = frame[370:410, ::-1].copy()
    program = StockProgram(stock_body(frame))
    program.execute("plan = robo.get_planogram()")
    prompt = program.request()["messages"][1]["content"][0]["text"]
    assert "Match the requested SKU" in prompt and EXECUTION_PROMPT not in prompt
    assert program.execute("robo.scan_sku()")["exception"]
    rows = program.execute('robo.scan_sku(lane="A")\nrobo.scan_sku(lane="B")')["call_results"]
    assert [row["result"]["items"] for row in rows] == [[], ["spring", "lager"]]
    frame[370:410] = 0
    result = StockProgram(stock_body(frame)).execute('robo.scan_sku(lane="B")')
    assert result["call_results"][0]["result"]["status"] == "unknown"
