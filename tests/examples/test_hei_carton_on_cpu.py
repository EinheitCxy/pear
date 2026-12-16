import json

import numpy as np
import pytest

pytest.importorskip("hei_robot_mujoco_physics_scene")
pytest.importorskip("rpent")
pytest.importorskip("pyrualean")

from examples.hei_rebot.ari import CAMERAS, Views, decode, png
from examples.hei_rebot.stock_program import StockProgram, decide
from examples.hei_rebot.stock_teacher import SYSTEM, brief, scenario


def request(case):
    blocks = [dict(type="text", text=brief(case))]
    for name in CAMERAS:
        blocks.extend([dict(type="text", text=name), dict(type="image", image=png(np.zeros((480, 640, 3), np.uint8)))])
    return dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=blocks)])


def test_no_answer_in_public_brief_or_tool_even_with_old_records():
    full, empty = scenario(1)[0], scenario(6)[0]
    assert brief(full) == brief(empty)
    assert "warehouse" not in json.loads(brief(full))
    old = dict(warehouse=dict(sku="spring", count=12, lot=4))
    assert Views(None, records=old).get_inventory("spring")["status"] == "unknown"
    body = request(full)
    body["messages"][1]["content"][0]["text"] = json.dumps(old)
    with pytest.raises(ValueError, match="brief"):
        StockProgram(body)


@pytest.mark.parametrize("i,expected", [(1, 3), (6, 0), (41, 2), (46, 1)])
def test_stock_truth_matches_mixed_carton(i, expected):
    for offset in [0, 10, 20, 30]:
        case, scene = scenario(i + offset)
        products = [key for row in scene["carton"] for key in row.split()]
        assert len(products) == 30
        assert len(set(products)) >= 5
        assert products.count(case["sku"]) == len(case["slots"]["stock"]) == expected
        assert brief(case) == brief(scenario(1 + offset)[0])


def test_mask_contours_are_class_agnostic_and_do_not_modify_source():
    from examples.hei_rebot.carton import contours

    frame = np.full((480, 640, 3), 80, np.uint8)
    regions = np.zeros((2, 480, 640), bool)
    regions[0, 80:110, 260:295] = True
    regions[1, 130:170, 350:385] = True
    overlay = contours(frame, regions)
    assert not np.array_equal(overlay[79:82, 262:291], frame[79:82, 262:291])
    assert (overlay[90, 270] == 80).all() and (frame == 80).all()
    assert np.array_equal(frame, contours(frame, regions[:0]))


def test_model_must_see_box_before_claiming_stock_and_estimates_it_itself():
    case = scenario(6)[0]
    frame = np.full((480, 640, 3), 72, np.uint8)
    first = 'stock=robo.get_inventory(sku="spring")'
    finish = 'robo.finish(finding="unavailable",visible_stock=0)'

    def run(codes):
        seq = iter(codes)
        return decide(case, request(case), lambda _: next(seq), carton=frame)

    result, turns = run([first, finish])
    assert result["ok"] and result["visible_stock"] == 0
    receipt = turns[0]["feedback"]["call_results"][0]["result"]
    assert not ({"lot", "count", "items"} & receipt.keys())
    assert np.array_equal(decode(turns[1]["body"]["messages"][1]["content"][-1]), frame)
    for codes in [
        [first + "\n" + finish],
        [finish],
        [first, finish.replace("=0", "=1")],
        [first, 'robo.finish(finding="unavailable")'],
    ]:
        assert not run(codes)[0]["ok"]


def test_proposal_matches_do_not_double_count_and_ignore_invisible_items():
    from examples.hei_rebot.carton_trial import mask_metrics

    labels = np.array([[1, 1, 2, 2], [1, 1, 2, 2]])
    masks = np.stack([labels == 1, labels == 1])
    assert mask_metrics(labels, masks, [1, 3]) == dict(visible=2, matched=1, target_visible=1, target_matched=1)
    assert mask_metrics(labels, masks[:0], [1])["matched"] == 0


def test_get_sku_sends_a_prompt_and_get_planogram_reads_local_plan():
    case = scenario(6)[0]
    frame = np.full((480, 640, 3), 72, np.uint8)
    observed = []

    def segment(image, prompt):
        observed.append((image, prompt))
        return dict(prompt=prompt, outline=[[100, 100], [120, 100], [120, 120], [100, 120]])

    p = StockProgram(request(case), carton=frame, segment=segment)
    assert "planogram" not in json.loads(brief(case))
    out = p.execute('plan=robo.get_planogram()\nrobo.get_sku(sku="spring",prompt="white bottle")')
    plan, sku = [c["result"] for c in out["call_results"]]
    assert plan == {"lanes": {"A": "spring", "B": "lager"}, "threshold": 2, "capacity": 3}
    assert "purple" in sku["prompt"] and "white bottle" in sku["prompt"]
    assert np.array_equal(observed[0][0], frame) and observed[0][1] == sku["prompt"]
    assert "count" not in sku and "lot" not in sku
    assert not np.array_equal(decode(p.request()["messages"][1]["content"][-1]), frame)
    assert p.saw_carton


def test_fastsam_endpoint_passes_text_into_model_and_requires_prompt():
    from examples.hei_rebot.fastsam_api import infer

    class Engine:
        def segment(self, frame, *, prompt):
            assert prompt == "purple bottle"
            assert frame.shape == (480, 640, 3)
            return frame, np.zeros((0, 480, 640), bool), {}

    data = dict(image=png(np.zeros((480, 640, 3), np.uint8)), prompt="purple bottle")
    assert infer(Engine(), data) == dict(prompt="purple bottle", outline=[])
    for item in [dict(data, prompt=" "), dict(data, count=3), dict(data, image="local-file")]:
        with pytest.raises(ValueError):
            infer(Engine(), item)


def test_motion_tool_segments_the_current_front_view_without_calling_it_stock():
    from examples.hei_rebot.agent import Agent

    class Station:
        tabletop = False
        mobile = True
        ticks = 0
        records = json.loads(brief(scenario(1)[0]))
        claim = None

        def __init__(self):
            self.sim = self

        def rgb(self, name):
            assert name == "front"
            return np.full((480, 640, 3), 42, np.uint8)

    def segment(image, prompt):
        assert (image == 42).all()
        return dict(prompt=prompt, outline=[])

    agent = Agent(Station(), segment=segment)
    result = agent.execute('robo.get_sku(sku="spring")')["call_results"][0]["result"]
    assert result["view"] == "front" and not result["hint"]
    assert "count" not in result and agent.bridge.views.focus
