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
    return dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=blocks)], max_tokens=512)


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


def test_segment_client_sends_sam31_and_passes_the_text_to_the_detector(monkeypatch):
    from io import BytesIO

    from examples.hei_rebot.perception import client
    from examples.hei_rebot.sam31_api import infer

    class Engine:
        def segment(self, frame, *, prompt):
            assert prompt == "purple bottle"
            assert frame.shape == (480, 640, 3)
            return frame, np.zeros((0, 480, 640), bool), {}

    frame = np.zeros((480, 640, 3), np.uint8)
    data = dict(model="SAM 3.1", image=png(frame, compress_level=1), prompt="purple bottle")

    def respond(request, timeout):
        assert request.full_url == "http://127.0.0.1:5598/v1/segment"
        assert json.loads(request.data) == data
        return BytesIO(json.dumps(infer(Engine(), data)).encode())

    monkeypatch.setattr(client, "urlopen", respond)
    assert client.SegmentClient()(frame, "purple bottle") == dict(prompt="purple bottle", outline=[])
    for item in [dict(data, prompt=" "), dict(data, count=3), dict(data, image="local-file")]:
        with pytest.raises(ValueError):
            infer(Engine(), item)


def test_vision_endpoints_require_sam31_before_inference():
    from examples.hei_rebot.sam31_api import infer, infer_objects

    data = dict(image=png(np.zeros((480, 640, 3), np.uint8)), prompt="bottle")
    for endpoint in (infer, infer_objects):
        for item in (data, dict(data, model="other")):
            with pytest.raises(ValueError, match="model"):
                endpoint(None, item)


def test_sam31_uses_query_and_scores_on_each_new_frame():
    from unittest.mock import Mock

    import torch

    from examples.hei_rebot.carton import Sam31Segmenter

    engine = Sam31Segmenter.__new__(Sam31Segmenter)
    engine.device = torch.device("cpu")
    engine.processor = Mock()
    frame = np.zeros((64, 90, 3), np.uint8)
    mask = torch.zeros((1, 1, 64, 90), dtype=torch.bool)
    mask[:, :, 8:28, 15:35] = True
    engine.processor.set_image.side_effect = [{"frame": 1}, {"frame": 2}]
    masks = torch.cat((mask, torch.roll(mask, shifts=35, dims=-1)))
    engine.processor.set_text_prompt.side_effect = [
        {"masks": masks, "scores": torch.tensor([0.5, 0.9])},
        {"masks": mask[:0], "scores": torch.empty(0)},
    ]
    outlines = engine.objects(frame, "Coke Zero")
    assert [min(x for x, _ in outline) for outline in outlines] == [50, 15]
    assert engine.segment(frame, prompt="carton")[1].shape == (0, 64, 90)
    assert [c.args for c in engine.processor.set_text_prompt.call_args_list] == [
        ("Coke Zero", {"frame": 1}),
        ("carton", {"frame": 2}),
    ]


@pytest.mark.parametrize("scores", [[float("nan")], [0.5, 0.9]])
def test_sam31_does_not_return_misranked_masks_on_invalid_scores(scores):
    from unittest.mock import Mock

    import torch

    from examples.hei_rebot.carton import Sam31Segmenter

    engine = Sam31Segmenter.__new__(Sam31Segmenter)
    engine.device = torch.device("cpu")
    engine.processor = Mock()
    engine.processor.set_text_prompt.return_value = {
        "masks": torch.ones(1, 1, 16, 32, dtype=torch.bool),
        "scores": torch.tensor(scores),
    }
    with pytest.raises(RuntimeError, match="mask scores"):
        engine.objects(np.zeros((16, 32, 3), np.uint8), "cola")


def test_vision_warmup_uses_single_sam_request():
    from unittest.mock import Mock

    from examples.hei_rebot.carton import Sam31Segmenter

    engine = Sam31Segmenter.__new__(Sam31Segmenter)
    engine._predict = Mock()
    engine.warmup()
    engine._predict.assert_called_once()
    frame, prompt = engine._predict.call_args.args
    assert frame.shape == (480, 640, 3) and prompt == "bottle"


def test_objects_use_sam_order_and_suppress_nested_masks():
    from unittest.mock import Mock

    from examples.hei_rebot.carton import Sam31Segmenter
    from examples.hei_rebot.perception.client import product_hint
    from examples.hei_rebot.sam31_api import infer_objects

    engine = Sam31Segmenter.__new__(Sam31Segmenter)
    frame = np.full((480, 640, 3), [70, 80, 90], np.uint8)
    masks = np.zeros((6, 480, 640), bool)
    for i in range(4):
        x = 100 * i
        masks[i, 40:100, x : x + 30] = True
    masks[4, 60:80, 205:225] = True  # Label nested in the best bottle.
    masks[5, :2, :2] = True
    engine._predict = Mock(return_value=(masks[[2, 4, 1, 3, 0, 5]], {}))

    def find(image, prompt):
        return infer_objects(engine, dict(model="SAM 3.1", image=png(image), prompt=prompt))

    hints = product_hint(find, frame, "red bottle")
    assert [r["pixel_xy"] for r in hints] == [[215, 70], [115, 70], [315, 70]]
    engine._predict.assert_called_once()
    assert engine._predict.call_args.args[1] == "red bottle"
    payload = dict(model="SAM 3.1", image=png(frame), prompt="red bottle")
    assert len(infer_objects(engine, dict(payload, limit=32))["outlines"]) == 4

    with pytest.raises(ValueError, match="catalog"):
        infer_objects(engine, dict(payload, catalog=["red bottle"]))
    for bad in (0, 33, True):
        with pytest.raises(ValueError):
            infer_objects(engine, dict(payload, limit=bad))
    engine._predict.return_value = masks[:0], {}
    assert product_hint(find, frame, "red bottle") == []


def test_front_depth_uses_more_regions_but_only_returns_three_suggestions(monkeypatch):
    from io import BytesIO

    from examples.hei_rebot.ari.views import Views
    from examples.hei_rebot.perception import client
    from examples.hei_rebot.perception.spatial import Frame

    rgb = np.zeros((24, 128, 3), np.uint8)
    calibrated = Frame(rgb, 0, np.ones(rgb.shape[:2]), np.eye(3), np.eye(4), "rgbd")
    seen = []

    def respond(request, timeout):
        payload = json.loads(request.data)
        limit = payload.get("limit", 3)
        seen.append(limit)
        assert set(payload) == {"model", "image", "prompt", "limit"}
        assert payload["model"] == "SAM 3.1"
        assert payload["prompt"] == "Coca-Cola 375ml bottle"
        outlines = [[[x, 0], [x + 5, 0], [x, 8]] for x in range(0, 130, 10)]
        return BytesIO(json.dumps(dict(prompt=payload["prompt"], outlines=outlines[:limit])).encode())

    def locate(region, sku):
        x = region["box_xyxy"][0]
        z = 0.008 if x == 100 else 0.08
        return dict(bottom_xyz=[x / 100, 0, z], visible_z_m=None, pixel_xy=region["pixel_xy"])

    monkeypatch.setattr(client, "urlopen", respond)
    monkeypatch.setattr(calibrated, "locate_bottle", locate)
    views = Views(None, segment=client.ObjectClient(), capture=lambda c: calibrated if c == "front" else Frame(rgb, 0))
    result = views.find_object("Coke375")
    assert result["count"] == 3
    assert [o["support_hint"] for o in result["objects"]] == ["possible_floor_carton", "likely_shelf", "likely_shelf"]

    def region_order(response):
        order = []
        for obj in response["objects"]:
            u, v = obj["pixel_xy"]
            index, x = divmod(u, 10)
            # Each triangle spans five columns and eight rows from its own origin.
            assert 0 <= v <= 8 and 8 * x + 5 * v <= 40
            order.append(index)
        return order

    assert region_order(result) == [10, 0, 1]

    # Keep the first low fit in SAM order when several low fits exist.
    def multiple(region, sku):
        item = locate(region, sku)
        if region["box_xyxy"][0] in (110, 120):
            item["bottom_xyz"][2] = 0.012
        return item

    monkeypatch.setattr(calibrated, "locate_bottle", multiple)
    better = views.find_object("Coke375")
    assert region_order(better) == [10, 0, 1]
    views.snapshot("right_wrist")
    wrist = views.find_object("Coke375", "right_wrist")
    assert region_order(wrist) == [0, 1, 2]
    assert seen == [32, 32, 3]


def test_object_client_uses_separate_endpoint_and_checks_evidence(monkeypatch):
    from io import BytesIO

    from examples.hei_rebot.perception import client

    frame = np.zeros((480, 640, 3), np.uint8)
    outline = [[1, 1], [25, 1], [25, 17]]
    valid = dict(prompt="cola", outlines=[outline])

    def respond(request, timeout):
        assert request.full_url == "http://127.0.0.1:5598/v1/objects"
        assert json.loads(request.data)["model"] == "SAM 3.1"
        assert json.loads(request.data)["prompt"] == "cola"
        assert json.loads(request.data)["image"] == png(frame, compress_level=1)
        np.testing.assert_array_equal(decode(json.loads(request.data)), frame)
        return BytesIO(json.dumps(valid).encode())

    monkeypatch.setattr(client, "urlopen", respond)
    assert client.product_hint(client.ObjectClient(), frame, "cola")[0]["box_xyxy"] == [1, 1, 26, 18]
    for bad in [
        dict(valid, prompt="other"),
        dict(valid, object_id=1),
        dict(valid, catalog_order=[[0, 1]]),
        dict(prompt="cola", outline=outline),
        dict(valid, outlines=[outline] * 4),
        dict(valid, outlines=[outline, []]),
        dict(valid, outlines=[[[True, 2], *outline]]),
        dict(valid, outlines=[[*outline, [640, 0]]]),
        dict(valid, outlines=[[[0, 0], [1, 1], [2, 2]]]),
    ]:
        with pytest.raises(ValueError, match="vision"):
            client.product_hint(lambda *_, response=bad: response, frame, "cola")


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
