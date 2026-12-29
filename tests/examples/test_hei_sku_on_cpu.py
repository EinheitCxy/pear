"""Exercise the Harbor BSON wire boundary and its binding to a single RGB exposure."""

import json
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("pymongo")
import bson

from examples.hei_rebot.perception import client

pytestmark = pytest.mark.usefixtures("sku_packages")

BOXES = [[0, 1, 7, 15], [9, 2, 20, 16]]
FRAME = np.full((16, 20, 3), [215, 40, 10], dtype=np.uint8)
ZERO = "900003^可口可乐零度瓶装500毫升"
ORANGE = "900001^芬达零卡橙味瓶装500毫升"


def response(labels, indices=(1, 0), scores=(0.91, 0.98), boxes=BOXES, project="1"):
    objects = [
        dict(position=b, classes=dict(cls=i), confidences=dict(cls=s))
        for b, i, s in zip(boxes, indices, scores, strict=True)
    ]
    record = dict(classes=dict(cls=labels), objects=objects)
    return BytesIO(bson.encode(dict(project_id=project, skus=[json.dumps(record)], features=["unused"])))


def test_classify_same_rgb_once_preserving_box_order_and_sku_ids(monkeypatch):
    from examples.hei_rebot.perception import sku

    def predict(request, timeout):
        assert request.full_url == "http://127.0.0.1:5597/api"
        body = bson.decode(request.data)
        assert set(body) == {"images", "skus"}
        (image,) = body["images"]
        np.testing.assert_array_equal(np.asarray(Image.open(BytesIO(image))), FRAME)
        assert json.loads(body["skus"][0]) == dict(
            classes={}, objects=[dict(position=b, classes={}, confidences={}) for b in BOXES]
        )
        return response([ORANGE, ZERO])

    monkeypatch.setattr(sku, "urlopen", predict)
    classify = sku.SkuClassifier("beverage")
    first, second = classify(FRAME, BOXES)
    assert first == dict(domain="beverage", sku_id="900003", sku_name=ZERO.split("^")[1], confidence=0.91)
    assert second["sku_id"] == "900001" and second["confidence"] == 0.98
    assert classify(FRAME, []) == []


def test_snacks_use_their_own_project_and_never_report_another_category(monkeypatch):
    from examples.hei_rebot.perception import sku

    def predict(request, timeout):
        assert request.full_url == "http://127.0.0.1:5596/api"
        return response(["900008^其他品类", "900009^乐事黄瓜味超值分享系列袋装135克"], project=213)

    monkeypatch.setattr(sku, "urlopen", predict)
    first, second = sku.SkuClassifier("snack")(FRAME, BOXES)
    assert first["sku_id"] == "900009" and first["domain"] == "snack"
    assert second is None


@pytest.mark.parametrize(
    "changes",
    [
        dict(boxes=BOXES[::-1]),
        dict(indices=(-1, 0)),
        dict(indices=(True, 0)),
        dict(indices=(2, 0)),
        dict(scores=(1.1, 0.2)),
        dict(scores=(0.3, float("nan"))),
        dict(scores=(True, 1.0)),
        dict(project=51),
        dict(project=203),
        dict(labels=["1^ok", "broken"]),
    ],
)
def test_reject_bad_classifier_response_before_attaching_labels(monkeypatch, changes):
    from examples.hei_rebot.perception import sku

    monkeypatch.setattr(sku, "urlopen", lambda *a, **kw: response(**(dict(labels=[ORANGE, ZERO]) | changes)))
    with pytest.raises(ValueError):
        sku.SkuClassifier("beverage")(FRAME, BOXES)


def sam(request, timeout):
    prompt = json.loads(request.data)["prompt"]
    outlines = [[[x, y], [r - 1, y], [r - 1, b - 1], [x, b - 1]] for x, y, r, b in BOXES]
    return BytesIO(json.dumps(dict(prompt=prompt, outlines=outlines)).encode())


def test_find_object_uses_classification_for_map_and_keeps_rgb_hints(monkeypatch):
    from examples.hei_rebot.ari.views import Views
    from examples.hei_rebot.perception import sku

    monkeypatch.setattr(client, "urlopen", sam)
    monkeypatch.setattr(sku, "urlopen", lambda *a, **kw: response([ORANGE, ZERO]))
    writes = []
    views = Views(
        lambda _: FRAME,
        segment=client.ObjectClient(classifier=sku.SkuClassifier("beverage")),
        front_candidates=lambda frame, query, regions: writes.append((query, [r["box_xyxy"] for r in regions])),
    )
    hints = views.find_object("Coke375")
    assert hints["hint_only"] and hints["count"] == 1
    assert hints["objects"][0]["box_xyxy"] == BOXES[0]
    assert hints["objects"][0]["match"] == "variant_only"
    assert "classification" not in json.dumps(hints)
    # The orange bottle can be mapped under its own profile, never under the search term.
    assert writes == [("Coke375", [BOXES[0]]), ("REN2304-00381", [BOXES[1]])]
    writes.clear()
    result = views.find_object("REN2304-00381")
    assert result["objects"][0]["box_xyxy"] == BOXES[1]
    assert result["objects"][0]["match"] == "spec_match"
    assert writes == [(None, [BOXES[0]]), ("REN2304-00381", [BOXES[1]])]
    writes.clear()
    monkeypatch.setattr(sku, "urlopen", lambda *a, **kw: response([ORANGE, "900010^其他_负样本"], scores=(0.99, 0.51)))
    unknown = views.find_object("REN2304-00381")["objects"]
    assert not unknown
    assert not writes


def test_bad_sku_service_does_not_write_query_as_a_detection(monkeypatch):
    from examples.hei_rebot.ari.views import Views
    from examples.hei_rebot.perception import sku

    monkeypatch.setattr(client, "urlopen", sam)
    monkeypatch.setattr(sku, "urlopen", lambda *a, **kw: BytesIO(b"not bson"))
    views = Views(
        lambda _: FRAME,
        segment=client.ObjectClient(classifier=sku.SkuClassifier("beverage")),
        front_candidates=lambda *_: pytest.fail("misleading shelf write"),
    )
    with pytest.raises(ValueError, match="SKU"):
        views.find_object("Coke375")


def test_inventory_returns_only_image_hints_for_both_domains(monkeypatch):
    from examples.hei_rebot.ari import Views, decode
    from examples.hei_rebot.perception import sku

    def segment(request, timeout):
        if request.full_url.endswith("/objects"):
            return sam(request, timeout)
        prompt = json.loads(request.data)["prompt"]
        return BytesIO(json.dumps(dict(prompt=prompt, outline=[[0, 1], [6, 1], [6, 14], [0, 14]])).encode())

    monkeypatch.setattr(client, "urlopen", segment)
    monkeypatch.setattr(sku, "urlopen", lambda *a, **kw: response([ORANGE, ZERO]))
    rgb = np.full((480, 640, 3), [202, 70, 0], np.uint8)
    views = Views(None, records={}, carton=rgb, segment=client.SegmentClient(classifier=sku.SkuClassifier("beverage")))
    inventory = views.get_inventory("spring")
    assert inventory["hint_only"]
    assert not {"lot", "count", "items"} & set(inventory)
    assert [item["box_xyxy"] for item in inventory["candidates"]] == BOXES
    assert [item["classification"]["sku_id"] for item in inventory["candidates"]] == ["900003", "900001"]
    assert inventory["candidates"][1]["binding"] == dict(
        asset_sku="REN2304-00381", status="spec_match", variant="Fanta Zero Orange"
    )
    assert inventory["candidates"][0]["binding"]["asset_sku"] is None
    np.testing.assert_array_equal(decode(dict(image=views.focus)), rgb)
    views.attach([])
    monkeypatch.setattr(sku, "urlopen", lambda *a, **kw: response([ZERO], indices=[0], scores=[0.92], boxes=BOXES[:1]))
    hint = views.get_sku("spring")
    assert hint["classification"]["sku_id"] == "900003" and hint["sku"] == "spring"
    assert hint["binding"]["asset_sku"] is None
    monkeypatch.setattr(
        sku,
        "urlopen",
        lambda *a, **kw: response(["900008^其他品类", "900009^乐事黄瓜味超值分享系列袋装135克"], project=213),
    )
    views = Views(None, records={}, carton=rgb, segment=client.SegmentClient(classifier=sku.SkuClassifier("snack")))
    inventory = views.get_inventory()
    assert inventory["candidates"][0]["classification"]["domain"] == "snack"
    assert inventory["candidates"][0]["binding"]["status"] == "unmapped"
    assert inventory["candidates"][1]["classification"] is None


def test_scan_maps_sam_boxes_back_to_original_food_photo_without_padding(monkeypatch):
    from examples.hei_rebot.sku_scan import scan

    frame = np.full((960, 540, 3), [245, 66, 10], dtype=np.uint8)

    def segment(request, timeout):
        prompt = json.loads(request.data)["prompt"]
        # Letterbox content is [185,0,455,480). One box is wholly padding.
        outlines = [[[175, 40], [284, 40], [284, 79], [175, 79]], [[1, 5], [11, 5], [11, 30], [1, 30]]]
        return BytesIO(json.dumps(dict(prompt=prompt, outlines=outlines)).encode())

    def classify(rgb, boxes):
        assert rgb.shape == frame.shape
        assert boxes == [[0, 80, 200, 160]]
        return [None]

    monkeypatch.setattr(client, "urlopen", segment)
    assert scan(frame, "snack box", client.ObjectClient(), classify) == [
        dict(
            box_xyxy=[0, 80, 200, 160],
            classification=None,
            binding=dict(asset_sku=None, status="unknown", variant=None),
        )
    ]


def test_sft_rejects_extra_private_fields_in_classification(monkeypatch):
    pytest.importorskip("hei_robot_mujoco_physics_scene")
    from examples.hei_rebot.ari.views import Views
    from examples.hei_rebot.perception import sku
    from examples.hei_rebot.restocking.samples import _check_measurement

    monkeypatch.setattr(client, "urlopen", sam)
    monkeypatch.setattr(sku, "urlopen", lambda *a, **kw: response([ORANGE, ZERO]))
    views = Views(lambda _: FRAME, segment=client.ObjectClient(classifier=sku.SkuClassifier("beverage")))
    result = views.find_object("Coke375")
    call = dict(tool="find_object", arguments=dict(query="Coke375"), result=result)
    report = dict(steps=0, depth_sources=dict(front="none"))
    _check_measurement(call, report, dict(front=(1, 0)))
    obj = result["objects"][0]
    obj["match"] = "unmapped"
    with pytest.raises(ValueError):
        _check_measurement(call, report, dict(front=(1, 0)))
    obj["match"] = "variant_only"
    obj["classification"] = dict(object_id=21)
    with pytest.raises(ValueError):
        _check_measurement(call, report, dict(front=(1, 0)))


def test_unrelated_or_conflicting_class_never_becomes_a_shelf_sku(monkeypatch):
    from examples.hei_rebot.ari.views import Views
    from examples.hei_rebot.perception import sku

    monkeypatch.setattr(client, "urlopen", sam)
    monkeypatch.setattr(sku, "urlopen", lambda *a, **kw: response(["900001^不同包装", "900011^Non-beverage - food"]))
    writes = []
    views = Views(
        lambda _: FRAME,
        segment=client.ObjectClient(classifier=sku.SkuClassifier("beverage")),
        front_candidates=lambda frame_id, asset, regions: writes.append((asset, len(regions))),
    )
    result = views.find_object("REN2304-00381")
    assert result["count"] == 0 and not result["objects"]
    assert writes == [(None, 1)]


@pytest.mark.parametrize(
    "label, query, status, asset",
    [
        ("900005^芬达橙味塑料瓶1500毫升", "REN2304-00368", "spec_match", "REN2304-00368"),
        ("900006^芬达橙味零卡塑料瓶1000ml", "REN2304-00422", "different", "REN2304-00382"),
        ("900007^芬达橙味瓶装1000毫升", "REN2304-00382", "different", "REN2304-00422"),
        (ZERO, "Coke375", "variant_only", None),
        ("900004^可口可乐瓶装600毫升", "Coke375", "different", None),
        ("900004^可口可乐瓶装600毫升", "REN2303-00395", "variant_only", None),
        ("900001^芬达橙味瓶装500毫升", "REN2304-00381", "conflict", None),
        ("99999999^芬达零卡橙味瓶装500毫升", "REN2304-00381", "unmapped", None),
        ("900012^堆头_芬达零卡橙味瓶装500毫升_塑料膜12瓶", "REN2304-00381", "unknown", None),
    ],
)
def test_master_and_asset_identity_must_agree(label, query, status, asset):
    from examples.hei_rebot.perception import sku

    prediction = sku._prediction("beverage", label, 0.97)
    binding = sku.package_binding(prediction, query)
    assert (binding["asset_sku"], binding["status"]) == (asset, status)
    other_domain = sku._prediction("snack", ORANGE, 0.98)
    assert sku.package_binding(other_domain, query)["asset_sku"] is None


def test_zero_and_original_are_ranked_separately_without_claiming_volume(monkeypatch):
    from examples.hei_rebot.ari.views import Views
    from examples.hei_rebot.perception import sku

    monkeypatch.setattr(client, "urlopen", sam)
    monkeypatch.setattr(sku, "urlopen", lambda *a, **kw: response([ZERO, "900004^可口可乐瓶装600毫升"]))
    views = Views(lambda _: FRAME, segment=client.ObjectClient(classifier=sku.SkuClassifier("beverage")))
    for query, box in [("Coke375", BOXES[1]), ("REN2303-00395", BOXES[0])]:
        (first,) = views.find_object(query)["objects"]
        assert first["box_xyxy"] == box and first["bottom_xyz"] is None
        assert first["match"] == "variant_only" and "classification" not in first


def test_matching_box_can_survive_three_distractors_in_the_student_request(monkeypatch):
    from examples.hei_rebot.ari.views import Views
    from examples.hei_rebot.perception import sku
    from examples.hei_rebot.perception.spatial import Frame
    from examples.hei_rebot.restocking.context import EpisodeContext
    from examples.hei_rebot.restocking.decision import Decisions

    def proposals(request, timeout):
        prompt = json.loads(request.data)["prompt"]
        outlines = [[[x, 1], [x + 3, 1], [x + 3, 14], [x, 14]] for x in (0, 5, 10, 15)]
        return BytesIO(json.dumps(dict(prompt=prompt, outlines=outlines)).encode())

    monkeypatch.setattr(client, "urlopen", proposals)
    labels = [sku._prediction("beverage", name, 0.96) for name in [ZERO, ZERO, ZERO, ORANGE]]
    z = np.ones((16, 20))
    frame = Frame(FRAME, 0, z, [[50, 0, 10], [0, 50, 8], [0, 0, 1]], np.eye(4), "rgbd")
    views = Views(None, capture=lambda _: frame, segment=client.ObjectClient(classifier=lambda *_: labels))
    result = views.find_object("REN2304-00381")
    assert result["count"] == 1 and result["objects"][0]["pixel_xy"][0] >= 15
    call = dict(tool="find_object", arguments=dict(query=result["query"]), result=result)
    turn = dict(code="x = robo.find_object(query='REN2304-00381')", feedback=dict(call_results=[call], exception=None))
    prior = Decisions.prior([turn])
    assert prior[0]["result"]["objects"][0]["match"] == "spec_match"
    assert not any(key in json.dumps(prior) for key in ("sku_id", "classification", "confidence", "binding"))
    context = EpisodeContext()
    context.record(turn)
    first = next(iter(context.findings.values()))
    assert first["match"] == "spec_match" and "classification" not in first


def test_builder_checks_package_metadata_before_exporting_ids():
    from examples.hei_rebot.build_sku_packages import build

    row = dict(
        sku_id=900001,
        sku_name="芬达零卡橙味瓶装500毫升",
        type_name="饮料酒水",
        brand_name="芬达",
        subbrand_name="零卡",
        flavor_name="橙味",
        shape_name="塑料瓶",
        capacity="500ml",
    )
    source = [
        row,
        dict(row, sku_id=900013, sku_name=456),
        dict(row, sku_id=617, capacity="1000ml"),
        dict(row, sku_id=618, shape_name="玻璃瓶"),
        dict(row, sku_id=619, sku_name="组合装_芬达零卡橙味瓶装500毫升"),
        dict(row, sku_id=620, flavor_name="柠檬"),
        dict(row, sku_id=621, sku_name="芬达橙味瓶装1000毫升", capacity="1000ml"),
    ]
    rows = {r["sku_id"]: r for r in build(source)}
    assert rows["900001"]["asset_sku"] == "REN2304-00381"
    assert rows["617"]["variant"] == "Fanta Zero Orange" and not rows["617"]["asset_sku"]
    assert [key for key, entry in rows.items() if entry["asset_sku"]] == ["900001"]
    with pytest.raises(ValueError, match="Duplicate"):
        build([row, dict(row, sku_name="芬达橙味瓶装1000毫升")])
