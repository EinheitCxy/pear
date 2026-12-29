"""Check shelf evidence on a few contact shapes, without rendering or running a policy."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("mujoco", minversion="3.5.0")

import mujoco as mj

from examples.hei_rebot.evaluation.order import CHECKS, WINDOW, OrderScore
from examples.hei_rebot.scenes import retail_mjcf

FIRST = "hei_object_stock_Coke375_7"
SECOND = "hei_object_stock_Coke375_18"
WRONG = "hei_object_stock_Coke375XL_12"
DISPLAY = "hei_object_store_product_Coke375_8"


@pytest.fixture
def station(monkeypatch, request):
    monkeypatch.setattr(retail_mjcf, "catalog", lambda: {"Coke375": 0.2})
    locations = {FIRST: "-0.1 -1 0.1", SECOND: "0 -1 0.1", WRONG: "0.1 -1 0.1", DISPLAY: "-0.15 -0.3 0.601"}
    yaw = getattr(request, "param", 0)
    bottles = "".join(
        f'<body name="{name}" pos="{pos}"><freejoint name="{name}_free"/><geom type="cylinder" size="0.03 0.1"/></body>'
        for name, pos in locations.items()
    )
    model = mj.MjModel.from_xml_string(
        f"""<mujoco><worldbody>
        <geom name="stock_floor" type="box" pos="0 -1 -0.0099" size="0.3 0.2 0.01"/>
        <geom name="shelf_top_1" type="box" pos="0 0 0.49" size="0.25 0.45 0.01" euler="0 0 {yaw}"/>
        <geom name="shelf_top_2" type="box" pos="0 0 0.91" size="0.25 0.45 0.01"/>
        <geom name="left" type="box" pos="-0.1 0.24 0.7095" size="0.01 0.01 0.01"/>
        <geom name="right" type="box" pos="-0.1 0.34 0.7095" size="0.01 0.01 0.01"/>
        {bottles}</worldbody></mujoco>"""
    )
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return SimpleNamespace(
        model=model,
        data=data,
        sku="Coke375",
        ticks=0,
        objects={model.body(name).id: name for name in locations},
        pads={side: [model.geom(side).id] for side in ("left", "right")},
        shelf=model.geom("shelf_top_1").id,
    )


def place(sim, name, x=-0.1, y=0.1, z=0.5999):
    sim.data.joint(name + "_free").qpos[:3] = [x, y, z]


def return_to_carton(sim, name):
    joint = sim.data.joint(name + "_free")
    start = sim.model.jnt_qposadr[joint.id]
    joint.qpos[:] = sim.model.qpos0[start : start + 7]


def record(sim, score, steps=250):
    mj.mj_forward(sim.model, sim.data)
    for _ in range(steps):
        sim.ticks += 1
        score.observe()
    result = score.result()
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


def test_empty_window_matches_report_contract_without_a_station():
    result = OrderScore(None, "left").result()
    assert WINDOW == 250
    assert result["checks"] == dict.fromkeys(CHECKS, False)
    assert not result["success"] and result["samples"] == 0 and result["matched_object"] is None


@pytest.mark.parametrize("name, side, lateral", [(FIRST, "left", 0.0), (SECOND, "right", -0.1)])
def test_either_matching_carton_item_can_fill_a_vacancy(station, name, side, lateral):
    score = OrderScore(station, side)
    assert score.result()["samples"] == 0 and not score.result()["success"]
    score.begin()
    place(station, name, y=lateral)
    assert not record(station, score, 249)["success"]
    score.begin()
    result = record(station, score, 1)
    assert result["samples"] == 250 and result["matched_object"] == name
    assert result["success"] and all(result["checks"].values())
    station.ticks += 1  # Lost evidence breaks the continuous window.
    assert not score.result()["success"]
    assert not record(station, score, 1)["success"]


@pytest.mark.parametrize(
    "name, xyz, check",
    [
        (DISPLAY, (-0.10, 0.1, 0.5999), "supported"),
        (WRONG, (-0.10, 0.1, 0.5999), "sku"),
        (FIRST, (-0.10, -0.1, 0.5999), "in_region"),
        (FIRST, (0.10, 0.1, 0.5999), "in_region"),
        (FIRST, (-0.10, 0.1, 0.61), "supported"),
        (FIRST, (-0.10, 0.1, 0.3801), "supported"),  # Touching the underside by the cap.
        (FIRST, (-0.2799, 0.1, 0.49), "supported"),  # Side contact only.
        (FIRST, (-0.10, 0.24, 0.5999), "released"),
        (SECOND, (-0.10, 0.34, 0.5999), "released"),
    ],
)
def test_independent_placement_failures(station, name, xyz, check):
    score = OrderScore(station, "left")
    score.begin()
    place(station, name, *xyz)
    result = record(station, score)
    assert not result["success"] and result["matched_object"] is None
    assert not result["checks"][check]


@pytest.mark.parametrize("channel", ["shelf", "upper", "display", "footprint"])
def test_cannot_establish_vacancy_from_missing_initial_geometry(station, channel):
    m, d = station.model, station.data
    display = m.body(DISPLAY).id
    point = {
        "shelf": d.geom_xpos[station.shelf],
        "upper": d.geom_xpos[m.geom("shelf_top_2").id],
        "display": d.xpos[display],
        "footprint": d.geom_xpos[m.body_geomadr[display]],
    }[channel]
    point[0] = float("nan")
    score = OrderScore(station, "right")
    with pytest.raises(ValueError, match="initial shelf"):
        score.begin()
    assert not score.started and not score.result()["success"]


@pytest.mark.parametrize("channel", ["frame", "pos"])
def test_bad_second_contact_cannot_look_like_exactly_one_supported_product(station, channel):
    score = OrderScore(station, "left")
    score.begin()
    place(station, FIRST)
    place(station, SECOND, y=-0.1)
    mj.mj_forward(station.model, station.data)
    contact = station.data.contact
    rows = (station.model.geom_bodyid[contact.geom] == station.model.body(SECOND).id).any(1)
    assert rows.any()
    getattr(contact, channel)[rows, 2] = float("nan")
    for tick in range(1, WINDOW + 1):
        station.ticks = tick
        score.observe()
    assert score.evidence() == [] and not score.result()["success"]
    return_to_carton(station, SECOND)
    assert not record(station, score, WINDOW - 1)["success"]
    assert record(station, score, 1)["success"]


@pytest.mark.parametrize("fault", [KeyError, IndexError, ArithmeticError, TypeError, ValueError])
def test_private_scoring_error_never_becomes_a_program_error(fault):
    from examples.hei_rebot.restocking.motion import _record_evidence

    def fail():
        raise fault("shelf_top_2")

    with pytest.raises(RuntimeError, match="Order evidence collection failed") as err:
        _record_evidence(fail)
    assert isinstance(err.value.__cause__, fault)
    assert "shelf_top" not in str(err.value)


def test_initial_occupancy_cannot_be_vacated_by_pushing_stock_aside(station):
    score = OrderScore(station, "right")
    score.begin()
    place(station, DISPLAY, x=0.15, y=-0.30)
    place(station, FIRST, x=-0.11, y=-0.30)
    mj.mj_forward(station.model, station.data)
    score.begin()
    result = record(station, score)
    assert result["checks"]["in_region"] and not result["checks"]["vacant"]
    assert not result["success"]


def test_undelivered_candidate_is_not_reported_as_a_damaged_neighbor(station):
    score = OrderScore(station, "left")
    score.begin()
    place(station, FIRST, y=-1, z=0.25)
    result = record(station, score)
    assert not result["success"]
    assert not result["neighbors"]["events"]
    assert result["neighbors"]["unassigned_candidates"][0]["object"] == FIRST
    # Once the second item is delivered, damage to the first one counts.
    place(station, SECOND)
    result = record(station, score)
    assert result["placement_success"] and not result["success"]
    assert result["neighbors"]["events"][0]["object"] == FIRST


def test_stationary_matching_stock_is_not_a_carried_bottle(station):
    place(station, WRONG, x=0.0599, y=-1, z=0.1)
    mj.mj_forward(station.model, station.data)
    score = OrderScore(station, "left")
    score.begin()
    place(station, FIRST)
    result = record(station, score)
    assert result["neighbors"] == dict(status="clean", events=[])
    assert result["success"]


def test_displaced_display_blocks_other_vacancy_until_same_product_is_restored(station):
    score = OrderScore(station, "left")
    score.begin()
    place(station, SECOND)
    place(station, DISPLAY, x=-0.15, y=-0.65, z=0.1)
    failed = record(station, score)
    assert failed["checks"]["vacant"] and failed["placement_success"]
    assert not failed["success"] and not failed["checks"]["neighbors_restored"]
    assert failed["neighbors"]["status"] == "unresolved"
    # High enough but floating at the old XY must not count as restoration.
    place(station, DISPLAY, x=-0.15, y=-0.30, z=0.604)
    assert not record(station, score)["success"]
    place(station, DISPLAY, x=-0.15, y=-0.30)
    assert not record(station, score, WINDOW - 1)["success"]
    final = record(station, score, 1)
    assert final["success"] and final["matched_object"] == SECOND
    assert final["neighbors"]["status"] == "restored"
    (event,) = final["neighbors"]["events"]
    assert event["object"] == DISPLAY and event["dropped"]
    assert event["stable_steps"] == WINDOW and event["first_tick"] == 1


@pytest.mark.parametrize("cause", ["pad", "body", "product"])
def test_neighbor_contact_is_archived_even_after_recovery(station, cause):
    pad = station.model.geom("left").id
    if cause == "body":
        station.pads["left"] = []
        station.robot = [pad]
    if cause == "product":
        # The carried bottle touches its neighbour but the robot does not.
        place(station, DISPLAY, x=-0.10, y=0.1599)
    else:
        place(station, DISPLAY, x=-0.10, y=0.24)
    mj.mj_forward(station.model, station.data)
    score = OrderScore(station, "left")
    score.begin()
    place(station, SECOND)
    result = record(station, score)
    assert not result["checks"]["neighbors_restored"]
    (event,) = result["neighbors"]["events"]
    assert event["object"] == DISPLAY and event["contact_steps"] == WINDOW
    assert event["via"] == ["product" if cause == "product" else "robot"]
    assert not event["displaced"]
    if cause == "product":
        place(station, SECOND, y=0.06)
    else:
        place(station, DISPLAY, x=-0.10, y=0.24, z=0.599)
    final = record(station, score)
    assert final["neighbors"]["status"] == "contact_only"
    assert final["success"]


def test_carton_neighbor_tilt_and_incomplete_evidence_are_not_a_clean_order(station):
    score = OrderScore(station, "left")
    score.begin()
    place(station, FIRST)
    station.data.joint(WRONG + "_free").qpos[3:] = [0.70710678, 0.70710678, 0, 0]
    result = record(station, score)
    assert not result["success"] and result["neighbors"]["events"][0]["tipped"]
    station.data.joint(WRONG + "_free").qpos[3:] = [1, 0, 0, 0]
    station.ticks += 1
    result = record(station, score)
    assert not result["success"] and result["neighbors"]["status"] == "incomplete"


def test_two_half_windows_do_not_add_up_and_later_correction_is_allowed(station):
    score = OrderScore(station, "left")
    score.begin()
    place(station, FIRST)
    record(station, score, 125)
    return_to_carton(station, FIRST)
    place(station, SECOND)
    result = record(station, score, 125)
    assert result["checks"]["quantity"] and not result["checks"]["same_object"]
    assert not result["success"]
    assert record(station, score, 125)["matched_object"] == SECOND


def test_extra_fallen_wrong_sku_in_other_half_counts_even_for_one_step(station):
    score = OrderScore(station, "left")
    score.begin()
    place(station, FIRST)
    place(station, WRONG, x=0.1, y=-0.2, z=0.5299)
    station.data.joint(WRONG + "_free").qpos[3:] = [0.70710678, 0.70710678, 0, 0]
    record(station, score, 1)
    return_to_carton(station, WRONG)
    result = record(station, score, 249)
    assert not result["success"] and not result["checks"]["quantity"]
    assert record(station, score, 1)["success"]


@pytest.mark.parametrize("channel, limit", [(1, 0.01), (4, 0.1)])
def test_peak_velocity_including_first_sample_is_strict(station, channel, limit):
    score = OrderScore(station, "left")
    score.begin()
    place(station, FIRST)
    velocity = station.data.joint(FIRST + "_free").qvel
    velocity[channel] = limit
    record(station, score, 1)
    velocity[channel] = 0
    result = record(station, score, 249)
    assert not result["checks"]["stable"] and not result["success"]
    assert record(station, score, 1)["success"]


@pytest.mark.parametrize("channel,bad", [(0, float("nan")), (4, float("nan")), (1, float("inf"))])
@pytest.mark.parametrize("fault", [1, 127, 250])
def test_missing_velocity_breaks_the_continuous_window(station, channel, bad, fault):
    score = OrderScore(station, "left")
    score.begin()
    place(station, FIRST)
    mj.mj_forward(station.model, station.data)
    velocity = station.data.joint(FIRST + "_free").qvel
    for tick in range(1, WINDOW + 1):
        station.ticks = tick
        velocity[channel] = bad if tick == fault else 0.001
        score.observe()
    assert not score.result()["success"]
    json.dumps([score.result(), score.evidence()], allow_nan=False)
    velocity[channel] = 0
    assert not record(station, score, fault - 1)["success"]
    assert record(station, score, 1)["success"]


def test_tipped_bottle_cannot_pass(station):
    score = OrderScore(station, "left")
    score.begin()
    place(station, SECOND, z=0.5299)
    station.data.joint(SECOND + "_free").qpos[3:] = [0.70710678, 0.70710678, 0, 0]
    result = record(station, score)
    assert result["checks"]["supported"] and not result["checks"]["upright"]
    assert not result["success"]


@pytest.mark.parametrize("station", [90], indirect=True)
def test_front_left_is_shelf_relative(station):
    # A +90 degree yaw maps shelf front to -Y and left to -X.
    score = OrderScore(station, "left")
    score.begin()
    place(station, FIRST, x=-0.1, y=-0.1)
    assert record(station, score)["success"]


@pytest.mark.parametrize("dt, count", [(0.002, 250), (0.001, 500), (0.0005, 1000)])
def test_half_second_is_independent_of_solver_step(station, dt, count):
    station.model.opt.timestep = dt
    score = OrderScore(station, "left")
    score.begin()
    place(station, FIRST)
    assert not record(station, score, count - 1)["success"]
    assert record(station, score, 1)["success"]
