"""Sensor-only order admission and teacher attribution, without contacting a model."""

import json
from copy import deepcopy

import pytest

from examples.hei_rebot.evaluation.order import CHECKS, WINDOW
from examples.hei_rebot.restocking.order import planogram, work_order
from examples.hei_rebot.training.sensor_orders import compare_observation, teacher_labels, verify_window

BOTTLE = "hei_object_stock_Coke375_1"


def accepted(sku="Coke375"):
    bottle = f"hei_object_stock_{sku}_1"
    checks = dict.fromkeys(CHECKS, True)
    score = dict(
        success=True,
        placement_success=True,
        neighbors=dict(status="clean", events=[]),
        samples=WINDOW,
        checks=checks,
        matched_object=bottle,
        supported_objects=[bottle],
        max_quantity=1,
        peak_speed_m_s=0.002,
        peak_spin_rad_s=0.02,
    )
    report = dict(
        scoring="order",
        claim="success",
        success=True,
        physical_success=True,
        privileged=False,
        grasp_assist=False,
        controller="astra_student_tools",
        steps=400,
        elapsed_s=0.8,
        ledger_steps=400,
        episode=dict(seed=4, sku=sku),
        order=work_order(sku),
        planogram=planogram(sku, 4),
        order_score=score,
        checks=checks,
        reason=None,
        sensor_experiment=dict(
            operation_frame="map",
            initial="front_rgbd_survey",
            base_velocity="body_wheel_encoders",
            front_pose="wheel_odometry_lift_urdf",
            features=["bus", "wheels"],
        ),
        depth_sources=dict(front="sim_rgbd", left_wrist="none", right_wrist="none"),
        navigation=dict(mode="controlled"),
    )
    rows = [
        dict(
            tick=tick,
            supported_objects=[bottle],
            released=True,
            upright=0.999,
            in_region=True,
            vacant=True,
            speed_m_s=0.002,
            spin_rad_s=0.02,
        )
        for tick in range(401 - WINDOW, 401)
    ]
    return report, rows


@pytest.mark.parametrize(
    "bad",
    [
        dict(released=False),
        dict(upright=0.98),
        dict(speed_m_s=0.01),
        dict(spin_rad_s=0.10),
        dict(spin_rad_s=-1),
        dict(speed_m_s=float("nan")),
        dict(speed_m_s=False),
        dict(spin_rad_s=False),
        dict(upright=True),
        dict(tick=float(401 - WINDOW + 88)),
        dict(tick=400),
        dict(supported_objects=[BOTTLE, "extra"]),
        dict(supported_objects=["hei_object_stock_Coke375_2"]),
        dict(vacant=False),
        dict(in_region=False),
    ],
)
def test_one_bad_step_rejects_whole_sensor_order(bad):
    report, rows = accepted()
    assert verify_window(report, rows) == report["order"]
    rows[88].update(bad)
    with pytest.raises(ValueError):
        verify_window(report, rows)


@pytest.mark.parametrize(
    "bad",
    [
        dict(privileged=True),
        dict(grasp_assist=True),
        dict(physical_success=False),
        dict(steps=401),
        dict(steps=400.0),
        dict(ledger_steps=400.0),
        dict(navigation=None),
        dict(sensor_experiment=None),
        dict(sensor_experiment=dict(initial="oracle")),
        dict(scoring="designated"),
        dict(elapsed_s=None),
        dict(elapsed_s=0.79995),
        dict(depth_sources=dict(front="sim_rgbd", left_wrist="none", right_wrist="predicted")),
        dict(success=False),
        dict(claim=None),
    ],
)
def test_reject_nonstudent_or_incomplete_sensor_order(bad):
    report, rows = accepted()
    with pytest.raises(ValueError):
        verify_window(dict(report, **bad), rows)


def test_order_rejects_inconsistent_score_or_plan():
    report, rows = accepted()
    score = report["order_score"]
    for change in (
        dict(samples=WINDOW - 1),
        dict(samples=float(WINDOW)),
        dict(max_quantity=True),
        dict(checks=dict(score["checks"], released=1)),
        dict(checks=dict(score["checks"], vacant=False)),
        dict(matched_object="hei_object_stock_Coke375XL_1"),
    ):
        with pytest.raises(ValueError, match="order"):
            verify_window(dict(report, order_score=dict(score, **change)), rows)
    with pytest.raises(ValueError, match="order"):
        verify_window(dict(report, planogram=dict(report["planogram"], slot_xyz_m=[0, 0, 0])), rows)


def _recovered_neighbor():
    event = dict(
        object="hei_object_store_product_spring_7",
        first_tick=11,
        last_tick=150,
        via=["robot"],
        contact_steps=12,
        max_shift_m=0.52,
        displaced=True,
        tipped=True,
        dropped=True,
        stable_steps=250,
    )
    return dict(status="restored", events=[event])


def test_recovered_neighbor_is_admitted_only_after_independent_stability_window():
    report, rows = accepted()
    score = report["order_score"]
    restored = _recovered_neighbor()
    (event,) = restored["events"]
    score["neighbors"] = restored
    assert verify_window(report, rows) == report["order"]
    for bad in (
        None,
        dict(status="clean", events=[event]),
        dict(status="unresolved", events=[]),
        dict(restored, events=[]),
        dict(restored, events=[dict(event, object=BOTTLE)]),
        dict(restored, events=[dict(event, stable_steps=249)]),
        dict(restored, events=[dict(event, last_tick=151)]),
        dict(restored, events=[dict(event, max_shift_m=float("nan"))]),
    ):
        with pytest.raises(ValueError, match="neighbor"):
            verify_window(dict(report, order_score=dict(score, neighbors=bad)), rows)


def test_zero_velocity_must_be_measured_even_when_stationary():
    report, rows = accepted()
    for row in rows:
        row["speed_m_s"] = 0
    report["order_score"]["peak_speed_m_s"] = 0.0
    assert verify_window(report, rows) == report["order"]
    report["order_score"]["peak_speed_m_s"] = False
    with pytest.raises(ValueError, match="peak"):
        verify_window(report, rows)


def test_prefix_failed_cells_and_teacher_metadata(tmp_path):
    done = dict(tool="finish", arguments=dict(status="success"), result=dict(status="finished"))
    turns = []
    for i in range(4):
        actor = "astra" if i else "qwen_prefix"
        code = ["robo.state()", "robo.move_pose()", "print(robo.get_planogram())", 'robo.finish(status="success")'][i]
        result = (
            [dict(tool="get_planogram", arguments={}, result={"side": "left"})] if i == 2 else [done] if i == 3 else []
        )
        turns.append(
            dict(
                actor=actor,
                code=code,
                feedback=dict(exception=None if i != 1 else dict(type="ValueError"), call_results=result),
            )
        )
        if i:
            d = tmp_path / "astra" / f"{i:04d}"
            d.mkdir(parents=True)
            meta = dict(model="gpt-6.3-astra", reasoning_effort="medium", returncode=0)
            (d / "metadata.json").write_text(json.dumps(meta))
            (d / "response.txt").write_text(json.dumps(dict(code=code)))
    eligible = {3: turns[2]["code"], 4: turns[3]["code"]}
    assert teacher_labels(tmp_path, turns, 1) == eligible
    stopped = dict(done, arguments=dict(status="stuck", summary="blocked"))
    for pos in range(len(turns)):  # Prefix, exception, regular teacher, and before finish in the final cell.
        modified = deepcopy(turns)
        modified[pos]["feedback"]["call_results"].insert(0, stopped)
        with pytest.raises(ValueError, match="finish"):
            teacher_labels(tmp_path, modified, 1)
    # A rejected call that produced no terminal receipt cannot end the order.
    interrupted = deepcopy(turns)
    interrupted[0].update(code='robo.finish(status="invalid")', feedback=dict(exception="invalid", call_results=[]))
    assert teacher_labels(tmp_path, interrupted, 1) == eligible
    # Both primitive actions and nested receipts can report a controller failure without a Python exception.
    failure = dict(status="execution_failed", executed_steps=0)
    for outcome in [failure, dict(receipt=failure)]:
        modified = deepcopy(turns)
        call = dict(tool="move_pose", arguments={}, result=outcome)
        modified[1]["feedback"] = dict(exception=None, call_results=[call])
        assert teacher_labels(tmp_path, modified, 1) == eligible
    for pos, changes in [
        (0, dict(actor="astra")),
        (1, dict(code="a=1")),
        (3, dict(feedback=dict(exception=None, call_results=[]))),
    ]:
        modified = deepcopy(turns)
        modified[pos].update(changes)
        with pytest.raises(ValueError):
            teacher_labels(tmp_path, modified, 1)
    (d / "metadata.json").write_text(json.dumps(dict(meta, reasoning_effort="low")))
    with pytest.raises(ValueError):
        teacher_labels(tmp_path, turns, 1)


def test_replayed_text_never_accepts_teacher_guidance_or_extra_fields():
    frame = [dict(role="system", content="student"), dict(role="user", content=[dict(type="text", text="abc")])]
    body = dict(messages=frame, max_tokens=512)
    for bad in [
        dict(body, score=1),
        dict(body, messages=[dict(frame[0], content="teacher"), frame[1]]),
        dict(body, messages=[frame[0], dict(frame[1], content=[dict(type="text", text="true position")])]),
    ]:
        with pytest.raises(ValueError):
            compare_observation(bad, body)


def test_only_successful_navigation_can_return_a_pose_error():
    from examples.hei_rebot.navigation.control import receipt
    from examples.hei_rebot.training.sensor_orders import _usable

    reached = receipt(
        receipt_id="nav-1",
        target=[1.5, -0.2, 0.0],
        measured=[1.49, -0.2, 0.0],
        status="reached",
        stopped=True,
        reason=None,
    )
    goal = dict(x=1.5, y=-0.2, yaw=0.0)
    for wrap in (lambda r: r, lambda r: dict(receipt=r)):
        call = dict(tool="navigate", arguments=goal, result=wrap(reached))
        assert _usable(call)
        assert not _usable(dict(call, arguments=dict(goal, x=1.51)))
        assert not _usable(dict(tool="move_pose", result=wrap(reached)))
        for bad in (
            dict(status="failed"),
            dict(stopped=False),
            dict(measured=None, error=[3.0, 0.0, 0.0]),
            dict(measured=[-1.5, -0.2, 0.0], error=[3.0, 0.0, 0.0]),
            dict(error=[0, 0, 0]),
            dict(reason="lost"),
            dict(target=[0, -0.2, 0.0]),
            dict(frame="world"),
            dict(error="timeout"),
            dict(error=[1, 2]),
            dict(error=[True, 0, 0]),
            dict(error=[0, float("nan"), 0]),
        ):
            assert not _usable(dict(call, result=wrap(dict(reached, **bad))))
        for failure in (dict(status="error"), dict(error="failed")):
            assert not _usable(dict(tool="find_object", result=wrap(failure)))
    assert not _usable(dict(call, result=dict(error="timeout", receipt=reached)))


def test_surveyed_navigation_accepts_only_public_map_fields():
    from examples.hei_rebot.navigation.maps import Shelf, ShelfMap
    from examples.hei_rebot.training.sensor_orders import _public_navigation

    view = dict(stamp=1.0, tick=500, frame_id=2, camera="front", source="rgbd")
    shelves = dict(name="aisle", revision="r1", view=view, shelves=[])
    nav = dict(frame="map", pose=[0.0, 0.0, 0.0], localization="front_rgbd_survey_wheel_odometry", shelf_map=shelves)
    assert _public_navigation(nav, 500, 0.002)
    samples = dict(step_m=0.2, rows=["#?........."] * 11)
    assert _public_navigation(dict(nav, static_samples=samples), 500, 0.002)
    for bad in (
        dict(nav, true_pose=[1, 2, 3]),
        dict(nav, map={"stock_id": BOTTLE}),
        dict(nav, static_samples=dict(samples, rows=[{"true_pose": [1, 2, 3]}] * 11)),
        dict(nav, static_samples=dict(samples, area_rows=["."] * 11)),
        dict(nav, static_samples=dict(samples, rows=["..........."] * 10)),
        dict(nav, static_samples=dict(samples, rows=["..........!"] * 11)),
        dict(nav, shelf_map=dict(shelves, view=dict(view, stamp={"truth": 1}))),
        dict(nav, shelf_map=dict(shelves, view=dict(view, source="sim_rgbd"))),
        dict(nav, shelf_map=dict(shelves, shelves=[{"target_xyz": [0, 0, 0]}])),
    ):
        assert not _public_navigation(bad, 500, 0.002)
    deck = Shelf("deck", 2, (0.1, 0.2, 0.4), 0.0, 0.6, 0.2, 0.3)
    grid = ShelfMap("aisle", "r1", [deck]).summary()
    shelf = grid["shelves"][0]
    product = dict(
        sku="Coke375",
        bottom_xyz=[0, 0, 0.4],
        local_xyz=[0, 0, 0],
        uncertainty_mm=None,
        fit_residual_mm=1.0,
        observations=1,
    )
    patch = dict(view=view, free=[], occupied=[[0, 0, 0.1, 0.1]], products=[product])
    shelf.update(history=[patch], static_standoff_m=dict(left=[[0.5, 1.3]], right=[], whole=[]))
    assert _public_navigation(dict(nav, shelf_map=grid), 500, 0.002)
    product["match"] = "variant_only"
    assert _public_navigation(dict(nav, shelf_map=grid), 500, 0.002)
    assert not _public_navigation(dict(nav, shelf_map=dict(grid, sightings=[])), 500, 0.002)
    product["classification"] = dict(sku_id="900003")
    assert not _public_navigation(dict(nav, shelf_map=grid), 500, 0.002)
    del product["classification"]
    for obj, key, bad in (
        (product, "match", "inferred_by_model"),
        (shelf, "cell_m", [0.05, 0.05, 0.05]),
        (shelf, "static_standoff_m", dict(left=[[0.5, {"truth": 1}]])),
        (patch, "free", [[0, 0, 1]]),
        (patch, "occupied", [[0, 0, 1, float("inf")]]),
        (product, "observations", {"hidden": 1}),
        (product, "bottom_xyz", [0, 0, True]),
    ):
        previous, obj[key] = obj[key], bad
        assert not _public_navigation(dict(nav, shelf_map=grid), 500, 0.002)
        obj[key] = previous


@pytest.mark.parametrize("historical", [False, True])
def test_shelf_exposures_cannot_postdate_the_request(historical):
    from examples.hei_rebot.navigation.maps import Shelf, ShelfMap
    from examples.hei_rebot.training.sensor_orders import _public_navigation

    grid = ShelfMap("aisle", "r1", [Shelf("deck", 2, (0.1, 0.2, 0.4), 0.0, 0.6, 0.2, 0.3)]).summary()
    nav = dict(
        frame="map", stamp=0.8, pose=[0.0, 0.0, 0.0], localization="front_rgbd_survey_wheel_odometry", shelf_map=grid
    )
    view = dict(stamp=0.8, tick=400, frame_id=4, camera="front", source="rgbd")
    grid["view"] = view
    if historical:
        # Different exposures may legitimately share a paused physics clock.
        view = dict(view, frame_id=1)
        grid["shelves"][0]["history"].append(dict(view=view, free=[], occupied=[], products=[]))
    assert _public_navigation(nav, 400, 0.002)
    assert not _public_navigation(dict(nav, stamp=0.802), 400, 0.002)
    # A self-consistent old clock is valid in history, never in the current-view slot.
    grid["view"].update(tick=300, stamp=0.6)
    assert not _public_navigation(nav, 400, 0.002)
    grid["view"].update(tick=400, stamp=0.8)
    if historical:
        view.update(tick=300, stamp=0.6)
        grid["view"] = None
        assert _public_navigation(nav, 400, 0.002)
    for tick, stamp in ((1000, 2.0), (401, 0.8), (400, 2.0), (350, 0.8), (-1, -0.002)):
        view.update(tick=tick, stamp=stamp)
        assert not _public_navigation(nav, 400, 0.002)


def wait_record(start, steps):
    return dict(
        tool="inference_wait",
        kwargs=dict(steps=steps),
        env_steps=steps,
        ok=True,
        summary=dict(
            before=dict(tick=start, gap_mm=dict(right=0.0, left=0.0)),
            after=dict(tick=start + steps, gap_mm=dict(right=0.0, left=0.0)),
            gap_delta_mm=dict(right=0.0, left=0.0),
            duration_s=steps * 0.002,
        ),
    )


def test_wait_keeps_missing_encoders_distinct_from_closed_jaws():
    from examples.hei_rebot.training.sensor_orders import _wait_gaps

    unavailable = wait_record(30, 5)
    unavailable["summary"].update(before=dict(tick=30, unavailable="stale"), gap_delta_mm=dict(left=None, right=None))
    other = wait_record(30, 5)
    other["summary"]["before"]["gap_mm"]["left"] = None
    other["summary"]["gap_delta_mm"]["left"] = None
    assert _wait_gaps([unavailable], 0.002) == {35: dict(left=0, right=0)}
    assert _wait_gaps([unavailable, other], 0.002) == {30: dict(left=None, right=0), 35: dict(left=0, right=0)}
    for corrupt in (
        dict(tick=30),
        dict(tick=30, gap_mm=dict(left=True, right=0)),
        dict(tick=30, gap_mm={"left": None}),
    ):
        other["summary"]["before"] = corrupt
        with pytest.raises(ValueError, match="wait"):
            _wait_gaps([other], 0.002)
    for field, value in [("duration_s", True), ("gap_delta_mm", dict(left=False, right=False))]:
        record = wait_record(0, 500)
        record["summary"][field] = value
        with pytest.raises(ValueError, match="wait"):
            _wait_gaps([record], 0.002)


def test_order_clock_matches_each_wait_to_its_exposure_and_motion(tmp_path):
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    turns = [
        dict(feedback=dict(call_results=[dict(tool="set_gripper", result=dict(status="moved", executed_steps=150))])),
        dict(wait_steps=250, feedback=dict(call_results=[dict(tool="finish", result=dict(status="finished"))])),
    ]
    report = dict(steps=400, wait_steps=250, inference_physics=True)
    path = tmp_path / "ledger.json"
    move = dict(tool="set_gripper", env_steps=150, ok=True)
    wait = wait_record(150, 250)
    finish = dict(tool="finish", env_steps=0, ok=True)
    path.write_text(json.dumps([move, wait, finish]))
    assert _observation_ticks(tmp_path, turns, report) == [0, 150]
    for bad in (
        [dict(move, env_steps=250), dict(wait, env_steps=150), finish],
        [move, dict(wait, ok=False), finish],
        [move, dict(wait, kwargs=dict(steps=249)), finish],
        [move, dict(wait, summary=dict(before=dict(tick=0), after=dict(tick=250))), finish],
        [move, wait, wait, finish],
        [wait, move, finish],
        [dict(move, tool="set_lift"), wait, finish],
        [dict(move, env_steps=250), wait, finish],
        [dict(move, ok=False), wait, finish],
        [move, wait, dict(finish, env_steps=1)],
        [move, finish],
    ):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="clock"):
            _observation_ticks(tmp_path, turns, report)


def test_clock_includes_motion_before_exceptions_and_navigation_ledger(tmp_path):
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    def turn(*calls, wait=0, exception=None):
        return dict(wait_steps=wait, feedback=dict(call_results=list(calls), exception=exception))

    report = dict(steps=400, wait_steps=10, inference_physics=True)
    move = dict(tool="move_base", result=dict(status="moved", executed_steps=200))
    lift = dict(tool="set_lift", result=dict(receipt=dict(status="moved", executed_steps=100)))
    nav = dict(tool="navigate", result=dict(receipt=dict(receipt_id="goal-3", status="failed")))
    finish = dict(tool="finish", result=dict(status="finished"))
    turns = [turn(move, lift, wait=10, exception=dict(type="ValueError")), turn(nav), turn(), turn(finish)]
    prefix = [
        wait_record(0, 10),
        dict(tool="move_base", env_steps=200, ok=True),
        dict(tool="set_lift", env_steps=100, ok=True),
        dict(tool="move_pose", env_steps=0, ok=False),
    ]
    entry = dict(index=5, tool="navigate", summary=dict(receipt_id="goal-3"), env_steps=90, ok=True)
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps([*prefix, entry]))
    navigation_steps = []
    assert _observation_ticks(tmp_path, turns, report, navigation_steps=navigation_steps) == [0, 310, 400, 400]
    assert navigation_steps == [90]
    for changed in (dict(steps=399), dict(wait_steps=9)):
        with pytest.raises(ValueError, match="clock"):
            _observation_ticks(tmp_path, turns, dict(report, **changed))
    assert _observation_ticks(tmp_path, turns, dict(report, inference_physics=False)) == [0, 310, 400, 400]
    for changed in (dict(env_steps=True), dict(env_steps=-1), dict(summary=dict(receipt_id="other"))):
        path.write_text(json.dumps([*prefix, dict(entry, **changed)]))
        with pytest.raises(ValueError, match="clock"):
            _observation_ticks(tmp_path, turns, report)
    path.unlink()
    with pytest.raises(ValueError, match="clock"):
        _observation_ticks(tmp_path, turns, report)


@pytest.mark.parametrize("prefix", ["", "r = ", "print("])
def test_terminal_label_does_not_teach_unexecuted_statements(tmp_path, prefix):
    d = tmp_path / "astra" / "0001"
    d.mkdir(parents=True)
    (d / "metadata.json").write_text(json.dumps(dict(model="gpt-6.3-astra", reasoning_effort="medium", returncode=0)))
    call = dict(tool="finish", arguments=dict(status="success"), result=dict(status="finished"))
    done = prefix + 'robo.finish(status="success")' + (")" if prefix == "print(" else "")
    action = 'robo.set_gripper(arm="right",gripper=1)'

    def labels(code):
        (d / "response.txt").write_text(json.dumps(dict(code=code)))
        turn = dict(code=code, actor="astra", feedback=dict(exception=None, call_results=[call]))
        return teacher_labels(tmp_path, [turn], 0)

    for code in (
        done + "\n" + action,
        f"if True:\n    {done}\n    {action}",
        f"{done}; {action}",
        f"for i in range(1):\n    {done}\n{action}",
        f"for i in range(1 + 1):\n    {done}\n{action}",
        f"n = 1 + 1\nfor i in range(n):\n    {done}\n{action}",
        f"meta = {{'n': 2}}\nif meta['n'] > 0:\n    {done}\n{action}",
        f"n = 0\nn = n + 1\nif n:\n    {done}\n{action}",
        f"for i in range([0, 2][1]):\n    {done}\n{action}",
        f"if (3 - 1) == 2:\n    {done}\n{action}",
        f"if reached:\n    {done}\nelse:\n    {done}\n{action}",
        f"for i in range(2):\n    if True:\n        {done}\n{action}",
    ):
        with pytest.raises(ValueError, match="finish"):
            labels(code)
    branched = f"if True:\n    {done}\nelse:\n    {action}"
    assert labels(branched) == {1: branched}
    for conditional in (
        f"if done:\n    {done}\n{action}",
        f"for i in range(n):\n    {done}\n{action}",
        f"n = 1\nn = state['count']\nfor i in range(n):\n    {done}\n{action}",
        f"n = 1\nif status:\n    n = 0\nif n:\n    {done}\n{action}",
        f"i = 2\nfor i in range(3):\n    if i == 2:\n        {done}\n    {action}",
    ):
        assert labels(conditional) == {1: conditional}


def test_horizontal_order_checks_each_close_including_recovery_and_handoff():
    from examples.hei_rebot.training.sensor_orders import _check_horizontal_order

    pose = dict(
        approach="side",
        xyz=[0, 0.03, 0.2],
        pre_xyz=[0, 0.1, 0.2],
        contact_xyz=[0, 0, 0.2],
        quaternion_xyzw=[2**-0.5, 0, 0, 2**-0.5],
    )
    query = dict(tool="propose_grasps", arguments=dict(sku="Coke375"), result=dict(candidates=[pose]))
    close = dict(
        tool="set_gripper",
        arguments=dict(arm="left", gripper=1),
        result=dict(status="moved", close_sample=dict(gap_mm=30.1, approach_axis=[0, -1, 0])),
    )

    def verify(*calls):
        _check_horizontal_order([dict(feedback=dict(call_results=[call])) for call in calls])

    verify(query, close)
    for tool in ("set_gripper", "move_pose", "move_delta"):
        for axis in (None, [0, 0, -1], [0, -0.8660254, -0.5], [0, 0, 0]):
            retry = dict(
                close,
                tool=tool,
                arguments=dict(arm="right", gripper=1),
                result=dict(status="moved", close_sample=dict(gap_mm=30.2, approach_axis=axis)),
            )
            with pytest.raises(ValueError, match="horizontal"):
                verify(query, close, retry)
    for change in (dict(approach="top"), dict(quaternion_xyzw=[1, 0, 0, 0]), dict(pre_xyz=[0, 0.03, 0.27])):
        with pytest.raises(ValueError, match="horizontal"):
            verify(dict(query, result=dict(candidates=[pose | change])), close)
    with pytest.raises(ValueError, match="horizontal"):
        verify(query)
    with pytest.raises(ValueError, match="horizontal"):
        verify(close)


def test_live_cad_receipts_require_the_recorded_orientation_and_contact_geometry(tmp_path):
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    args = dict(sku="Coke375", bottom_xyz=[0.1, 0.2, 0.3], approach="side")
    candidate = dict(
        approach="side",
        contact_xyz=[0.1, 0.2, 0.4],
        xyz=[0.1, 0.23, 0.4],
        pre_xyz=[0.1, 0.30, 0.4],
        width_m=0.059,
        quaternion_xyzw=[2**-0.5, 0, 0, 2**-0.5],
        passed=6,
        total=8,
        nominal_ik_arms=["right"],
        closing_axis=[1, 0, 0],
        tilt_rad=0.0,
        tcp_offset_m=0.03,
    )

    def check(**patch):
        response = dict(status="completed", count=1, candidates=[candidate | patch])
        action = dict(tool="propose_grasps", arguments=args, result=response)
        turn = dict(feedback=dict(call_results=[action]))
        return _observation_ticks(tmp_path, [turn], dict(steps=0))

    assert check() == [0]
    for bad in [
        dict(tilt_rad=0.5),
        dict(pre_xyz=[0.1, 0.32, 0.4]),
        dict(xyz=[0.1, 0.17, 0.4], pre_xyz=[0.1, 0.24, 0.4]),
        dict(xyz=[0.1, 0.23, 0.5], contact_xyz=[0.1, 0.2, 0.5], pre_xyz=[0.1, 0.30, 0.52]),
        dict(xyz=[0.2, 0.23, 0.4], contact_xyz=[0.2, 0.2, 0.4], pre_xyz=[0.2, 0.30, 0.4]),
        dict(quaternion_xyzw=[1, 0, 0, 0]),
        dict(tcp_offset_m=0.04),
        dict(closing_axis=[0, 1, 0]),
        dict(quaternion_xyzw=[0, 0, 1, 0]),
        dict(nominal_ik_arms=["right", "right"]),
        dict(slot_xyz=[0.1, 0.2, 0.3]),
    ]:
        with pytest.raises(ValueError):
            check(**bad)

    # A tilted approach still closes along the same X axis. Both quaternion signs are equivalent.
    import math

    roll = 2 * math.pi / 3
    assert check(
        tilt_rad=math.pi / 6,
        quaternion_xyzw=[-math.sin(roll / 2), 0, 0, -math.cos(roll / 2)],
        xyz=[0.1, 0.2 + 0.03 * math.sin(roll), 0.415],
        pre_xyz=[0.1, 0.2 + 0.1 * math.sin(roll), 0.45],
    ) == [0]


def test_camera_receipt_must_match_the_query_and_available_sensors(tmp_path):
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    wrist = dict(camera="left_wrist", frame_id=2, capture_tick=0, depth_source="none")
    point = dict(
        **wrist,
        pixel_xy=[12, 13],
        camera_xyz=None,
        world_xyz=None,
        uncertainty_mm=None,
        depth_mad_mm=None,
        status="unlocated",
        reason="no_depth",
    )

    def verify(tool, arguments, result):
        cell = dict(feedback=dict(call_results=[dict(tool=tool, arguments=arguments, result=result)]))
        return _observation_ticks(tmp_path, [cell], dict(steps=0))

    args = dict(camera="left_wrist", pixel_xy=[12, 13])
    assert verify("pixel_to_world", args, point) == [0]
    for change in (dict(pixel_xy=[88, 99]), dict(world_xyz=[1, 2, 3]), dict(extra_pose=[1, 2, 3])):
        with pytest.raises(ValueError):
            verify("pixel_to_world", args, point | change)
    query = dict(camera="left_wrist", query="Coke375")
    found = dict(**wrist, query="Coke375", hint_only=True, objects=[], count=0)
    assert verify("find_object", query, found) == [0]
    for change in (dict(query="wrong"), dict(count=1), dict(hint_only=False)):
        with pytest.raises(ValueError):
            verify("find_object", query, found | change)
    capture = dict(
        camera="left_wrist", frame_id=4, width=640, height=480, fov_deg=[50, 45], pixel_xy=[12, 13], rgb=[1, 2, 3]
    )
    assert verify("image", args, capture) == [0]
    for change in (dict(pixel_xy=[10, 11]), dict(rgb=[1, 2, 256]), dict(world_xyz=[1, 2, 3])):
        with pytest.raises(ValueError):
            verify("image", args, capture | change)


def test_intermediate_state_receipt_has_exact_encoder_channels_and_execution_tick(tmp_path):
    from examples.hei_rebot.robot.channels import CHANNELS
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    state = dict(ticks=0, names=list(CHANNELS), measured=[0.0] * 18, target=[0.0] * 18)
    call = dict(tool="state", arguments={}, result=state)
    turn = dict(feedback=dict(exception=None, call_results=[call]))
    assert _observation_ticks(tmp_path, [turn], dict(steps=0)) == [0]
    for changes in (dict(ticks=1), dict(measured=[0] * 17), dict(true_pose=[1, 2, 3])):
        call["result"] = dict(state, **changes)
        with pytest.raises(ValueError, match="state"):
            _observation_ticks(tmp_path, [turn], dict(steps=0))


def test_planogram_in_failed_prefix_must_be_an_unmodified_public_lookup(tmp_path):
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    plan = planogram("Coke375", 4)
    call = dict(tool="get_planogram", arguments={}, result=plan)
    turn = dict(actor="qwen_prefix", feedback=dict(exception=dict(type="ValueError"), call_results=[call]))
    report = dict(steps=0, planogram=plan)
    assert _observation_ticks(tmp_path, [turn], report) == [0]
    for args, result in [({"sku": "Coke375"}, plan), ({}, dict(plan, true_pose=[0, 0, 1]))]:
        call.update(arguments=args, result=result)
        with pytest.raises(ValueError, match="planogram"):
            _observation_ticks(tmp_path, [turn], report)


def test_measurement_clock_preserves_waiting_frames_and_tracks_recaptures(tmp_path):
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    def measurement(tool, frame, tick, **args):
        result = dict(camera="front", frame_id=frame, capture_tick=tick, depth_source="rgbd")
        return dict(tool=tool, arguments=args, result=result)

    point = measurement("pixel_to_world", 1, 0, pixel_xy=[0, 0])
    point["result"].update(
        pixel_xy=[0, 0],
        status="unlocated",
        reason="invalid_depth",
        camera_xyz=None,
        world_xyz=None,
        uncertainty_mm=None,
        depth_mad_mm=None,
    )
    show = dict(
        tool="show",
        arguments=dict(camera="right_wrist"),
        result=dict(camera="right_wrist", box_xyxy=[0, 0, 2, 2], frame_id=3, capture_tick=0),
    )
    move = dict(tool="move_base", result=dict(status="execution_failed", executed_steps=7))
    image = dict(
        tool="image", arguments={}, result=dict(camera="front", frame_id=4, width=2, height=2, fov_deg=[50, 45])
    )
    grasp = measurement("propose_grasps", 4, 17, frame_id=4, box_xyxy=[0, 0, 2, 2])
    grasp["result"].update(status="completed", count=0, candidates=[], reason="insufficient_geometry")
    find = measurement("find_object", 5, 17, query="Coke375")
    find["result"].update(query="Coke375", count=0, objects=[], hint_only=True)
    calls = [point, show, move, image, grasp]
    turns = [
        dict(wait_steps=10, feedback=dict(call_results=calls, exception=dict(type="ValueError"))),
        dict(feedback=dict(call_results=[find])),
    ]
    report = dict(steps=17, wait_steps=10, inference_physics=True)
    (tmp_path / "ledger.json").write_text(
        json.dumps([wait_record(0, 10), dict(tool="move_base", env_steps=7, ok=True)])
    )
    assert _observation_ticks(tmp_path, turns, report) == [0, 17]
    for call, field, bad in (
        (point, "capture_tick", 999),
        (point, "capture_tick", 10),
        (point, "depth_source", "sim_rgbd"),
        (show, "capture_tick", 10),
        (image, "frame_id", 3),
        (grasp, "frame_id", 1),
        (grasp, "capture_tick", 10),
        (find, "frame_id", 4),
        (find, "camera", "left_wrist"),
    ):
        original = call["result"][field]
        call["result"][field] = bad
        with pytest.raises(ValueError, match="camera"):
            _observation_ticks(tmp_path, turns, report)
        call["result"][field] = original
    calls.insert(3, point)
    with pytest.raises(ValueError, match="camera"):
        _observation_ticks(tmp_path, turns, report)


def test_zero_step_navigation_without_receipt_keeps_focus_and_next_navigation_clock(tmp_path):
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    show = dict(tool="show", arguments=dict(frame_id=1), result=dict(camera="front", box_xyxy=[0, 0, 2, 2]))
    nav = dict(tool="navigate", result=dict(receipt_id="success", status="reached"))
    turns = [
        dict(feedback=dict(call_results=[show], exception=dict(type="ValueError"))),
        dict(feedback=dict(call_results=[nav], exception=None)),
    ]
    missing_yaw = dict(tool="navigate", kwargs=dict(x=0, y=0), ok=False, env_steps=0, summary={})
    arrival = dict(tool="navigate", ok=True, env_steps=0, summary=dict(receipt_id="success"))
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps([missing_yaw, arrival]))
    focus = {}
    assert _observation_ticks(tmp_path, turns, dict(steps=0), focus_by_turn=focus) == [0, 0]
    assert focus == {2: (show, None)}
    for invalid in (dict(env_steps=1), dict(env_steps=False), dict(ok=True), dict(summary={"receipt_id": "lost"})):
        path.write_text(json.dumps([missing_yaw | invalid, arrival]))
        with pytest.raises(ValueError, match="clock"):
            _observation_ticks(tmp_path, turns, dict(steps=0))


def test_zero_step_arrival_expires_camera_but_not_catalog_grasps(tmp_path):
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    nav = dict(tool="navigate", result=dict(receipt_id="nav-1", status="reached"))
    entry = dict(tool="navigate", summary=dict(receipt_id="nav-1"), env_steps=0, ok=True)
    (tmp_path / "ledger.json").write_text(json.dumps([entry]))
    cad = dict(
        tool="propose_grasps",
        arguments=dict(sku="Coke375", bottom_xyz=[0.3, 0, 0]),
        result=dict(status="completed", count=0, candidates=[]),
    )
    show = dict(tool="show", arguments=dict(frame_id=1), result=dict(camera="front", box_xyxy=[0, 0, 2, 2]))
    calls = [show, nav, cad]
    turns = [dict(feedback=dict(call_results=calls)), dict(feedback=dict(call_results=[]))]
    focus = {}
    assert _observation_ticks(tmp_path, turns, dict(steps=0), focus_by_turn=focus) == [0, 0]
    assert not focus
    calls[:] = [nav, show]
    with pytest.raises(ValueError, match="camera"):
        _observation_ticks(tmp_path, turns, dict(steps=0))


def test_recaptured_focus_agrees_with_the_returned_pixel_at_the_selected_offset():
    import numpy as np

    from examples.hei_rebot.perception.camera import png
    from examples.hei_rebot.training.sensor_orders import _check_focus, compare_observation

    box = [10, 20, 50, 50]
    call = dict(arguments=dict(box_xyxy=box), result=dict(camera="front", box_xyxy=box))
    sample = dict(width=640, height=480, pixel_xy=[49, 20], rgb=[1, 0, 0])
    pixels = np.zeros((30, 40, 3), dtype="u1")

    def blocks():
        return [dict(type="text", text="")] * 7 + [
            dict(type="text", text="focus"),
            dict(type="image", image=png(pixels)),
        ]

    def request(content):
        return dict(messages=[dict(role="system", content=""), dict(role="user", content=content)], max_tokens=512)

    stale = blocks()
    pixels[0, -1] = sample["rgb"]
    correct = blocks()
    compare_observation(request(stale), request(correct))  # One level is within the cross-render tolerance.
    _check_focus(correct, None, (call, sample))
    for xy in ([50, 20], [49, 50], [9, 20], [49, 19]):
        _check_focus(stale, None, (call, dict(sample, pixel_xy=xy)))
    with pytest.raises(ValueError, match="focus"):
        _check_focus(stale, None, (call, sample))


def test_only_surviving_focus_is_bound_to_the_frame_selected_at_show(tmp_path):
    import numpy as np

    from examples.hei_rebot.perception.camera import png
    from examples.hei_rebot.training.sensor_orders import _check_focus, _observation_ticks

    def show(width):
        return dict(tool="show", arguments={}, result=dict(camera="front", box_xyxy=[0, 0, width, 2]))

    def image(frame_id, width):
        return dict(
            tool="image",
            arguments={},
            result=dict(camera="front", frame_id=frame_id, width=width, height=2, fov_deg=[50, 45]),
        )

    def pending(*calls):
        turns = [
            dict(feedback=dict(call_results=calls, exception=dict(type="ValueError"))),
            dict(feedback=dict(call_results=[])),
        ]
        focus = {}
        _observation_ticks(tmp_path, turns, dict(steps=5), focus_by_turn=focus)
        return focus.get(2)

    move = dict(tool="move_base", result=dict(status="moved", executed_steps=5))
    (tmp_path / "ledger.json").write_text(json.dumps([dict(tool="move_base", env_steps=5, ok=True)]))
    assert pending(show(2), move) is None
    with pytest.raises(ValueError, match="focus"):
        pending(show(2), image(4, 3), show(3), move)
    # An independent capture after show cannot replace its already saved crop.
    crop = pending(show(2), move, image(4, 3), show(3), image(5, 4))
    blocks = [{}] * 7 + [dict(type="text", text="focus"), dict(type="image", image=png(np.zeros((2, 3, 3), "u1")))]
    _check_focus(blocks, None, crop)
    blocks[8]["image"] = png(np.zeros((2, 4, 3), "u1"))
    with pytest.raises(ValueError, match="focus"):
        _check_focus(blocks, None, crop)
    with pytest.raises(ValueError, match="focus"):
        _check_focus(blocks, None, pending(move, image(4, 3), show(4)))


@pytest.mark.parametrize("tool", ["set_gripper", "move_pose", "move_delta"])
def test_close_sample_must_match_its_own_motion_end_and_hand(tmp_path, tool):
    from examples.hei_rebot.restocking.odometry import tracking
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    (tmp_path / "ledger.json").write_text(json.dumps([wait_record(0, 10), dict(tool=tool, env_steps=50, ok=True)]))
    sample = dict(tick=60, gap_mm=29.01, pad_xyz=[0, 0, 0.3])

    start = [] if tool == "set_gripper" else [0.0] * 6
    source = "gripper_encoder_rad" if tool == "set_gripper" else "arm_encoder_rad"
    movement = tracking(source, start + [4.5], start + [-4.5], start + [-1.812812501])
    result = dict(status="moved", executed_steps=50, close_sample=sample, tracking=movement)
    call = dict(tool=tool, arguments=dict(arm="right", gripper=1), result=result)

    def clock(c):
        return _observation_ticks(tmp_path, [dict(wait_steps=10, feedback=dict(call_results=[c]))], dict(steps=60))

    assert clock(call) == [0]
    for corrupt in (dict(sample, tick=50), dict(sample, gap_mm=80), dict(sample, collision=True), None):
        with pytest.raises(ValueError, match="close"):
            clock(dict(call, result=dict(result, close_sample=corrupt)))
    with pytest.raises(ValueError, match="close"):
        clock(dict(call, arguments=dict(arm="right", gripper=-1)))


@pytest.mark.parametrize("tool", ["set_gripper", "move_pose", "move_delta"])
def test_closing_receipt_must_agree_with_travel_before_an_immediate_lift(tmp_path, tool):
    from examples.hei_rebot.restocking.odometry import tracking
    from examples.hei_rebot.training.sensor_orders import _observation_ticks

    ledger = [dict(tool=tool, env_steps=550, ok=True), dict(tool="set_lift", env_steps=50, ok=True)]
    (tmp_path / "ledger.json").write_text(json.dumps(ledger))

    def verify(angle, gap, *, damaged=None):
        channels = [] if tool == "set_gripper" else [0.0] * 6
        source = "gripper_encoder_rad" if tool == "set_gripper" else "arm_encoder_rad"
        record = tracking(source, channels + [4.5], channels + [-4.5], channels + [angle])
        if damaged:
            record.update(damaged)
        end = dict(tick=550, gap_mm=gap, pad_xyz=None)
        close = dict(
            tool=tool,
            arguments=dict(arm="right", gripper=1),
            result=dict(status="moved", tracking=record, executed_steps=550, close_sample=end),
        )
        lift = dict(
            tool="set_lift",
            arguments=dict(height_mm=-20),
            result=dict(
                status="moved", executed_steps=50, tracking=tracking("lift_encoder_mm", [-20.0], [0.0], [-20.0])
            ),
        )
        turn = dict(feedback=dict(call_results=[close, lift]))
        return _observation_ticks(tmp_path, [turn], dict(steps=600))

    # Both sides of the display rounding boundary have the same seven-decimal motion record.
    for angle, gap in [
        (-1.8125, 29.0),
        (-1.812812501, 29.01),
        (-1.812812499, 29.0),
        (1e-9, None),
        (0.0, 0.0),
        (-4.5, 72.0),
    ]:
        assert verify(angle, gap) == [0]
    for bad in (32.0, 29.01, 29.001, None):
        with pytest.raises(ValueError, match="close"):
            verify(-1.8125, bad)
    with pytest.raises(ValueError, match="close"):
        verify(-1.8125, 29.0, damaged={"error": [0.0]})


def test_training_cross_checks_coincident_close_gap_and_pad_only():
    from examples.hei_rebot.restocking.odometry import tracking
    from examples.hei_rebot.robot.channels import CHANNELS, GRIPPER_INDEX
    from examples.hei_rebot.training.sensor_orders import _observations

    def reading(tick):
        q = [0.0] * 18
        q[GRIPPER_INDEX["right"]] = -1.812812501 if tick else -4.5
        return dict(ticks=tick, names=list(CHANNELS), measured=q, target=[0.0] * 18)

    def request(tick):
        robot = reading(tick)
        sensors = dict(arm_fk={"right": dict(pad_xyz=[0.0, 0.0, 0.3])})
        data = dict(robot=robot, prior=[], sensors=sensors)
        blocks = [dict(type="text", text=json.dumps(data))]
        for camera in ("front", "left_wrist", "right_wrist"):
            blocks.extend([dict(type="text", text=camera), dict(type="image")])
        return json.dumps(dict(messages=[dict(role="system"), dict(role="user", content=blocks)]))

    def records(end, *, state=False, **corrupt):
        close = dict(tick=550, gap_mm=29.01, pad_xyz=[0, 0, 0.3])
        close.update(corrupt)
        calls = [
            dict(
                tool="set_gripper",
                arguments=dict(arm="right", gripper=1),
                result=dict(
                    status="moved",
                    executed_steps=550,
                    close_sample=close,
                    tracking=tracking("gripper_encoder_rad", [4.5], [-4.5], [-1.812812501]),
                ),
            )
        ]
        if state:
            calls.append(dict(tool="state", arguments={}, result=reading(550)))
        if end > 550:
            calls.append(
                dict(
                    tool="set_lift",
                    arguments=dict(height_mm=-20),
                    result=dict(
                        status="moved",
                        executed_steps=end - 550,
                        tracking=tracking("lift_encoder_mm", [-20.0], [0.0], [0.0]),
                    ),
                )
            )
        return list(_observations([request(0), request(end)], [dict(feedback=dict(call_results=calls)), {}]))

    assert len(records(550)) == 2
    assert len(records(600, state=True, pad_xyz=[0, 0, 0.2])) == 2
    assert len(records(600, gap_mm=32)) == 2
    for end, kwargs in [(550, dict(gap_mm=29)), (550, dict(pad_xyz=[0, 0, 0.2])), (600, dict(state=True, gap_mm=32))]:
        with pytest.raises(ValueError, match="close"):
            records(end, **kwargs)


def test_map_motion_tracking_uses_the_reported_source_and_rejects_mixed_frames():
    from examples.hei_rebot.restocking.samples import _check_tracking

    cmd = dict(tool="move_base", arguments=dict(dx=0.45, dy=-0.8))
    a, w = [0.45, -0.8, 0.0], [0.4102, -0.6786, -0.00008]
    v = [0.01, -0.02, 0.1]

    def check(**updates):
        t = dict(source="front_rgbd_map", requested=a, measured=v, wheel=w, visual=v, visual_reason=None)
        t.update(updates)
        if "error" not in t:
            t["error"] = None if t["measured"] is None else [round(x - y, 7) for x, y in zip(a, t["measured"])]
        _check_tracking(dict(cmd, result=dict(tracking=t)))

    check()
    # A visual correction is rounded directly and again after adding and subtracting the map origin.
    delta = 0.10000005
    absolute = 1.0 + delta
    visual = [round(delta, 7), -round(delta, 7), 0.1]
    measured = [round(absolute - 1.0, 7), round(1.0 - absolute, 7), 0.1]
    assert visual != measured
    check(visual=visual, measured=measured)
    with pytest.raises(ValueError):
        check(visual=visual, measured=[0.1000002, measured[1], 0.1])
    check(source="wheel_odometry_map", visual=None, visual_reason="no_bidirectional_match", measured=w)
    check(source="unavailable", visual_reason="disputed_depth", visual=None, measured=None)
    for diff in [
        dict(measured=w),
        dict(error=[0] * 3),
        dict(source="wheel_odometry_map", visual=None),
        dict(source="front_rgbd_relocalized", map_pose=[0, 0, 0]),
        dict(source="velocity_integral"),
        dict(truth=True),
    ]:
        with pytest.raises(ValueError):
            check(**diff)
    a[:] = [0.0, 0.0, 1.0]
    cmd.update(arguments=dict(dyaw=1))
    retry = dict(
        source="front_rgbd_relocalized",
        measured=None,
        map_pose=[0.0, 0.0, 1.0],
        wheel_start_frame=w,
        wheel=None,
        visual=None,
        visual_start_body=v,
        local_reason=None,
    )
    check(**retry)
    with pytest.raises(ValueError):
        check(**dict(retry, measured=v))
    a[:] = [0.0, 0.0, 6.3]
    cmd.update(arguments=dict(dyaw=6.3))
    w[2] = 6.31
    check(yaw_cycles_from_wheels=1, measured=[0.01, -0.02, 6.3831853])
    with pytest.raises(ValueError):
        check(yaw_cycles_from_wheels=1)


def test_movement_end_check_distinguishes_lift_request_from_driver_setpoint():
    from examples.hei_rebot.restocking.odometry import tracking
    from examples.hei_rebot.robot.channels import CHANNELS
    from examples.hei_rebot.training.sensor_orders import _observations

    def request(t, angle=0.0, height=0.0):
        measured = [0.0] * 18
        measured[7], measured[-1] = angle, height
        target = [0.0] * 18
        target[7], target[-1] = 0.31, -699.01
        robot = dict(ticks=t, measured=measured, target=target, names=list(CHANNELS))
        blocks = [dict(type="text", text=json.dumps(dict(robot=robot, prior=[])))]
        for cam in ("front", "left_wrist", "right_wrist"):
            blocks.extend([dict(type="text", text=cam), dict(type="image")])
        return json.dumps(dict(messages=[dict(role="system"), dict(role="user", content=blocks)]))

    def run(tool, args, motor, height=-699.0106, angle=0.3):
        c = dict(tool=tool, arguments=args, result=dict(status="moved", tracking=motor, executed_steps=5))
        return list(_observations([request(0), request(5, angle, height)], [dict(feedback=dict(call_results=[c])), {}]))

    lift = tracking("lift_encoder_mm", [-700.0], [0.0], [-699.0106])
    assert len(run("set_lift", dict(height_mm=-700), lift)) == 2
    arm = tracking("arm_encoder_rad", [0.31] + [0.0] * 6, [0.0] * 7, [0.3] + [0.0] * 6)
    assert len(run("move_delta", dict(arm="left"), arm)) == 2
    for bad in (dict(arm, error=[0.0] * 7), dict(arm, source="lift_encoder_mm"), dict(arm, truth=True)):
        with pytest.raises(ValueError):
            run("move_delta", dict(arm="left"), bad)
    with pytest.raises(ValueError):
        run("move_delta", dict(arm="left"), arm, angle=0.29)
    with pytest.raises(ValueError):
        run("move_delta", dict(arm="other"), arm)
    with pytest.raises(ValueError):
        run("set_lift", dict(height_mm=True), lift)
    with pytest.raises(ValueError):
        run("set_lift", dict(height_mm=-700), lift, height=-675)


@pytest.mark.parametrize("state_read", [False, True])
@pytest.mark.parametrize("damage", ["zero_step", "zero_step_nav", "shifted_travel", "rounded_travel"])
def test_lift_tracking_is_bound_to_encoder_samples_even_across_zero_step_failures(state_read, damage):
    from examples.hei_rebot.robot.channels import CHANNELS
    from examples.hei_rebot.training.sensor_orders import _observations

    def reading(tick, height):
        return dict(ticks=tick, names=list(CHANNELS), measured=[0.0] * 17 + [height], target=[0.0] * 17 + [-699.01])

    def request(robot):
        blocks = [dict(type="text", text=json.dumps(dict(robot=robot, prior=[])))]
        for camera in ("front", "left_wrist", "right_wrist"):
            blocks.extend([dict(type="text", text=camera), dict(type="image")])
        return json.dumps(dict(messages=[dict(role="system"), dict(role="user", content=blocks)]))

    travel = dict(source="lift_encoder_mm", requested=[-700.0], measured=[-699.0106], error=[-0.9894])
    lift = dict(
        tool="set_lift",
        arguments=dict(height_mm=-700),
        result=dict(status="moved", tracking=travel, executed_steps=5),
    )
    rejected = dict(
        tool="set_lift",
        arguments=dict(height_mm=-701),
        result=dict(status="execution_failed", reason="invalid_lift_height", executed_steps=0),
    )

    def run(end=-699.0106, *, wait=0, navigation=None):
        calls = [lift, rejected]
        tick = wait + 5
        if navigation is not None:
            calls.append(dict(tool="navigate", result=dict(status="failed", receipt_id="goal-2")))
            tick += navigation
        if state_read:
            calls.insert(0, dict(tool="state", arguments={}, result=reading(wait, 0.0)))
            calls.append(dict(tool="state", arguments={}, result=reading(tick, end)))
        start = reading(0, -100.0 if wait else 0.0)
        turns = [dict(wait_steps=wait, feedback=dict(call_results=calls)), {}]
        steps = [] if navigation is None else [navigation]
        return list(_observations([request(start), request(reading(tick, end))], turns, navigation_steps=steps))

    assert len(run()) == 2
    assert len(run(wait=3)) == 2
    if damage in ("zero_step", "zero_step_nav"):
        assert len(run(-675.0, navigation=1)) == 2
        with pytest.raises(ValueError, match="tracking"):
            run(-675.0, navigation=0 if damage == "zero_step_nav" else None)
    else:
        if damage == "shifted_travel":
            travel.update(requested=[-600.0], measured=[-599.0106])
        else:
            # The error alone is inside the tolerance for two independently rounded deltas.
            travel.update(measured=[-699.0106001], error=[-0.9893999])
        with pytest.raises(ValueError, match="tracking"):
            run(wait=3 if state_read else 0)


def test_dense_grasps_preserve_encoder_precision_across_different_exposures():
    from examples.hei_rebot.agents.protocol import observation_text
    from examples.hei_rebot.restocking.context import EpisodeContext
    from examples.hei_rebot.restocking.samples import STATE_NAMES
    from examples.hei_rebot.training.sensor_orders import _observations

    robot = dict(
        names=list(STATE_NAMES), ticks=77, measured=[0.5343682348439159] * 18, target=[0.5487324091678499] * 18
    )
    query = dict(tool="propose_grasps", result=dict(candidates=[{}, {}]))
    sensors = dict(base_from_start_m_rad=None, gripper_gap_mm={})

    def stored(tick, prior):
        text = observation_text(dict(robot=dict(robot, ticks=tick), prior=prior))
        blocks = [dict(type="text", text=text)]
        for name in ("front", "left_wrist", "right_wrist"):
            blocks.extend([dict(type="text", text=name), dict(type="image")])
        return json.dumps(dict(messages=[dict(role="system"), dict(role="user", content=blocks)]))

    def repeats(samples):
        ctx = EpisodeContext()
        result = []
        for sample in samples:
            record = ctx.observe(["f", "l", "r"], sample, sensors)
            result.append(record["unchanged_observations"])
            ctx.record(dict(code="pass", feedback=dict(call_results=[], exception=None)))
        return result

    ticks = [77, 78, 79]
    requests = [stored(77, []), stored(78, [query, query]), stored(79, [])]
    archive = dict(observation_motors=dict(robot, ticks=78))
    actual = [sample for _, _, _, sample in _observations(requests, [{}, archive, {}])]
    assert repeats(actual) == repeats([dict(robot, ticks=t) for t in ticks]) == [0, 1, 2]
    assert actual[1] == dict(robot, ticks=78)

    # robo.state can be sampled after the wait and before the next observation.
    def from_cell(*values):
        return dict(feedback=dict(call_results=[dict(tool="state", arguments={}, result=v) for v in values]))

    after = dict(robot, ticks=78)
    other = dict(after, measured=[0.0] * 18)
    assert list(_observations(requests, [from_cell(robot, after), archive, {}]))
    assert list(_observations([requests[0]], [from_cell(other)]))
    for calls in (from_cell(other), from_cell(robot, other, after), from_cell(dict(other, ticks=77))):
        with pytest.raises(ValueError, match="same tick"):
            list(_observations(requests, [calls, archive, {}]))

    first = stored(77, [])
    second = stored(77, [query, query])
    matching = dict(observation_motors=robot)
    assert [r[-1] for r in _observations([first, second], [{}, matching])] == [robot, robot]
    for invalid in ({}, archive, dict(observation_motors=dict(robot, hidden=True))):
        with pytest.raises(ValueError, match="encoder"):
            list(_observations([first, second], [{}, invalid]))
    with pytest.raises(ValueError, match="encoder"):
        list(_observations([first], [matching]))
    for prior in (None, ["old command"], [dict(tool="propose_grasps", result="bad")]):
        corrupt = json.loads(second)
        text = corrupt["messages"][1]["content"][0]
        text["text"] = json.dumps(dict(json.loads(text["text"]), prior=prior))
        with pytest.raises(ValueError, match="student history at turn 2"):
            list(_observations([first, json.dumps(corrupt)], [{}, matching]))
    altered = dict(robot, target=[robot["target"][0] + 1e-13, *robot["target"][1:]])
    with pytest.raises(ValueError, match="same tick"):
        list(_observations([first, second], [{}, dict(observation_motors=altered)]))


@pytest.mark.parametrize("prefix", [0, 1])
def test_sensor_replay_admits_only_teacher_with_three_ordered_cameras(tmp_path, prefix):
    import base64
    from io import BytesIO

    from PIL import Image

    from examples.hei_rebot.agents.protocol import observation_text
    from examples.hei_rebot.restocking.context import EpisodeContext
    from examples.hei_rebot.restocking.decision import student_prompt
    from examples.hei_rebot.restocking.odometry import gripper_gap_mm
    from examples.hei_rebot.restocking.samples import STATE_NAMES
    from examples.hei_rebot.training.sensor_orders import verified_sensor_order

    def write(path, data):
        path.write_text(json.dumps(data))

    source, replay = tmp_path / "source", tmp_path / "replay"
    # This synthetic camera/clock fixture has no grasp at all.
    report, rows = accepted("REN2304-00381")
    baseline = deepcopy(report)
    report.update(
        cells=2, source="student" if prefix else None, prefix_cells=prefix, inference_physics=True, wait_steps=400
    )
    code = 'robo.finish(status="success",summary="released")'
    done = dict(tool="finish", arguments=dict(status="success"), result=dict(status="finished"))
    show = dict(
        call=1,
        tool="show",
        arguments=dict(camera="right_wrist", box_xyxy=[0, 0, 1, 2]),
        result=dict(camera="right_wrist", box_xyxy=[0, 0, 1, 2], frame_id=3, capture_tick=0),
    )
    turns = [
        dict(
            actor="qwen_prefix",
            code='robo.show(camera="right_wrist",box_xyxy=[0,0,1,2])',
            feedback=dict(exception=None, call_results=[show]),
        ),
        dict(actor="astra", code=code, feedback=dict(exception=None, call_results=[done])),
    ]
    first = "print(robo.get_planogram())"
    if not prefix:
        turns[0] = dict(
            actor="astra",
            code=first,
            feedback=dict(
                exception=None,
                call_results=[dict(call=1, tool="get_planogram", arguments={}, result=report["planogram"])],
            ),
        )
    turns[0].update(wait_steps=400, model_seconds=0.8001)
    for folder in (source, replay):
        folder.mkdir()
        write(folder / "order_window.json", rows)
        replayed = [dict(code=t["code"], feedback=t["feedback"]) for t in turns]
        write(folder / "turns.json", turns if folder == source else replayed)
    write(source / "report.json", report)
    write(source / "ledger.json", [dict(wait_record(0, 400), elapsed_s=0.01)])
    if prefix:
        write(
            source / "fork.json",
            dict(
                prefix_cells=1,
                prefix="student",
                live_from=2,
                ticks=400,
                verified_controls=["encoders"],
                identical_sensors=True,
                identical_receipt=True,
            ),
        )
    for i, turn in enumerate(turns[prefix:], 1):
        raw = source / "astra" / f"{i:04d}"
        raw.mkdir(parents=True)
        write(raw / "response.txt", dict(code=turn["code"]))
        write(raw / "metadata.json", dict(model="gpt-6.3-astra", reasoning_effort="medium", returncode=0))
    motors = dict(names=list(STATE_NAMES), ticks=0, measured=[0.0] * 18, target=[0.0] * 18)
    data = dict(
        task=report["order"],
        robot=motors,
        prior=[],
        episode_context={},
        depth_sources=dict(front="rgbd", left_wrist="none", right_wrist="none"),
        sensors=dict(
            operation_frame="map",
            body_twist_source="wheel_encoders",
            wheel_sample_tick=0,
            front_pose_source="unavailable",
            base_from_start_m_rad=None,
            navigation=dict(frame="map", pose=None, localization="unavailable"),
            arm_fk=None,
            gripper_gap_mm=gripper_gap_mm(motors),
            cameras={c: dict(width=2, height=2, fov_deg=[60.0, 45.0]) for c in ("front", "left_wrist", "right_wrist")},
        ),
    )
    blocks = [dict(type="text", text=json.dumps(data))]
    for i, camera in enumerate(("front", "left_wrist", "right_wrist")):
        png = BytesIO()
        Image.new("RGB", (2, 2), (i, 0, 0)).save(png, format="PNG")
        blocks.extend(
            [
                dict(type="text", text=camera),
                dict(type="image", image="data:image/png;base64," + base64.b64encode(png.getvalue()).decode()),
            ]
        )
    system = student_prompt(grasps=True, navigation=True, sensor_map=True, sku=report["order"]["sku"])

    def request(items):
        return dict(max_tokens=512, messages=[dict(role="system", content=system), dict(role="user", content=items)])

    context = EpisodeContext()
    images = [item["image"] for item in blocks[2:7:2]]
    data, notes = context.student_observation(data["task"], motors, data["sensors"], [], images, data["depth_sources"])
    blocks[0]["text"] = observation_text(data)
    blocks.extend(notes)
    context.record(turns[0])
    next_motors = dict(motors, ticks=400)
    next_sensors = dict(data["sensors"], wheel_sample_tick=400)
    second, notes = context.student_observation(
        data["task"], next_motors, next_sensors, turns[:1], images, data["depth_sources"]
    )

    def cropped(red):
        png = BytesIO()
        Image.new("RGB", (1, 2), (red, 0, 0)).save(png, format="PNG")
        return dict(type="image", image="data:image/png;base64," + base64.b64encode(png.getvalue()).decode())

    focus = [dict(type="text", text="focus"), cropped(2)]
    final_blocks = [dict(type="text", text=observation_text(second)), *blocks[1:7], *notes]
    if prefix:
        final_blocks[7:7] = focus
    final_request = request(final_blocks)

    def record(items):
        for f in (source, replay):
            (f / "requests.jsonl").write_text(json.dumps(request(items)) + "\n" + json.dumps(final_request) + "\n")

    record(blocks)
    expected = [dict(turn=2, body=final_request, code=code)]
    if not prefix:
        expected.insert(0, dict(turn=1, body=request(blocks), code=first))
    write(replay / "report.json", dict(baseline, cells=2, inference_physics=False, wait_steps=0))
    write(replay / "ledger.json", [])
    with pytest.raises(ValueError, match="clock"):
        verified_sensor_order(source, replay)
    replay_report = dict(
        baseline, controller="saved_cells", model=None, cells=2, inference_physics=False, wait_steps=400
    )
    write(replay / "report.json", replay_report)
    replayed[0]["wait_steps"] = 400
    replayed[1]["wait_steps"] = 0
    write(replay / "turns.json", replayed)
    wait_log = replay / "ledger.json"
    for corrupt in ([], [wait_record(1, 400)], [wait_record(0, 399)]):
        write(wait_log, corrupt)
        with pytest.raises(ValueError, match="clock"):
            verified_sensor_order(source, replay)
    wait_log.unlink()
    with pytest.raises(ValueError, match="clock"):
        verified_sensor_order(source, replay)
    wait_log.hardlink_to(source / "ledger.json")
    with pytest.raises(ValueError, match="clock"):
        verified_sensor_order(source, replay)
    wait_log.unlink()
    write(wait_log, [dict(wait_record(0, 400), elapsed_s=0.04)])
    write(replay / "report.json", dict(replay_report, wait_steps=0))
    with pytest.raises(ValueError, match="clock"):
        verified_sensor_order(source, replay)
    write(replay / "report.json", dict(baseline, cells=2, wait_steps=400))
    assert verified_sensor_order(source, replay) == expected
    write(replay / "turns.json", [dict(replayed[0], wait_steps=399), dict(replayed[1], wait_steps=1)])
    write(wait_log, [wait_record(0, 399), wait_record(399, 1)])
    with pytest.raises(ValueError, match="clock"):
        verified_sensor_order(source, replay)
    write(replay / "turns.json", replayed)
    write(wait_log, [wait_record(0, 400)])
    write(replay / "report.json", dict(replay_report, model={"name": "online"}))
    with pytest.raises(ValueError):
        verified_sensor_order(source, replay)
    write(replay / "report.json", replay_report)
    write(source / "report.json", dict(report, controller="saved_cells", model=None))
    with pytest.raises(ValueError):
        verified_sensor_order(source, replay)
    write(source / "report.json", report)
    assert verified_sensor_order(source, replay) == expected
    # A teacher can recover a neighbor. The replay must see the very same
    # event, and the private collision data must never alter the public label.
    recovered = dict(report["order_score"], neighbors=_recovered_neighbor())
    write(source / "report.json", dict(report, order_score=recovered))
    with pytest.raises(ValueError, match="reproduce"):
        verified_sensor_order(source, replay)
    write(replay / "report.json", dict(replay_report, order_score=recovered))
    assert verified_sensor_order(source, replay) == expected
    write(source / "report.json", report)
    write(replay / "report.json", replay_report)
    # A valid clock alone cannot corroborate what changed during inference.
    for corrupt in ("before", "after", "delta", "duration", "mismatch"):
        broken = wait_record(0, 400)
        summary = broken["summary"]
        if corrupt in ("before", "after"):
            summary[corrupt]["gap_mm"]["right"] = 26.29
            summary["gap_delta_mm"]["right"] = -26.29 if corrupt == "before" else 26.29
        elif corrupt == "delta":
            summary["gap_delta_mm"]["right"] = -26.26
        elif corrupt == "duration":
            summary["duration_s"] = 6.0
        else:
            summary["after"]["gap_mm"]["left"] = 30
            summary["gap_delta_mm"]["left"] = 30
        if corrupt != "mismatch":
            write(source / "ledger.json", [broken])
        write(wait_log, [broken])
        with pytest.raises(ValueError, match="wait|Wait"):
            verified_sensor_order(source, replay)
        write(source / "ledger.json", [wait_record(0, 400)])
        write(wait_log, [wait_record(0, 400)])
    assert verified_sensor_order(source, replay) == expected
    if prefix:
        for replacement in ([], [focus[0], cropped(1)], [focus[0], blocks[6]]):
            final_blocks[7:9] = replacement
            record(blocks)
            with pytest.raises(ValueError, match="focus"):
                verified_sensor_order(source, replay)
            final_blocks[7 : 7 + len(replacement)] = focus
    record([*blocks[:7], *focus, *blocks[7:]])
    with pytest.raises(ValueError, match="focus"):
        verified_sensor_order(source, replay)
    hidden = '{"prior":[{"privileged":true}],' + blocks[0]["text"][1:]
    record([dict(type="text", text=hidden), *blocks[1:]])
    with pytest.raises(ValueError, match="student history"):
        verified_sensor_order(source, replay)
    record(blocks)
    # Keep the total unchanged but move a step across the second observation.
    write(source / "turns.json", [dict(turns[0], wait_steps=399), dict(turns[1], wait_steps=1)])
    with pytest.raises(ValueError, match="clock"):
        verified_sensor_order(source, replay)
    write(source / "turns.json", turns)
    if prefix:
        fork = json.loads((source / "fork.json").read_text())
        write(source / "fork.json", dict(fork, ticks=399))
        with pytest.raises(ValueError, match="clock"):
            verified_sensor_order(source, replay)
        write(source / "fork.json", fork)
    if not prefix:
        student = dict(turns[0], actor="qwen_prefix")
        write(source / "turns.json", [student, turns[1]])
        with pytest.raises(ValueError, match="actor"):
            verified_sensor_order(source, replay)
        write(source / "turns.json", turns)
        write(source / "report.json", dict(report, source="student"))
        with pytest.raises(ValueError, match="prefix"):
            verified_sensor_order(source, replay)
        write(source / "report.json", report)
        write(source / "fork.json", {"prefix": "student"})
        with pytest.raises(ValueError, match="prefix"):
            verified_sensor_order(source, replay)
        (source / "fork.json").unlink()
        first_reply = source / "astra/0001/response.txt"
        first_reply.unlink()
        with pytest.raises(FileNotFoundError):
            verified_sensor_order(source, replay)
        write(first_reply, dict(code=first))
        for start in (dict(prior=["old command"]), dict(robot=dict(motors, ticks=100))):
            record([dict(type="text", text=json.dumps(dict(data, **start))), *blocks[1:]])
            with pytest.raises(ValueError, match="first observation"):
                verified_sensor_order(source, replay)
        record(blocks)
    # Repeated order flags must preserve each order boundary and reject a copied seed.
    from shutil import copytree

    from examples.hei_rebot.training import sensor_orders

    other = copytree(source, tmp_path / "other")
    other_replay = copytree(replay, tmp_path / "other-replay")
    pairs = [(source, replay), (other, other_replay)]
    if prefix:
        with pytest.raises(ValueError, match="full teacher"):
            sensor_orders.verified_full_orders(pairs)
    else:
        with pytest.raises(ValueError, match="Duplicate"):
            sensor_orders.verified_full_orders(pairs)
        sku = report["order"]["sku"]
        separate = dict(report, episode=dict(report["episode"], seed=17), planogram=planogram(sku, 17))
        for folder in (other, other_replay):
            archived = json.loads((folder / "report.json").read_text())
            write(folder / "report.json", dict(archived, episode=separate["episode"], planogram=separate["planogram"]))
        batch = sensor_orders.verified_full_orders(pairs)
        assert list(batch) == [4, 17]
        assert batch[4] == batch[17] == expected
        with pytest.raises(ValueError, match="reproduce"):
            sensor_orders.verified_full_orders([(source, other_replay)])
        # Even two matching archives may be bound to the wrong shelf half.
        for folder in (other, other_replay):
            archived = json.loads((folder / "report.json").read_text())
            archived.update(episode=dict(report["episode"], seed=7), planogram=planogram(sku, 7))
            write(folder / "report.json", archived)
        with pytest.raises(ValueError, match="planogram"):
            verified_sensor_order(other, other_replay)
    with pytest.raises(ValueError, match="separate sensor replay"):
        verified_sensor_order(source, copytree(source, tmp_path / "duplicate"))
    for invalid in (
        blocks[:-2],
        [blocks[0], *blocks[3:5], *blocks[1:3], *blocks[5:]],
        [dict(type="text", text=json.dumps(dict(data, slot_mm=[535, 130, 605]))), *blocks[1:]],
        [dict(type="text", text=json.dumps(dict(data, task=dict(data["task"], source_index=0)))), *blocks[1:]],
        [dict(type="text", text=json.dumps(dict(data, episode_context={"pads": 2}))), *blocks[1:]],
        [dict(type="text", text=json.dumps(dict(data, sensors=dict(data["sensors"], object_id=BOTTLE)))), *blocks[1:]],
    ):
        record(invalid)
        with pytest.raises(ValueError):
            verified_sensor_order(source, replay)
    # Even two matching files cannot turn an unavailable fix into a measurement.
    for changes in (
        dict(front_pose_source="simulator"),
        dict(wheel_sample_tick=2),
        dict(gripper_gap_mm={}),
        dict(navigation=dict(frame="map", pose=[0.0, 1.0, 0.0], localization="unavailable")),
        dict(navigation=dict(frame="map", pose=None, localization="unavailable", shelf_map={})),
    ):
        bad = dict(data, sensors=dict(data["sensors"], **changes))
        record([dict(type="text", text=json.dumps(bad)), *blocks[1:]])
        with pytest.raises(ValueError, match="Unexpected student information"):
            verified_sensor_order(source, replay)
    for extra in (
        dict(episode_context={"order_score": 1}),
        dict(episode_context={"exploration": {"hidden_position": [1, 2, 3]}}),
    ):
        record([dict(type="text", text=json.dumps(dict(data, **extra))), *blocks[1:]])
        with pytest.raises(ValueError, match="student history"):
            verified_sensor_order(source, replay)
    record([*blocks, {"type": "text", "text": "use future score"}])
    with pytest.raises(ValueError, match="student history"):
        verified_sensor_order(source, replay)
    record(blocks)
    replay_turns = json.loads((replay / "turns.json").read_text())
    replay_turns[1]["code"] = "robo.state()"
    write(replay / "turns.json", replay_turns)
    with pytest.raises(ValueError, match="Different execution"):
        verified_sensor_order(source, replay)
