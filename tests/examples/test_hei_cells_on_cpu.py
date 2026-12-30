"""Restricted code cells run without a simulator or model."""

import pytest

from examples.hei_rebot.cells import Cells


def test_unpacking_error_explains_how_to_split_assignments_before_motion():
    calls = []
    code = "fx, fy = 0.0721, -0.9974\nrobo.move(dx=fx)"
    with pytest.raises(ValueError, match="one name per statement"):
        Cells(("move",)).execute(code, lambda name, args: calls.append(args))
    assert not calls


def test_observation_fields_are_not_implicit_globals_or_dot_access():
    calls = []
    cells = Cells(("get_planogram",))
    code = "print(robo.get_planogram())\nprint(sensors.navigation.pose)"
    with pytest.raises(ValueError, match="Line 2.*input JSON.*not Python variables"):
        cells.execute(code, lambda name, args: calls.append(name))
    assert not calls
    with pytest.raises(ValueError, match="Undefined name 'sensors'.*assigned"):
        cells.execute('print(sensors["navigation"])', None)
    cells.execute('sensors = {"camera": "front"}\nprint(sensors["camera"])', None)
    assert cells.stdout == "front\n"


def test_persistent_observations_and_control_flow():
    calls = []

    def dispatch(name, args):
        calls.append((name, args))
        return {"robot": {"xyz": [1, 2, 3]}, "status": "ok"}

    cells = Cells(("sense", "move"))
    cells.execute("result = robo.sense()", dispatch)
    cells.execute(
        """x = result["robot"]["xyz"][0]
for i in range(3):
    if i < 2:
        robo.move(delta=[-x / 2, i * 2, x + i])
    else:
        robo.move(delta=[0, 0, x - i], options={"wait": True})
""",
        dispatch,
    )
    assert calls == [
        ("sense", {}),
        ("move", {"delta": [-0.5, 0, 1]}),
        ("move", {"delta": [-0.5, 2, 2]}),
        ("move", {"delta": [0, 0, -1], "options": {"wait": True}}),
    ]


@pytest.mark.parametrize("result", [None, {"status": "execution_failed"}])
def test_failure_or_finish_stops_nested_execution(result):
    calls = []
    Cells(("move",)).execute(
        "for i in range(3):\n    if i == 0:\n        r = robo.move()\nrobo.move()",
        lambda name, args: calls.append(name) or result,
    )
    assert calls == ["move"]


def test_failed_reassignment_replaces_prior_success_before_stopping_nested_cell():
    cells = Cells(("move",))
    calls = []

    def dispatch(name, args):
        calls.append(args["height"])
        return {"status": "moved" if args["height"] >= -700 else "execution_failed"}

    cells.execute("r = robo.move(height=-100)", dispatch)
    cells.execute("if True:\n    r = robo.move(height=-701)\nrobo.move(height=-300)", dispatch)
    cells.execute('if r["status"] == "moved":\n    robo.move(height=-400)\nprint(r["status"])', dispatch)
    assert calls == [-100, -701]
    assert cells.stdout == "execution_failed\n"


def test_print_obeys_loop_and_failed_call_semantics():
    calls = []
    session = Cells(("sense",))

    def dispatch(name, args):
        calls.append(args)
        return {"status": "execution_failed" if args["i"] else "ok"}

    session.execute("for i in range(3):\n    print(robo.sense(i=i))", dispatch)
    assert calls == [{"i": 0}, {"i": 1}]
    assert session.stdout == "{'status': 'ok'}\n{'status': 'execution_failed'}\n"


def test_print_measurements_does_not_prevent_the_next_proposal():
    session = Cells(("propose_grasps",))
    calls = []
    session.execute(
        "bottom_est = [0.02208, -0.55462, 0.21892 - 0.2105]\n"
        'print("bottom estimate:", bottom_est)\n'
        'result = robo.propose_grasps(sku="Coke375", bottom_xyz=bottom_est, approach="side", top_k=3)\n'
        'print("items", result["count"], "z", bottom_est[2])',
        lambda name, kwargs: calls.append((name, kwargs)) or {"count": 1},
    )
    assert len(calls) == 1 and calls[0][0] == "propose_grasps"
    xyz = calls[0][1]["bottom_xyz"]
    assert xyz == pytest.approx([0.02208, -0.55462, 0.00842])
    assert session.stdout == f"bottom estimate: {xyz}\nitems 1 z {xyz[2]}\n"
    with pytest.raises(ValueError, match="output too large"):
        session.execute('x="' + "x" * 2100 + '"\nprint(x,x)', None)


def test_direct_receipts_dont_consume_the_calculation_budget():
    session = Cells(("sense",))
    session.execute('for i in range(3):\n    print(robo.sense())\nprint("delta", 7)', lambda *_: {"v": "x" * 1500})
    assert session.stdout.count("x") == 4500 and session.stdout.endswith("delta 7\n")
    with pytest.raises(ValueError, match="output too large"):
        session.execute('x="' + "x" * 2050 + '"\nprint(x)\nprint(x)', None)


def test_mixed_print_of_one_detection_does_not_turn_a_query_into_a_label():
    from examples.hei_rebot.ari.dispatch import execute_cell
    from examples.hei_rebot.restocking.decision import Decisions

    code = (
        'f = robo.find_object(query="Coke375")\nprint(f["objects"])\n'
        'print("first", f["objects"][0], "pixel", f["objects"][0]["pixel_xy"])'
    )
    raw = dict(hint_only=True, objects=[dict(sku="Coke375", pixel_xy=[30, 70])])
    feedback = execute_cell(Cells(("find_object",)), code, lambda *_: raw, stop_on_finish=True, archive_calls=True)
    prior = Decisions.prior([dict(code=code, feedback=feedback)])
    text = prior[0]["printed"]
    assert "sku" not in text and "Coke375" not in text and "pixel [30, 70]" in text
    assert "Coke375" in feedback["stdout"]


def test_omitted_grasp_candidates_are_left_as_omission_markers():
    import json

    from examples.hei_rebot.agents.protocol import observation_text

    omitted = {"_omitted": True, "count": 2}
    calls = [
        dict(tool="propose_grasps", result={"candidates": value})
        for value in (omitted, [dict(xyz=[0.000000123, 0, 0])] * 2)
    ]
    assert json.loads(observation_text(dict(prior=calls)))["prior"] == calls


def test_mixed_call_keeps_computed_stdout_without_repeating_raw_receipts():
    from examples.hei_rebot.ari.dispatch import execute_cell
    from examples.hei_rebot.restocking.decision import Decisions

    data = {
        "state": {"measured": [100]},
        "find_object": {"hint_only": True, "objects": [{"sku": "Coke375", "pixel_xy": [30, 70]}]},
    }
    code = (
        "s = robo.state()\nprint(s)\n"
        'print("remaining", 200 - s["measured"][0])\n'
        'r = robo.find_object(query="Coke375")\nprint(r)\n'
        'print("pixel", r["objects"][0]["pixel_xy"])'
    )
    feedback = execute_cell(
        Cells(tuple(data)), code, lambda name, _: data[name], stop_on_finish=True, archive_calls=True
    )
    assert feedback["exception"] is None
    assert "Coke375" in feedback["stdout"]
    prior = Decisions.prior([dict(code=code, feedback=feedback)])
    assert prior[:-1] == [dict(printed="remaining 100\npixel [30, 70]\n")]
    assert prior[-1]["tool"] == "find_object"
    assert prior[-1]["result"]["objects"] == [{"pixel_xy": [30, 70]}]
    assert "sku" in feedback["call_results"][-1]["result"]["objects"][0]


def test_mixed_print_budget_excludes_long_tool_echo_and_preserves_exception():
    from examples.hei_rebot.ari.dispatch import execute_cell
    from examples.hei_rebot.restocking.decision import Decisions

    code = 'print(robo.state())\nprint("delta", 20 - 5)\nprint("' + "x" * 600 + '")\nprint(missing)'
    feedback = execute_cell(
        Cells(("state",)), code, lambda *_: {"names": ["motor"] * 70}, stop_on_finish=True, archive_calls=True
    )
    assert "Undefined name" in feedback["exception"]["message"]
    prior = Decisions.prior([dict(code=code, feedback=feedback)])
    assert prior[0] == dict(printed="delta 15\n[output truncated]\n")
    assert "Undefined name" in prior[1]["exception"]


def test_print_budget_does_not_turn_a_partial_number_into_a_false_measurement():
    from examples.hei_rebot.restocking.decision import Decisions

    lines = [f"x_mm {i} {123.456789 + i}\n" for i in range(32)]
    feedback = dict(stdout="".join(lines), call_results=[])
    (entry,) = Decisions.prior([dict(feedback=feedback)])
    text = entry["printed"]
    assert len(text) <= 512 and text.endswith("[output truncated]\n")
    complete = text.splitlines(keepends=True)[:-1]
    assert complete and complete == lines[: len(complete)]


@pytest.mark.parametrize("hint", [True, False])
def test_dropping_a_structured_receipt_does_not_also_discard_a_printed_measurement(hint):
    from examples.hei_rebot.ari.dispatch import execute_cell
    from examples.hei_rebot.restocking.decision import Decisions

    measurement = dict(world_xyz=[0.123456789, 0, 0.317], pixel_xy=[120, 78])
    tool = "find_object" if hint else "pixel_to_world"
    data = {
        tool: dict(hint_only=True, objects=[dict(measurement, sku="Coke375")]) if hint else measurement,
        "propose_grasps": dict(candidates=[dict(geometry="x" * 500)] * 3),
    }
    code = f"print(robo.{tool}())\nfor i in range(28):\n    robo.propose_grasps()\nprint(missing)"
    feedback = execute_cell(
        Cells(tuple(data)), code, lambda name, _: data[name], stop_on_finish=True, archive_calls=True
    )
    assert "Undefined name" in feedback["exception"]["message"]
    prior = Decisions.prior([dict(code=code, feedback=feedback)])
    assert any(r.get("omitted_call_results") for r in prior)
    assert all(r.get("tool") != tool for r in prior)
    expected = dict(hint_only=True, objects=[measurement]) if hint else measurement
    assert prior[0] == dict(printed=f"{expected}\n")
    assert prior[-2]["tool"] == "propose_grasps" and "Undefined name" in prior[-1]["exception"]
    assert feedback["stdout"] == f"{data[tool]}\n"


def test_printing_a_saved_grasp_preserves_exact_geometry_within_the_display_budget():
    import json

    from examples.hei_rebot.restocking.decision import Decisions

    values = [0.10839795092896573, 0.8592146904205034, 0.49606783280595873, 0.06258358614844223]
    g = dict(
        approach="side",
        contact_xyz=values[:3],
        width_m=0.057,
        xyz=values[:3],
        pre_xyz=values[:3],
        quaternion_xyzw=values,
        passed=27,
        total=27,
        nominal_ik_arms=["right"],
        closing_axis=[-0.9686663579584041, 0.24836563159906191, 0.0],
        tilt_rad=0.5235987755982988,
        tcp_offset_m=0.043,
    )
    stdout = f"{g}\n"
    assert len(stdout) > 512
    old = dict(tool="propose_grasps", result=dict(candidates=[g]))
    history = [dict(feedback=dict(call_results=[old])), dict(feedback=dict(stdout=stdout, call_results=[]))]
    (entry,) = Decisions.prior(history)
    assert len(entry["printed"]) <= 512
    assert json.loads(entry["printed"]) == g
    assert history[-1]["feedback"]["stdout"] == stdout


def test_printing_an_earlier_visual_candidate_keeps_pixel_without_turning_query_into_an_identity():
    from examples.hei_rebot.ari.dispatch import execute_cell
    from examples.hei_rebot.restocking.decision import Decisions

    cells = Cells(("find_object",))
    data = dict(hint_only=True, objects=[dict(sku="Coke375", pixel_xy=[30, 70])])
    history = []
    for code in (
        'f = robo.find_object(query="Coke375")',
        'print("old", f["objects"][0], "pixel", f["objects"][0]["pixel_xy"])',
    ):
        feedback = execute_cell(cells, code, lambda *_: data, stop_on_finish=True, archive_calls=True)
        assert feedback["exception"] is None
        history.append(dict(code=code, feedback=feedback))
    assert "sku" in history[-1]["feedback"]["stdout"]
    text = Decisions.prior(history)[0]["printed"]
    assert "sku" not in text
    assert "pixel [30, 70]" in text and "'pixel_xy': [30, 70]" in text


def test_labelled_tool_echo_does_not_restore_sku_hints_or_hide_selected_pixel():
    from examples.hei_rebot.ari.dispatch import execute_cell
    from examples.hei_rebot.restocking.decision import Decisions

    code = 'f = robo.find_object(query="Coke375")\nprint("found", f, "pixel", f["objects"][0]["pixel_xy"])'
    raw = dict(hint_only=True, objects=[dict(sku="Coke375", pixel_xy=[30, 70])])
    feedback = execute_cell(Cells(("find_object",)), code, lambda *_: raw, stop_on_finish=True, archive_calls=True)
    assert feedback["exception"] is None
    prior = Decisions.prior([dict(code=code, feedback=feedback)])
    assert "sku" not in prior[0]["printed"]
    assert "pixel [30, 70]" in prior[0]["printed"]


@pytest.mark.parametrize("status", ["moved", "execution_failed"])
def test_literal_after_motion_is_only_stdout_and_never_runs_on_failure(status):
    calls = []
    session = Cells(("move_pose",))
    session.execute(
        'g = {"pre_xyz": [0.01, -0.65, 0.35]}\n'
        'robo.move_pose(arm="right", xyz=g["pre_xyz"])\n'
        'print("moved to pre-grasp")',
        lambda name, args: calls.append((name, args)) or {"status": status},
    )
    assert calls == [("move_pose", {"arm": "right", "xyz": [0.01, -0.65, 0.35]})]
    assert session.stdout == ("moved to pre-grasp\n" if status == "moved" else "")


@pytest.mark.parametrize(
    "tail",
    [
        "import os",
        "if False:\n    robo.other()",
        "robo.move(1)",
        "robo.move(**a)",
        "robo.move(x=1,x=2)",
        "robo.move(x=[1e999])",
        "robo.move(x=b'abc')",
        "robo.move(x=(1,2))",
        "robo.move(x={1: 2})",
        "robo.move(x=robo.move())",
        "print(robo.other())",
        "print(robo.move(1))",
        "print(robo.move(), file=out)",
        "print(robo.move(), robo.move())",
        'print("a",robo.move())',
        "print(b'bytes')",
        "print(open('file'))",
        "print(print(robo.move()))",
        "print(x.__class__)",
        "print(x, file=out)",
        "print(robo.move()['status'])",
        "v = print(robo.move())",
        "for i in range(32):\n    print(robo.move())",
        "x = robo.__class__",
        "robo = 2",
        "x = 2 ** 1000000",
        "while True: pass",
        "for i in range(33):\n    robo.move()",
        "for i in range(6):\n    for j in range(6):\n        robo.move()",
        "x = " + "-" * 200 + "1",
        "x = [" + "0," * 600 + "]",
        "x =",
    ],
)
def test_validate_whole_cell_before_motion(tail):
    calls = []
    with pytest.raises(ValueError):
        Cells(("move",)).execute("robo.move()\n" + tail, lambda *args: calls.append(args))
    assert not calls


@pytest.mark.parametrize(
    "source",
    [
        "x = 1/0",
        "x = 1e300 * 1e300",
        "x = 'a' * 999999",
        "x = missing",
        "x = [1][5]",
        "x = [0]\nfor i in range(32):\n    x = [x, x]",
    ],
)
def test_invalid_runtime_data(source):
    with pytest.raises(ValueError):
        Cells(()).execute(source, None)


def test_exact_call_limit_and_instruction_limit():
    calls = []
    session = Cells(("move",))
    session.execute("for i in range(32):\n    robo.move(x=i)", lambda _, args: calls.append(args["x"]) or {})
    assert calls == list(range(32))
    with pytest.raises(ValueError, match="instructions"):
        session.execute(
            "robo.move(x=42)\nfor i in range(32):\n    for j in range(32):\n        x = i + j + 1",
            lambda _, args: calls.append(args["x"]) or {},
        )
    assert len(calls) == 32


@pytest.mark.parametrize("bad", [{"v": float("nan")}, {"v": "x" * 5000}, [1]])
def test_bad_result_stops_before_next_call(bad):
    calls = []
    with pytest.raises(ValueError):
        Cells(("sense", "move")).execute("x = robo.sense()\nrobo.move()", lambda name, _: calls.append(name) or bad)
    assert calls == ["sense"]


def test_long_order_keeps_early_grasp_and_individual_rgbd_samples():
    session = Cells(("pixel_to_world",))
    session.execute("g = {'xyz': [0.12, -0.4, 0.29]}", None)
    for i in range(64):
        session.execute(
            f"point_{i} = robo.pixel_to_world()",
            lambda *_, index=i: dict(
                camera="front",
                frame_id=index,
                capture_tick=index,
                depth_source="rgbd",
                pixel_xy=[12, 20],
                world_xyz=[0.1, 0.2, 0.3],
                status="completed",
            ),
        )
    session.execute("print(g['xyz'], point_0['frame_id'], point_63['frame_id'])", None)
    assert session.stdout == "[0.12, -0.4, 0.29] 0 63\n"


def test_session_storage_reclaims_replacements_and_fails_atomically():
    session = Cells(("read",))
    for _ in range(64):
        session.execute("x = robo.read()", lambda *_: {"answer": "a" * 4050})
    with pytest.raises(ValueError, match="too large"):
        session.execute("x = robo.read()", lambda *_: {"answer": "a" * 4096})
    session.execute("print(x['answer'][0])", None)
    assert session.stdout == "a\n"
    with pytest.raises(ValueError, match="Episode variable storage"):
        for i in range(64):
            session.execute(f"v{i} = x", None)
    session.execute("x = 0\nnew = v0\nprint(x, new['answer'][0])", None)
    assert session.stdout == "0 a\n"
