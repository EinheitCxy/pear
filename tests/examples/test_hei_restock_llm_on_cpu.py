"""Offline HEI motion replay, independent scoring and online sensor requirements."""

import json

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")

from examples.hei_rebot.agent import Agent


@pytest.fixture(scope="module")
def model():
    from examples.hei_rebot.restocking import RestockStation

    scene = RestockStation(optical_backend="mujoco")
    scene.close()
    return scene.model


@pytest.fixture
def station(model):
    from examples.hei_rebot.restocking import RestockStation

    sim = RestockStation(optical_backend="mujoco", model=model, episode_seed=0, slot_y=0.13)
    yield sim
    sim.close()


def motion(name, *, offset_xyz=None):
    offset = "" if offset_xyz is None else f",offset_xyz={offset_xyz}"
    return (
        f'p=robo.tune_segment(segment="{name}"{offset})\n'
        'if p["status"]=="ready":\n    r=robo.execute_segment(plan_id=p["plan_id"])'
    )


def result(feedback):
    return feedback["call_results"][-1]["result"]


def test_offline_world_velocity_integral_matches_motion_even_when_chassis_stops_short(station):
    station.start_decisions()
    agent = Agent(station)
    start = station.measured_base.copy()
    receipt = result(agent.execute("robo.move_base(dx=0.5,dyaw=0.15)"))
    tracking = receipt["tracking"]
    actual = station.measured_base - start
    assert tracking["measured"] == pytest.approx(actual, abs=1e-5)
    assert tracking["error"] == pytest.approx([0.5, 0, 0.15] - actual, abs=1e-5)
    assert receipt["executed_steps"] == agent.bridge.ledger.env_steps() > 0


def test_student_reports_actual_arm_and_gripper_displacement(station):
    from examples.hei_rebot.robot.arm_fk import arm_fk

    station.start_decisions()
    agent = Agent(station)
    before = np.array(station.state()["measured"][:7])
    grip = result(agent.execute('robo.set_gripper(arm="right",gripper=-1)'))["tracking"]
    opened = np.array(station.state()["measured"][:7])
    assert grip["measured"] == pytest.approx([opened[6] - before[6]], abs=1e-6)
    assert grip["measured"][0] < 0
    reach = result(agent.execute('robo.move_delta(arm="right", dxyz=[0,0,-0.005])'))["tracking"]
    after = station.state()
    actual = np.array(after["measured"][:7]) - opened
    command = np.array(after["target"][:7]) - opened
    assert reach["measured"] == pytest.approx(actual, abs=1e-6)
    assert reach["error"] == pytest.approx(command - actual, abs=1e-6)
    assert not agent.execute("robo.set_lift(height_mm=-12)\nprint(robo.state())")["exception"]
    student = agent.bridge.student
    hands = arm_fk(student.state(), student.snapshot("front").world_from_camera)
    for side, hand in hands.items():
        centre, rotation = station.pose(side)
        assert hand["pad_xyz"] == pytest.approx(centre, abs=1e-4)
        assert hand["approach_axis"] == pytest.approx(rotation.as_matrix()[:, 2], abs=1e-4)


def test_choice_is_not_predetermined_and_overlap_is_measured(station):
    station.start_decisions()
    agent = Agent(station, privileged=True)
    agent.execute(motion("settle"))
    after = station.state()["restock"]
    assert after["completed"] == ["settle"]
    assert "allowed_next" not in str(after) and "verified" not in str(after)
    assert agent.history[-1]["code"] == motion("settle")
    assert result(agent.execute(motion("base_y")))["executed_steps"] > 0
    # The front right wheel meets the fixture on this route. Executing
    # a segment does not certify the requested alignment.
    assert station.clearance <= 0 and station.fixture_contact_steps > 0 and not station.failure
    assert station.events_log[-1]["reason"] == "base_alignment"
    assert abs(station.measured_base[1] - (station.initial[1] - 0.23)) > 0.001
    assert station.state()["restock"]["completed"] == ["settle"]
    x = station.measured_base[0]
    assert result(agent.execute(motion("base_x")))["executed_steps"] > 0
    assert station.measured_base[0] < x - 0.30
    aligned = abs(station.measured_base[0] - (station.initial[0] - station.script_reach_xy[0])) <= 0.001
    assert station.state()["restock"]["completed"] == (["settle", "base_x"] if aligned else ["settle"])


def test_named_segment_realigns_after_observed_chassis_drift(station):
    station.start_decisions()
    agent = Agent(station, privileged=True)
    for name in ("settle", "base_x"):
        assert result(agent.execute(motion(name)))["executed_steps"] > 0

    # Inject a 12 mm position error after the first successful alignment.
    import mujoco as mj

    aligned_x = station.measured_base[0]
    station.data.joint("base_x").qpos[0] += 0.012
    mj.mj_forward(station.model, station.data)
    before = station.state()
    assert before["base_xyyaw"][0] == pytest.approx(aligned_x + 0.012, abs=1e-5)
    assert result(agent.execute(motion("base_x")))["executed_steps"] > 0
    after = station.state()
    assert after["base_xyyaw"][0] == pytest.approx(aligned_x, abs=0.001)
    assert after["restock"]["completed"] == ["settle", "base_x"]
    assert after["restock"]["retries_used"] == {}
    assert [e["stage"] for e in station.events_log] == ["settle", "base_x", "base_x"]
    assert agent.bridge.ledger.env_steps() == station.ticks


@pytest.fixture
def insertion_station(high_bay_model):
    # Isolate retry bookkeeping from the standard shelf obstruction covered
    # by test_standard_bay_intersects_nominal_insert_path.
    from examples.hei_rebot.restocking import RestockStation

    scene = RestockStation(optical_backend="mujoco", model=high_bay_model, upper_z=1.20, episode_seed=0, slot_y=0.13)
    try:
        yield scene
    finally:
        scene.close()


def test_revisited_insert_uses_latest_alignment_and_keeps_every_attempt(insertion_station):
    from examples.hei_rebot.restocking.motion import STAGES

    station = insertion_station
    station.start_decisions()

    def execute(name, x=0.0):
        plan = station.tune_segment(name, offset_xyz=[x, 0, 0])
        assert plan["status"] == "ready", plan
        assert station.execute_segment(plan["plan_id"])["executed_steps"] > 0

    for name in STAGES[: STAGES.index("insert") + 1]:
        execute(name)
        if name == "approach":
            # Repeat the plan while the original pick point is still within reach.
            repeated = station.tune_segment("approach")
            assert repeated["status"] == "ready", repeated
    assert "insert" in station.state()["restock"]["completed"]
    alignment = station.tune_segment("align")
    assert alignment["status"] == "ready", alignment
    # A new endpoint can miss even though the original insertion was valid.
    execute("insert", 0.021)
    missed = station.state()["restock"]
    assert "insert" not in missed["completed"]
    assert missed["last_motion"]["attempts"] == 1
    assert missed["retries_used"] == {"insert": 0}
    execute("insert")
    corrected = station.state()["restock"]
    assert corrected["completed"].count("insert") == 1
    assert corrected["retries_used"] == {"insert": 1}
    assert len([key for key in station.attempts if key.startswith("insert-")]) == 3
    assert "insert" not in station.recorded


def test_offline_cell_can_chain_and_premature_success_is_scored_separately(station):
    station.start_decisions()
    agent = Agent(station, privileged=True)
    feedback = agent.execute(motion("settle") + "\n" + motion("base_x"))
    assert result(feedback)["status"] == "moved"
    assert station.ticks > 150
    state = station.state()["restock"]
    assert "object_mm" in state and "slot_mm" in state
    assert "correction_xyz" not in str(state)
    assert result(agent.execute('robo.finish(status="success",summary="premature")'))["status"] == "finished"
    assert station.claim == "success" and not agent.success


def test_free_motion_uses_driver_limits_and_independent_arms(station):
    station.start_decisions()
    agent = Agent(station, privileged=True)
    opening = result(agent.execute('robo.set_gripper(arm="right",gripper=-1)'))
    assert opening["executed_steps"] > 0 and station.opening == {"left": 0, "right": 1}
    before = station.goals["left"].copy()
    assert station.move_delta("right", dxyz=[0, 0, -0.005])["executed_steps"] > 0
    np.testing.assert_array_equal(before, station.goals["left"])
    assert station.opening["right"] == 1
    assert station.home("right")["executed_steps"] > 0
    start = station.measured_base.copy()
    assert station.move_base(dx=-0.01, dy=0.01, dyaw=0.02)["executed_steps"] > 0
    np.testing.assert_allclose(station.measured_base[:2], start[:2] + [-0.01, 0.01], atol=0.001)
    assert station.measured_base[2] == pytest.approx(start[2] + 0.02, abs=0.002)
    assert station.set_lift(-701)["reason"] == "invalid_lift_height"
    assert station.set_lift(-12)["executed_steps"] > 200
    assert abs(station.height_mm + 12) < 1
    assert station.decisions.completed == [] and not station.corrections


def test_driver_limits_apply_to_named_paths_and_withdrawal(station):
    station.start_decisions()
    for name in ("ready", "test_lift", "release"):
        assert station.tune_segment(name)["status"] == "ready"
        lift = next(m for m in station.pending[1] if m.channel == "lift")
        v = np.diff(lift.points[:, 0], prepend=0.0) / station.dt
        assert np.max(abs(v)) <= 0.028648
        assert v[-1] == pytest.approx(0)
        assert np.max(abs(np.diff(v, prepend=0))) <= 30 * 0.010 / (2 * np.pi) * 0.034 + 1e-9


def test_unsupported_release_and_contact_loss_do_not_end_control(station):
    station.start_decisions()
    assert station.set_gripper("left", -1)["executed_steps"] > 0
    for name in ("insert", "release"):
        p = station.tune_segment(name)
        assert p["status"] == "ready", p
        assert station.execute_segment(p["plan_id"])["executed_steps"] > 0
    assert station.contact_counts[0] >= 6
    assert not station.failure and not station.success
    assert station.set_gripper("left", 1)["executed_steps"] > 0
    assert not station.checks


@pytest.mark.parametrize("passed,claim", [(False, "success"), (True, "stuck"), (True, "success")])
def test_offline_claim_cannot_overrule_physical_release_verdict(station, passed, claim):
    station.start_decisions()
    agent = Agent(station, privileged=True)
    station.stage = "done" if passed else "release"
    station.samples.extend([(True, True, True, True, 0.009 if passed else 0.016, 0.08)] * 250)
    station.window_measurements.extend([(0.999, 0.005)] * 250)
    assert station.score() == passed
    state = station.state()["restock"]
    assert state["final_observation"]
    assert "shelf_verification_failed" not in str(state) and "checks" not in str(state)
    feedback = agent.execute(f'robo.finish(status="{claim}",summary="Bottle released")')
    assert result(feedback)["status"] == "finished"
    assert len(agent.history) == 1
    assert station.claim == claim
    assert agent.success == (passed and claim == "success")


@pytest.mark.parametrize("privileged", [True, False])
def test_uninstrumented_agents_can_replay_but_cannot_query_a_model(station, tmp_path, privileged):
    from examples.hei_rebot.restocking.online import interact

    station.start_decisions()
    agent = Agent(station, privileged=privileged)
    assert not agent.execute("s=robo.state()")["exception"]
    with pytest.raises(ValueError, match="offline"):
        agent.request()
    with pytest.raises(ValueError, match="sensor"):
        interact(agent, lambda body: pytest.fail("unexpected policy call"), tmp_path)
    assert len(agent.history) == 1 and station.ticks == 0
    assert not (tmp_path / "requests.jsonl").exists()


@pytest.mark.parametrize("missing", ["both", "sensor_survey", "navigation_config"])
def test_online_restock_requires_both_sensor_inputs_before_connecting(tmp_path, monkeypatch, missing):
    from examples.hei_rebot import restock

    def unexpected(*args, **kwargs):
        pytest.fail("connected before validating sensor inputs")

    monkeypatch.setattr(restock, "model_policy", unexpected)
    monkeypatch.setattr(restock, "ObjectClient", unexpected)
    inputs = {}
    if missing == "sensor_survey":
        inputs["navigation_config"] = tmp_path / "map.json"
    if missing == "navigation_config":
        inputs["sensor_survey"] = tmp_path / "survey.npz"
    out = tmp_path / "no_sensors"
    with pytest.raises(ValueError, match="sensor-survey|map"):
        restock.run(None, out, **inputs)
    assert not out.exists()


def test_missing_classifier_codec_fails_before_online_episode(tmp_path, monkeypatch):
    import sys
    from unittest.mock import Mock

    from examples.hei_rebot.restock import run

    monkeypatch.setitem(sys.modules, "bson", None)
    out = tmp_path / "no_codec"
    sim = Mock(trajectory_history=None, episode={})
    sim.start_decisions.side_effect = AssertionError("started episode before checking SKU codec")
    with pytest.raises(ImportError, match="pymongo"):
        run(sim, out, sensor_survey="survey", navigation_config="map")
    sim.close.assert_called_once()
    assert not out.exists()


@pytest.mark.parametrize("keyword", ["teacher_data", "teacher_sft"])
def test_removed_teacher_controllers_cannot_open_online_sessions(tmp_path, keyword):
    from examples.hei_rebot.restock import run

    out = tmp_path / "teacher"
    with pytest.raises(TypeError, match=keyword):
        run(None, out, **{keyword: True})
    assert not out.exists()


def test_saved_observation_cells_can_replay_beyond_24_turns(station, tmp_path):
    from examples.hei_rebot.restock import run

    cells = ["s=robo.state()"] * 25 + ['robo.finish(status="stuck",summary="Done observing")']
    out = tmp_path / "observations"
    report = run(station, out, cells=cells, replay_teacher=True)
    assert report["controller"] == "saved_cells" and report["privileged"]
    assert report["claim"] == "stuck" and report["cells"] == 26
    assert not report["success"] and not report["steps"]
    assert [row["code"] for row in json.loads((out / "turns.json").read_text())] == cells
    assert not (out / "requests.jsonl").exists()


def test_saved_retry_recovers_from_misalignment_and_verifies_release(high_bay_model, tmp_path):
    from examples.hei_rebot.restock import run
    from examples.hei_rebot.restocking import RestockStation
    from examples.hei_rebot.restocking.motion import STAGES

    sim = RestockStation(
        optical_backend="mujoco", model=high_bay_model, upper_z=1.20, registration=0.018, episode_seed=0, slot_y=0.13
    )
    # Record the state before the fixed retry and the claim without using it to choose an action.
    retry = motion("insert", offset_xyz=[-0.018, 0, 0])
    cells = [motion(name) for name in STAGES]
    retry_index = STAGES.index("insert") + 1
    cells.insert(retry_index, "s=robo.state()\n" + retry)
    cells.append('s=robo.state()\nrobo.finish(status="success",summary="Observed release")')
    out = tmp_path / "recovery"
    report = run(sim, out, cells=cells, replay_teacher=True)
    assert report["cells"] == 16 and report["controller"] == "saved_cells"
    assert report["privileged"] and not (out / "requests.jsonl").exists()
    assert report["physical_success"] and report["success"] and report["claim_matches_physics"]
    assert report["corrections"] == {"insert": 1}
    assert report["steps"] == report["ledger_steps"]
    events = json.loads((out / "events.json").read_text())
    insert = [event for event in events if event["stage"] == "insert"]
    assert len(insert) == 2
    assert insert[1]["params"]["offset_xyz"] == [-0.018, 0, 0]
    assert insert[1]["start"] == insert[0]["end"]
    assert insert[0]["reason"] == "misaligned" and insert[1]["verified"]
    assert events[-1]["stage"] == "release"
    turns = json.loads((out / "turns.json").read_text())
    assert [turn["code"] for turn in turns] == cells
    assert all(turn["feedback"]["exception"] is None for turn in turns)
    before = turns[retry_index]["feedback"]["call_results"][0]["result"]["restock"]
    assert before["retries_used"] == {"insert": 0}
    assert before["object_mm"][0] - before["slot_mm"][0] > 14
    assert "insert" not in before["completed"]
    final = turns[-1]["feedback"]["call_results"][0]["result"]["restock"]
    assert final["final_observation"] and final["last_500ms"]["samples"] == 250
    assert "insert" in final["completed"]
    with np.load(out / "controls.npz") as data:
        assert data["arm_lift"].shape == (report["steps"], 7)
        assert data["verification"].shape == (250, 6)
        assert data["verification"][:, :4].all()


def test_recall_can_be_inspected_before_acting(station):
    station.start_decisions()
    agent = Agent(station, privileged=True)
    agent.execute('h=robo.recall(segment="insert")')
    assert result(agent.history[-1]["feedback"]) == station.recall("insert")
    assert station.ticks == 0


def test_named_test_lift_still_contains_the_observation_interval(station):
    assert station.tune_segment("test_lift")["status"] == "ready"
    motions = station.pending[1]
    assert motions[-1].channel == "hold" and motions[-1].steps == 250


def test_missed_attempts_count_without_stopping_replay(station):
    station.start_decisions()
    plan = station.tune_segment("settle")
    station.execute_segment(plan["plan_id"])
    for used in range(4):
        plan = station.tune_segment("close")
        assert station.execute_segment(plan["plan_id"])["executed_steps"] > 0
        assert station.state()["restock"]["retries_used"] == {"close": used}
        assert not station.failure


def test_unchanged_transfer_can_be_planned_without_a_displacement(station):
    from examples.hei_rebot.restocking.motion import transfer

    station.base_goal[:2] = station.slot - station.script_reach_xy
    station.initialize_base()
    station.retries["insert"] = 1
    motion = transfer(station, "insert", [0.0, 0.0, 0.0], 1.0, "script")
    np.testing.assert_allclose(motion.points[-1], station.base_goal)
    assert not station.ticks and not station.corrections


def test_replay_can_skip_approach_and_reopen(station):
    station.start_decisions()
    assert station.tune_segment("test_lift")["status"] == "ready"
    assert station.tune_segment("bogus")["status"] == "rejected"
    for name in ("settle", "close"):
        plan = station.tune_segment(name)
        assert plan["status"] == "ready", plan
        assert station.execute_segment(plan["plan_id"])["executed_steps"] > 0
    assert station.events_log[-1]["reason"] == "empty_grip"
    assert station.tune_segment("descend")["status"] == "ready"
    assert station.set_gripper("left", -1)["executed_steps"] > 0
    assert station.decisions.completed == ["settle"]
    after_reopen = station.ticks
    assert station.set_gripper("left", -1)["executed_steps"] > 0
    assert station.ticks > after_reopen
    assert station.corrections == {"close": 0}
    assert station.tune_segment("ready")["status"] == "ready"


def test_offline_decisions_have_no_remaining_budget_or_total_tick_limit(station):
    station.start_decisions()
    station.ticks = 23900
    agent = Agent(station, privileged=True)
    robot = station.state()
    assert "turns_left" not in robot and "remaining_steps" not in robot["restock"]
    assert result(agent.execute(motion("settle")))["executed_steps"] == 150
    assert station.ticks == 24050
    assert "remaining_steps" not in station.events_log[-1]


def test_partial_replay_keeps_completed_motion_without_a_claim(station, tmp_path):
    from examples.hei_rebot.restock import run

    out = tmp_path / "partial"
    code = 'robo.set_gripper(arm="left",gripper=0,steps=15)'
    report = run(station, out, cells=[code])
    assert report["steps"] == report["ledger_steps"] == 150
    assert report["cells"] == 1 and report["claim"] is None
    assert not report["success"]
    assert len(json.loads((out / "events.json").read_text())) == 1
    assert json.loads((out / "turns.json").read_text())[0]["code"] == code
    assert not (out / "requests.jsonl").exists()
