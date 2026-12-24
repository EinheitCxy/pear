"""The policy, rather than a host script, must own each decision."""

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


def motion(name):
    return f'p=robo.tune_segment(segment="{name}")\nif p["status"]=="ready":\n    r=robo.execute_segment(plan_id=p["plan_id"])'


def result(feedback):
    return feedback["call_results"][-1]["result"]


def observe(agent):
    content = agent.request()["messages"][1]["content"]
    assert len([part for part in content if part["type"] == "image"]) == 3
    return json.loads(content[0]["text"])


def test_integrated_public_velocity_matches_motion_even_when_chassis_stops_short(station):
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
    hands = observe(agent)["sensors"]["arm_fk"]
    for side, hand in hands.items():
        centre, rotation = station.pose(side)
        assert hand["pad_xyz"] == pytest.approx(centre, abs=1e-4)
        assert hand["approach_axis"] == pytest.approx(rotation.as_matrix()[:, 2], abs=1e-4)


def test_choice_is_not_predetermined_and_overlap_is_measured(station):
    station.start_decisions()
    agent = Agent(station, privileged=True)
    observe(agent)
    agent.execute(motion("settle"))
    after = observe(agent)
    assert after["robot"]["restock"]["completed"] == ["settle"]
    assert "allowed_next" not in str(after) and "verified" not in str(after)
    assert "code" not in after["prior"][0]
    assert result(agent.execute(motion("base_y")))["executed_steps"] > 0
    # The front right wheel meets the fixture on this route. Executing
    # a segment does not certify the requested alignment.
    assert station.clearance <= 0 and station.fixture_contact_steps > 0 and not station.failure
    assert station.events_log[-1]["reason"] == "base_alignment"
    assert abs(station.measured_base[1] - (station.initial[1] - 0.23)) > 0.001
    assert observe(agent)["robot"]["restock"]["completed"] == ["settle"]
    x = station.measured_base[0]
    assert result(agent.execute(motion("base_x")))["executed_steps"] > 0
    assert station.measured_base[0] < x - 0.30
    aligned = abs(station.measured_base[0] - (station.initial[0] - 0.50)) <= 0.001
    assert observe(agent)["robot"]["restock"]["completed"] == (["settle", "base_x"] if aligned else ["settle"])


def test_named_segment_realigns_after_observed_chassis_drift(station):
    station.start_decisions()
    agent = Agent(station, privileged=True)
    for name in ("settle", "base_x"):
        observe(agent)
        assert result(agent.execute(motion(name)))["executed_steps"] > 0

    # Inject a 12 mm position error after the first successful alignment.
    import mujoco as mj

    aligned_x = station.measured_base[0]
    station.data.joint("base_x").qpos[0] += 0.012
    mj.mj_forward(station.model, station.data)
    before = observe(agent)["robot"]
    assert before["base_xyyaw"][0] == pytest.approx(aligned_x + 0.012, abs=1e-5)
    assert result(agent.execute(motion("base_x")))["executed_steps"] > 0
    after = observe(agent)["robot"]
    assert after["base_xyyaw"][0] == pytest.approx(aligned_x, abs=0.001)
    assert after["restock"]["completed"] == ["settle", "base_x"]
    assert after["restock"]["retries_used"] == {}
    assert [e["stage"] for e in station.events_log] == ["settle", "base_x", "base_x"]
    assert agent.bridge.ledger.env_steps() == station.ticks


def test_revisited_insert_uses_latest_alignment_and_keeps_every_attempt(station):
    from examples.hei_rebot.restocking.motion import STAGES

    station.start_decisions()

    def execute(name, x=0.0):
        plan = station.tune_segment(name, offset_xyz=[x, 0, 0])
        assert plan["status"] == "ready", plan
        assert station.execute_segment(plan["plan_id"])["executed_steps"] > 0

    for name in STAGES[: STAGES.index("insert") + 1]:
        execute(name)
    assert "insert" in station.state()["restock"]["completed"]
    assert station.tune_segment("approach")["status"] == "ready"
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


def test_online_cell_can_chain_and_premature_success_is_scored_separately(station):
    station.start_decisions()
    agent = Agent(station, privileged=True)
    observe(agent)
    feedback = agent.execute(motion("settle") + "\n" + motion("base_x"))
    assert result(feedback)["status"] == "moved"
    assert station.ticks > 150
    state = observe(agent)["robot"]["restock"]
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
def test_release_verdict_is_blind_and_physical_failure_cannot_be_overruled(station, passed, claim, tmp_path):
    from examples.hei_rebot.restocking.online import interact

    station.start_decisions()
    agent = Agent(station, privileged=True)
    station.stage = "done" if passed else "release"
    station.samples.extend([(True, True, True, True, 0.009 if passed else 0.016, 0.08)] * 250)
    station.window_measurements.extend([(0.999, 0.005)] * 250)
    assert station.score() == passed
    state = observe(agent)
    assert state["robot"]["restock"]["final_observation"]
    assert "shelf_verification_failed" not in str(state) and "checks" not in str(state)

    def judge(body):
        assert "shelf_verification_failed" not in str(body) and '"checks"' not in str(body)
        return f'robo.finish(status="{claim}",summary="Bottle released")'

    assert interact(agent, judge, tmp_path) is None
    assert len(agent.history) == 1
    assert station.claim == claim
    assert agent.success == (passed and claim == "success")


def test_vision_port_is_independent_of_qwen_port(station, tmp_path, monkeypatch):
    from examples.hei_rebot import restock

    class Student:
        health = {"model": "test"}

    def inspect(agent, policy, out, **kwargs):
        assert agent.bridge.views.segment_client.endpoint == "http://127.0.0.1:5592/v1/objects"
        agent.execute('robo.finish(status="stuck",summary="no source visible")')

    def policy(out, *, port, **kwargs):
        assert port == 5597
        return Student()

    monkeypatch.setattr(restock, "interact", inspect)
    monkeypatch.setattr(restock, "model_policy", policy)
    report = restock.run(station, tmp_path / "ports", port=5597, segment_port=5592)
    assert report["claim"] == "stuck"


def test_default_qwen_failure_keeps_receipts_without_teacher_or_script(station, tmp_path, monkeypatch):
    from examples.hei_rebot import astra, student
    from examples.hei_rebot.restock import run

    def offline(port, *, record, thinking):
        assert not thinking
        assert port == 5599
        raise ConnectionError("no local model")

    monkeypatch.setattr(student, "QwenStudent", offline)
    monkeypatch.setattr(astra, "Astra", lambda *a, **kw: pytest.fail("unexpected teacher"))
    out = tmp_path / "offline"
    with pytest.raises(ConnectionError, match="no local model"):
        run(station, out)
    report = json.loads((out / "report.json").read_text())
    assert report["controller"] == "qwen" and report["steps"] == 0 and not report["success"]
    assert "no local model" in report["reason"]
    assert json.loads((out / "turns.json").read_text()) == []


def test_explicit_teacher_can_observe_beyond_24_turns(station, tmp_path, monkeypatch):
    from examples.hei_rebot import astra, student
    from examples.hei_rebot.restock import run

    monkeypatch.setattr(student, "QwenStudent", lambda *a: pytest.fail("unexpected student"))

    # Freeze the unchanged images while observing the same state 25 times.
    from functools import lru_cache

    monkeypatch.setattr(station, "rgb", lru_cache(maxsize=3)(station.rgb))

    class Teacher:
        model = "teacher-test"
        remaining = 25

        def __call__(self, body):
            if self.remaining:
                self.remaining -= 1
                return "s=robo.state()"
            return 'robo.finish(status="stuck",summary="Done observing")'

    monkeypatch.setattr(astra, "Astra", lambda out, effort: Teacher())
    out = tmp_path / "teacher"
    report = run(station, out, teacher_data=True)
    assert report["controller"] == "astra_teacher"
    assert report["claim"] == "stuck" and report["cells"] == 26
    assert not report["success"] and not report["steps"]
    assert len((out / "requests.jsonl").read_text().splitlines()) == 26


def test_policy_owns_recovery_and_final_observation(high_bay_model, tmp_path, monkeypatch):
    """Exercise real physics with a controlled sequence of privileged teacher outputs."""
    from examples.hei_rebot import astra
    from examples.hei_rebot.restock import run
    from examples.hei_rebot.restocking import RestockStation
    from examples.hei_rebot.restocking.motion import STAGES

    sim = RestockStation(
        optical_backend="mujoco", model=high_bay_model, upper_z=1.20, registration=0.018, episode_seed=0, slot_y=0.13
    )
    out = tmp_path / "recovery"
    decisions = []

    class Teacher:
        model = "teacher-test"

        def __call__(self, body):
            current = json.loads(body["messages"][1]["content"][0]["text"])
            facts = current["robot"]["restock"]
            assert not any(k in str(current) for k in ("correction_xyz", "allowed_next", "checks", "verified"))
            if facts["final_observation"]:
                assert decisions[-1] == "release"
                assert facts["last_500ms"]["samples"] == 250
                return 'robo.finish(status="success",summary="Observed release")'
            # This fixed test policy has exactly one planned deviation. Surface
            # any earlier divergence instead of replaying the same cell forever.
            assert len(decisions) < len(STAGES) + 1, facts
            name = STAGES[len(facts["completed"])]
            if name == "insert" and decisions[-1] == "insert":
                assert facts["retries_used"] == {"insert": 0}
                assert facts["object_mm"][0] - facts["slot_mm"][0] > 14
                decisions.append("retry")
                # Deliberately choose our own adjustment rather than the exact positional error.
                return motion("insert").replace('segment="insert"', 'segment="insert",offset_xyz=[-0.018,0,0]')
            decisions.append(name)
            return motion(name)

    monkeypatch.setattr(astra, "Astra", lambda out, effort: Teacher())
    report = run(sim, out, teacher_data=True)
    assert report["cells"] == 16 and report["controller"] == "astra_teacher"
    assert report["physical_success"] and report["success"] and report["claim_matches_physics"]
    assert report["corrections"] == {"insert": 1}
    events = json.loads((out / "events.json").read_text())
    insert = [event for event in events if event["stage"] == "insert"]
    assert insert[1]["params"]["offset_xyz"] == [-0.018, 0, 0]
    assert insert[1]["start"] == insert[0]["end"]
    assert insert[0]["reason"] == "misaligned"
    requests = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
    assert len(requests) == 16
    assert requests[0]["messages"][1]["content"][2] != requests[-1]["messages"][1]["content"][2]


def test_recall_can_be_inspected_before_acting(station):
    station.start_decisions()
    agent = Agent(station, privileged=True)
    observe(agent)
    agent.execute('h=robo.recall(segment="insert")')
    row = observe(agent)["prior"][-1]
    assert row["result"] == station.recall("insert")


def test_named_test_lift_still_contains_the_observation_interval(station):
    assert station.tune_segment("test_lift")["status"] == "ready"
    motions = station.pending[1]
    assert motions[-1].channel == "hold" and motions[-1].steps == 250


def test_truncated_output_is_archived_and_cannot_modify_memory(station, tmp_path, monkeypatch):
    from io import BytesIO

    from examples.hei_rebot import student
    from examples.hei_rebot.restock import run

    root = tmp_path / "Qwen3.8-27B-AWQ-INT4"
    root.mkdir()
    group = dict(weights=dict(num_bits=4, type="int"), input_activations=None, output_activations=None)
    quant = dict(quant_method="compressed-tensors", config_groups=dict(group_0=group))
    (root / "config.json").write_text(json.dumps(dict(text_config=dict(dtype="bfloat16"), quantization_config=quant)))
    health = dict(model=str(root), draft=3, thinking=False, status="ok", kv_cache_memory_bytes=3221225472)
    reply = dict(images=3, thinking=False, finish_reason="length", text='{"code":"robo.')
    responses = iter([health, reply])
    monkeypatch.setattr(student, "urlopen", lambda *a, **kw: BytesIO(json.dumps(next(responses)).encode()))
    station.memory.develop = True
    monkeypatch.setattr(station.memory, "finish", lambda success, **kw: {"publish": kw.get("publish", True)})
    out = tmp_path / "truncated"
    with pytest.raises(ValueError, match="length"):
        run(station, out)
    assert not json.loads((out / "memory.json").read_text())["publish"]
    assert json.loads((out / "responses.jsonl").read_text()) == reply
    assert station.ticks == 0


def test_missed_attempts_count_without_stopping_the_model(station):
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

    station.base_goal[:2] = station.slot - [0.50, 0.23]
    station.initialize_base()
    station.retries["insert"] = 1
    motion = transfer(station, "insert", [0.0, 0.0, 0.0], 1.0, "script")
    np.testing.assert_allclose(motion.points[-1], station.base_goal)
    assert not station.ticks and not station.corrections


def test_online_order_is_advice_and_reopening_handles_skipped_approach(station):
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


def test_online_no_remaining_budget_or_total_tick_limit(station):
    station.start_decisions()
    station.ticks = 23900
    agent = Agent(station, privileged=True)
    robot = observe(agent)["robot"]
    assert "turns_left" not in robot and "remaining_steps" not in robot["restock"]
    assert result(agent.execute(motion("settle")))["executed_steps"] == 150
    assert station.ticks == 24050
    assert "remaining_steps" not in station.events_log[-1]


def test_manual_interrupt_while_waiting_saves_completed_motion(station, tmp_path, monkeypatch):
    from examples.hei_rebot import student
    from examples.hei_rebot.restock import run

    class Student:
        health = {"model": "test"}

        def __call__(self, body):
            if station.ticks:
                raise KeyboardInterrupt
            return 'robo.set_gripper(arm="left",gripper=0,steps=15)'

    monkeypatch.setattr(student, "QwenStudent", lambda port, record, thinking: Student())
    out = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        run(station, out)
    report = json.loads((out / "report.json").read_text())
    assert report["steps"] == report["ledger_steps"] == 150
    assert report["cells"] == 1 and report["claim"] is None
    assert not report["success"] and "KeyboardInterrupt" in report["reason"]
    assert len(json.loads((out / "events.json").read_text())) == 1
    assert len(json.loads((out / "turns.json").read_text())) == 1
    assert len((out / "requests.jsonl").read_text().splitlines()) == 2
