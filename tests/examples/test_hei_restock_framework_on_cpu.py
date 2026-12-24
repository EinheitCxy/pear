"""Exercise the online Agent, cells, receipts and ledger without creating a simulator."""

import json
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pyrualean")
pytest.importorskip("rpent")
pytest.importorskip("hei_robot_mujoco_physics_scene")

from examples.hei_rebot.agent import Agent
from examples.hei_rebot.restock_memory import RestockMemory
from examples.hei_rebot.restocking import RestockStation, station
from examples.hei_rebot.restocking.online import interact
from examples.hei_rebot.sim import STATE_NAMES


class RecordedInputs(RestockStation):
    """Supply fixed measurements and an ideal actuator endpoint at the environment boundary."""

    tabletop = False
    mobile = True
    task = "Restock Coke375"
    sku = "Coke375"
    episode = {"seed": 42, "sku": sku}
    trajectory_history = None
    source_index = 0
    dt = 0.002
    ticks = plan_number = pad_count = right_pad_count = overlap_steps = fixture_contact_steps = other_pad_steps = 0
    slot_z = 0.60525
    supported = in_carton = False
    failure = claim = pending = decisions = None

    def __init__(self):
        self.sim = self
        self.slot = np.array([0.535, 0.13])
        self.initial = np.array([0.022, -0.556, 0.11425])
        self.obj, self.objects = 0, {0: "Coke375"}
        self.data = SimpleNamespace(
            xpos=self.initial[None],
            xmat=np.eye(3).reshape(1, 9),
            joint=lambda _: SimpleNamespace(qvel=np.zeros(6)),
        )
        self.base_goal, self.base_velocity = np.zeros(3), np.zeros(3)
        self.base_controls, self.base_forces = [], []
        self.wheel_trace, self.bus = [], None
        self.opening, self.arm_velocity = {"left": 0, "right": 0}, {}
        self.events_log, self.timeline = [], []
        self.demos, self.retries, self.corrections, self.checks = {}, {}, {}, {}
        self.samples = deque(maxlen=250)
        self.memory = RestockMemory(None, context={"task": "offline"}, initial="carton")

    def state(self):
        arms = {side: {"xyz": [0, 0, 0]} for side in self.opening}
        return dict(
            arms=arms,
            names=list(STATE_NAMES),
            measured=[0] * len(STATE_NAMES),
            target=[0] * len(STATE_NAMES),
            ticks=self.ticks,
            base_xyyaw=self.base_goal.tolist(),
            restock=self.decisions.observation(self),
        )

    def rgb(self, camera):
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def _measured_opening(self, arm):
        return self.opening[arm] * 0.036

    def _apply_pose(self):
        pass

    @property
    def measured_base(self):
        return self.base_goal

    @property
    def measured_height_mm(self):
        return self.height_mm


@pytest.fixture
def new_station(monkeypatch):
    def deliver(sim, motion):
        if motion.channel == "base":
            sim.base_goal[:] = motion.points[-1]
        sim.opening[motion.arm] = motion.opening
        sim.base_controls.extend([[0.1, 0, 0.3]] * motion.steps)
        sim.base_forces.extend([[4, 5, 6]] * motion.steps)
        sim.ticks += motion.steps

    monkeypatch.setattr(station, "run_motion", deliver)
    return RecordedInputs


@pytest.fixture
def agent(new_station):
    sim = new_station()
    sim.start_decisions()
    return Agent(sim, privileged=True)


def test_raw_base_and_arms_can_share_one_cell_without_phase_inference(agent):
    feedback = agent.execute(
        "robo.move_base(dx=-0.62,dy=0.01,dyaw=1.8)\n"
        'robo.set_gripper(arm="right",gripper=-1)\n'
        'robo.set_gripper(arm="left",gripper=-1)'
    )
    assert not feedback["exception"], feedback
    assert [call["result"]["status"] for call in feedback["call_results"]] == ["moved"] * 3
    assert agent.sim.base_goal.tolist() == pytest.approx([-0.62, 0.01, 1.8])
    state = agent.sim.state()["restock"]
    assert state["completed"] == []
    assert state["right_opening_mm"] == state["opening_mm"] == 36
    assert agent.bridge.ledger.env_steps() == agent.sim.ticks > 0


def test_base_and_lift_verify_tracking_and_replan_from_measurements(agent, monkeypatch):
    sim = agent.sim
    measured = np.array([-0.4, 0, 0])
    monkeypatch.setattr(RecordedInputs, "measured_base", property(lambda self: measured))
    monkeypatch.setattr(RecordedInputs, "measured_height_mm", property(lambda self: -450.0))
    sim.height_mm = -480
    assert sim._verify("ready") == "height"
    planned = sim.tune_segment("base_x")
    assert sim.execute_segment(planned["plan_id"])["status"] == "moved"
    assert sim.events_log[-1]["reason"] == "base_alignment"
    np.testing.assert_array_equal(sim.base_goal, measured)
    measured[0] -= 0.02
    targets = []

    def record(sim, motion):
        targets.append(motion.points[-1])
        sim.ticks += motion.steps

    monkeypatch.setattr(station, "run_motion", record)
    sim.move_base(dx=0.01)
    np.testing.assert_allclose(targets[0], [-0.41, 0, 0])


@pytest.mark.parametrize("steps", [0, 4])
def test_failed_motion_preserves_actual_steps_and_stops_cell(agent, monkeypatch, steps):
    def fail(sim, motion):
        sim.ticks += steps
        raise ValueError("driver_fault")

    monkeypatch.setattr(station, "run_motion", fail)
    feedback = agent.execute(
        'p=robo.tune_segment(segment="settle")\n'
        'r=robo.execute_segment(plan_id=p["plan_id"])\n'
        'robo.finish(status="success",summary="unreachable")'
    )
    result = feedback["call_results"][-1]["result"]
    assert result["status"] == "execution_failed"
    assert result["reason"] == agent.sim.failure == "driver_fault"
    assert result["executed_steps"] == agent.bridge.ledger.env_steps() == steps
    assert result["receipt_id"] == agent.sim.events_log[-1]["receipt_id"]
    assert agent.sim.claim is None


@pytest.mark.parametrize("teacher", [False, True])
def test_recall_miss_is_data_and_only_explicit_calls_move(new_station, teacher):
    sim = new_station()
    sim.start_decisions()
    agent = Agent(sim, privileged=teacher)
    assert sim.recall("insert") is None
    feedback = agent.execute(
        'h=robo.recall(segment="insert")\nif h is None:\n    robo.set_gripper(arm="left",gripper=-1)'
    )
    assert not feedback["exception"]
    assert agent.cells._locals["h"] is None
    assert feedback["call_results"][0]["result"] is None
    assert len(sim.events_log) == 1
    obs = json.loads(agent.request()["messages"][1]["content"][0]["text"])
    assert [c["tool"] for c in obs["prior"]] == ["recall", "set_gripper"]
    assert obs["prior"][0]["result"] is None
    assert obs["prior"][1]["result"]["receipt_id"] == 1
    assert sim.ticks == agent.bridge.ledger.env_steps() == 550


@pytest.mark.parametrize("teacher", [False, True])
def test_recall_hit_does_not_apply_history_or_change_plan(new_station, teacher):
    sim = new_station()
    sim.start_decisions()
    hit = dict(source="mujoco", receipt_id=7, keyframes=[{"lift_m": -0.6}, {"lift_m": -0.4}])
    lookups = []

    def query(sku, segment, arm):
        lookups.append((sku, segment, arm))
        return hit

    sim.trajectory_history = SimpleNamespace(recall=query)
    agent = Agent(sim, privileged=teacher)
    assert "keyframes" not in str(agent.request()["messages"][1])
    assert not lookups
    feedback = agent.execute('h=robo.recall(segment="move_arm",arm="left")')
    assert not feedback["exception"]
    assert lookups == [("Coke375", "move_arm", "left")]
    obs = json.loads(agent.request()["messages"][1]["content"][0]["text"])
    assert obs["prior"][0]["result"] == agent.cells._locals["h"] == hit
    assert sim.ticks == agent.bridge.ledger.env_steps() == 0 and not sim.events_log and sim.pending is None
    assert not agent.execute("if h is not None:\n    robo.move_base(dx=0.02)")["exception"]
    np.testing.assert_allclose(sim.base_goal, [0.02, 0, 0])
    assert len(sim.events_log) == 1


def test_script_keeps_detailed_host_receipts(new_station):
    from examples.hei_rebot.restock import example_cells

    sim = new_station()
    sim.stage = "settle"
    agent = Agent(sim, privileged=True)
    feedback = agent.execute(next(example_cells({})))
    assert "recall" not in [call["tool"] for call in feedback["call_results"]]
    result = feedback["call_results"][-1]["result"]
    assert result["verified"] and result["status"] == "completed"
    assert result["allowed_next"] == "base_x"


def test_query_receipts_survive_large_cells_without_repeating_frames(new_station):
    sim = new_station()
    sim.start_decisions()
    frames = [{"q_rad": [0.12345678901234] * 6, "lift_m": -0.125, "base_delta_m_rad": [0.123456789] * 3}] * 5
    sim.trajectory_history = SimpleNamespace(recall=lambda sku, segment, arm: dict(keyframes=frames, segment=segment))
    agent = Agent(sim)
    code = 'robo.recall(segment="insert")\n' + 'robo.recall(segment="move_arm")\n' * 30
    feedback = agent.execute(code)
    assert not feedback["exception"]
    assert len(agent.history[-1]["feedback"]["call_results"]) == 31
    prior = json.loads(agent.request()["messages"][1]["content"][0]["text"])["prior"]
    assert [entry["result"]["segment"] for entry in prior] == ["insert", "move_arm"]
    assert all(entry["result"]["keyframes"] == frames for entry in prior)
    assert sim.ticks == 0


def test_script_uses_only_its_numeric_parameters(new_station):
    from examples.hei_rebot.restock import example_cells

    sim = new_station()
    sim.stage = "settle"
    tuning = SimpleNamespace(parameters=lambda segment: {"speed_scale": 0.8, "offset_xyz": [0.0, 0.0, 0.0]})
    code = next(example_cells({}, tuning))
    assert "recall" not in code
    result = Agent(sim, privileged=True).execute(code)
    assert not result["exception"]
    assert result["call_results"][0]["arguments"]["speed_scale"] == 0.8


def test_teacher_replay_requires_cells(new_station, tmp_path):
    from examples.hei_rebot.restock import run

    with pytest.raises(ValueError, match="requires saved cells"):
        run(new_station(), tmp_path / "invalid", replay_teacher=True)


@pytest.mark.parametrize("teacher", [False, True])
def test_saved_cells_reproduce_policy_branch_and_focus(new_station, tmp_path, teacher):
    from examples.hei_rebot.restock import run

    live = new_station()
    live.start_decisions()
    agent = Agent(live, privileged=teacher)
    action = (
        'p=robo.tune_segment(segment="settle")\nr=robo.execute_segment(plan_id=p["plan_id"])'
        if teacher
        else 'r=robo.set_gripper(arm="left",gripper=-1)'
    )
    cells = [
        'robo.show(camera="front")',
        'robo.show(camera="front")\n' + action,
        'if r["status"]=="moved":\n    robo.finish(status="stuck",summary="same receipt")',
    ]
    replies = iter(cells)
    interact(agent, lambda _: next(replies), tmp_path)
    assert agent.sim.claim == "stuck"
    sim = new_station()
    sim.neighbors, sim.origins = [0], sim.data.xpos.copy()
    sim.log = SimpleNamespace(save=lambda _: None, summary=dict)
    sim.model = SimpleNamespace(body_subtreemass=[0.398])
    sim.drive = SimpleNamespace(describe=dict)
    sim.data.time = sim.registration = sim.max_lift = sim.peak_external_force = sim.clearance = 0
    sim.traces, sim.controls, sim.grip_controls, sim.right_controls, sim.contact_counts = [], [], [], [], []
    sim.attempts, sim.recorded = {}, {}
    sim.close = lambda: None
    out = tmp_path / "replay"
    report = run(sim, out, cells=cells, replay_teacher=teacher)
    assert report["privileged"] == teacher
    if not teacher:
        assert report["depth_sources"]["front"] == "none"
    assert report["scoring"] == ("designated" if teacher else "order")
    if teacher:
        assert "order_score" not in report
    else:
        assert report["order_score"]["samples"] == 0
        assert not report["physical_success"]
        assert report["planogram"]["sku"] == report["order"]["sku"] == "Coke375"
    assert report["claim"] == agent.sim.claim
    with np.load(out / "controls.npz") as controls:
        assert controls["base_velocity"].shape == controls["base_force"].shape == (sim.ticks, 3)
        np.testing.assert_array_equal(controls["base_velocity"], sim.base_controls)
        np.testing.assert_array_equal(controls["base_force"], sim.base_forces)
    turns = json.loads((out / "turns.json").read_text())
    assert [row["feedback"] for row in turns] == [row["feedback"] for row in agent.history]


@pytest.mark.parametrize("claim,timed", [("success", False), ("stuck", False), ("success", True)])
def test_student_runner_scores_the_other_matching_bottle_across_cells(tmp_path, claim, timed):
    """Feed the real motion loop solved contact frames, without rendering or driving a robot."""
    import mujoco as mj
    from scipy.spatial.transform import Rotation

    from examples.hei_rebot.restock import run
    from examples.hei_rebot.restocking.history import TrajectoryHistory

    sim = RecordedInputs()
    first, second = "hei_object_stock_Coke375_7", "hei_object_stock_Coke375_18"
    sim.model = mj.MjModel.from_xml_string(f"""<mujoco><worldbody>
        <geom name="shelf_top_1" type="box" pos="0 0 0.49" size="0.25 0.45 0.01"/>
        <geom name="shelf_top_2" type="box" pos="0 0 0.91" size="0.25 0.45 0.01"/>
        <body name="{first}" pos="0 -1 0.2"><freejoint name="{first}_free"/><geom size="0.1"/></body>
        <body name="{second}" pos="0.3 -1 0.2"><freejoint name="{second}_free"/><geom size="0.1"/></body>
        </worldbody></mujoco>""")
    sim.data = mj.MjData(sim.model)
    mj.mj_forward(sim.model, sim.data)
    sim.obj, alt = sim.model.body(first).id, sim.model.body(second).id
    sim.objects = {sim.obj: first, alt: second}
    sim.episode = dict(sim.episode, object=first)
    sim.shelf = sim.model.geom("shelf_top_1").id
    sim.pads = {"left": [], "right": []}
    sim.neighbors, sim.origins = [alt], sim.data.xpos[[alt]].copy()
    sim.log = SimpleNamespace(save=lambda _: None, summary=dict)
    sim.drive = SimpleNamespace(describe=dict)
    sim.registration = sim.max_lift = sim.peak_external_force = sim.clearance = sim.height_mm = 0
    sim.traces, sim.controls, sim.grip_controls, sim.right_controls, sim.contact_counts = [], [], [], [], []
    sim.attempts, sim.recorded = {}, {}
    sim.pose = lambda _: (np.zeros(3), Rotation.identity())
    sim.close = lambda: None

    def next_frame():
        sim.ticks += 1
        sim.data.time = sim.ticks * sim.dt
        sim.data.joint(second + "_free").qpos[:3] = [-0.11, 0.10, 0.5999]
        mj.mj_forward(sim.model, sim.data)
        if sim.ticks % 10 == 0:
            sim.traces.append([sim.data.time, *([0] * 10), sim.ticks * 0.0001])

    sim._step = next_frame
    sim.rgb = lambda camera: pytest.fail("Motion-only replay should not require a graphics context")
    out = tmp_path / "other"
    sim.phase = "start"
    cells = [
        'p=robo.get_planogram()\nrobo.set_gripper(arm="left",gripper=-1,steps=10)',
        'robo.set_gripper(arm="left",gripper=-1,steps=15)',
        f'robo.finish(status="{claim}",summary="model decision")',
    ]
    if timed:
        cells[1] = "robo.state()"
        cells = [dict(code=code, wait_steps=n) for code, n in zip(cells, [0, 80, 70], strict=True)]
    report = run(sim, out, cells=cells, inference_physics=timed)
    assert report["steps"] == report["ledger_steps"] == 250
    assert report["physical_success"] and not sim.success
    assert report["success"] == report["claim_matches_physics"] == (claim == "success")
    assert report["order_score"]["matched_object"] == second
    assert report["designated_diagnostics"]["object"] == first
    assert "verification" in report["designated_diagnostics"]["archive"]["controls.npz"]
    samples = json.loads((out / "order_window.json").read_text())
    assert [row["tick"] for row in samples] == list(range(1, 251))
    assert all(row["supported_objects"] == [second] and row["released"] for row in samples)
    assert report["planogram"]["side"] == "left"
    assert all(report["checks"].values())
    hit = TrajectoryHistory(out).recall("Coke375", "set_gripper")
    assert hit["episode_success"] == report["success"]
    assert "hei_object" not in json.dumps(hit)


def test_realign_after_a_completed_segment_and_record_early_claim(agent, tmp_path):
    align = 'p=robo.tune_segment(segment="base_x")\nr=robo.execute_segment(plan_id=p["plan_id"])'
    cells = iter([align, "robo.move_base(dx=0.012)", align, 'robo.finish(status="success",summary="claim")'])

    def policy(body):
        return next(cells)

    interact(agent, policy, tmp_path)
    requests = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    states = [json.loads(body["messages"][1]["content"][0]["text"])["robot"] for body in requests]
    assert [r["base_xyyaw"][0] for r in states] == pytest.approx([0, -0.478, -0.466, -0.478])
    assert states[-1]["restock"]["completed"] == ["base_x"]
    assert agent.sim.claim == "success" and not agent.success
    assert agent.bridge.ledger.env_steps() == agent.sim.ticks


def test_a_new_miss_supersedes_prior_success_without_locking_the_segment(agent):
    close = 'p=robo.tune_segment(segment="close")\nrobo.execute_segment(plan_id=p["plan_id"])'
    for pads, completed in [(2, ["close"]), (0, []), (2, ["close"])]:
        agent.sim.pad_count = pads
        receipt = agent.execute(close)
        assert receipt["call_results"][-1]["result"]["status"] == "moved"
        assert agent.sim.state()["restock"]["completed"] == completed
    assert agent.sim.corrections == {"close": 1}
    assert [event["pads"] for event in agent.sim.events_log] == [2, 0, 2]


def test_repeated_empty_close_and_release_leave_policy_in_control(agent, tmp_path):
    agent.sim.height_mm = -90
    cells = iter(["close"] * 4 + ["release", "settle", "finish"])

    def policy(body):
        name = next(cells)
        if name == "finish":
            return 'robo.finish(status="stuck",summary="still in carton")'
        return f'p=robo.tune_segment(segment="{name}")\nr=robo.execute_segment(plan_id=p["plan_id"])'

    # Model a full failed measurement window for the independent scorer.
    agent.sim.samples.extend([(False, True, True, False, 0, 0)] * 250)
    agent.sim.window_measurements = [(1, 0.8)] * 250
    interact(agent, policy, tmp_path)
    assert agent.sim.corrections["close"] == 3
    assert [event["stage"] for event in agent.sim.events_log] == ["close"] * 4 + ["release", "settle"]
    assert agent.sim.events_log[-2]["checks"]["supported"] is False
    assert agent.sim.claim == "stuck" and not agent.sim.failure


@pytest.fixture
def make_episode(monkeypatch):
    monkeypatch.setattr(station.retail_mjcf, "catalog", lambda: {"Coke375": 0.2105, "Other": 0.23})

    def grasps(sku, bottom_xyz, approach, top_k, pad_limit_n):
        return dict(candidates=[dict(xyz=[0, 0, 0.245459])])

    monkeypatch.setattr(station, "propose_grasps", grasps)

    def init(sim, model, drive, slot):
        sim.model = SimpleNamespace(
            opt=SimpleNamespace(impratio=10, solver=2, noslip_iterations=0), body_mass=np.ones(15)
        )
        sim.shelf_top, sim.shelf, sim.stock_top = 0.5, 1, 0.008
        sim.objects = {
            8: "hei_object_stock_Coke375_7",
            9: "hei_object_stock_Coke375_18",
            10: "hei_object_stock_Other_19",
            14: "hei_object_store_product_Coke375_9",
        }
        sim.data = SimpleNamespace(xpos=np.zeros((15, 3)))
        sim.data.xpos[8] = [0.022, -0.556, 0.11425]
        sim.data.xpos[9] = [0.318, -0.964, 0.11425]
        sim.data.xpos[10] = [0.318, -0.81, 0.124]
        sim.base_goal = np.zeros(3)
        sim.slot, sim.slot_z, sim.dt = np.asarray(slot), 0.60525, 0.002
        sim.obj = 8
        sim.initial = sim.data.xpos[8].copy()
        sim.log = SimpleNamespace(obj=8)

    monkeypatch.setattr(station.CartonPhysics, "__init__", init)
    monkeypatch.setattr(RestockStation, "initialize_base", lambda sim: setattr(sim, "applied", sim.base_goal.copy()))
    return lambda **options: RestockStation(model=object(), **options)


def test_default_student_renderer_and_explicit_opt_out(make_episode):
    sim = make_episode(episode_seed=0)
    assert sim.features == {"mitsuba", "denoise"}
    assert sim.episode["simulation"]["backend"] == "cuda_ad_rgb"
    assert sim.episode["simulation"]["spp"] == 8
    assert make_episode(features=["depth"]).features == {"mitsuba", "denoise", "depth"}
    assert make_episode(optical_backend="mujoco").features == set()
    assert make_episode(optical_backend="scalar_rgb").features == {"mitsuba"}
    assert make_episode(features=["mitsuba"]).features == {"mitsuba"}
    with pytest.raises(ValueError, match="MuJoCo RGB"):
        make_episode(optical_backend="mujoco", features=["denoise"])


def test_named_sku_binds_selected_carton_body_and_shelf_height(make_episode):
    sim = make_episode(sku="Other", episode_seed=0, scene_seed=14)
    assert sim.obj == sim.log.obj == 10
    assert sim.sku == sim.episode["sku"] == "Other"
    assert sim.source_index == sim.episode["source_index"] == 2
    assert sim.episode["scene_seed"] == 14
    assert sim.slot_z == pytest.approx(0.615)
    assert sim.approach_z == pytest.approx(0.415459)
    assert sim.episode["object"] == "hei_object_stock_Other_19"


def test_random_sku_replays_from_episode_seed(make_episode):
    episodes = [make_episode(sku="random", episode_seed=i).episode for i in range(12)]
    assert {episode["sku"] for episode in episodes} == {"Coke375", "Other"}
    for episode in episodes:
        assert make_episode(sku="random", episode_seed=episode["seed"]).episode == episode


def test_random_episode_binds_one_source_and_randomizes_start_and_goal(make_episode):
    sims = [make_episode(episode_seed=i) for i in range(16)]
    assert {s.obj for s in sims} == {8, 9}
    assert len({tuple(s.base_goal[:2]) for s in sims}) > 12
    assert np.ptp([s.slot[1] for s in sims]) > 0.07
    for sim in sims:
        assert sim.obj == sim.log.obj and sim.objects[sim.obj] in sim.task
        assert set(sim.neighbors) == set(sim.objects) - {sim.obj}
        np.testing.assert_array_equal(sim.initial, sim.data.xpos[sim.obj])
        np.testing.assert_array_equal(sim.origins, sim.data.xpos[sim.neighbors])
        np.testing.assert_array_equal(sim.applied, sim.base_goal)
        assert sim.episode["base_xyyaw"] == sim.base_goal.tolist()
        assert sim.episode["object_xyz_m"] == sim.initial.tolist()
        assert sim.episode["slot_xyz_m"] == [0.535, sim.slot[1], 0.60525]
        assert sim.base_goal[2] == 0 and -0.16 <= sim.slot[1] <= 0.16


def test_replay_uses_the_saved_draw_and_slot_override_does_not_change_pick(monkeypatch, make_episode):
    draws = iter([0, 987])
    monkeypatch.setattr("secrets.randbits", lambda _: next(draws))
    first, second = make_episode(), make_episode()
    assert first.episode["seed"] == 0 and second.episode["seed"] == 987
    assert first.episode != second.episode
    assert first.episode == make_episode(episode_seed=0).episode
    fixed = make_episode(episode_seed=0, slot_y=0.134)
    assert fixed.obj == first.obj and fixed.slot[1] == 0.134
    np.testing.assert_array_equal(fixed.base_goal, first.base_goal)
    first.base_goal[0] += 0.1
    assert first.episode["base_xyyaw"] == fixed.base_goal.tolist()
