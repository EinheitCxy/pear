"""Exercise the HEI velocity adapter with the existing BaseDrive, bus and measurement clock."""

import json
import os
from ast import literal_eval
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.5.0")
pytest.importorskip("hei_robot_mujoco_physics_scene")

import mujoco as mj

from examples.hei_rebot.agent import Agent
from examples.hei_rebot.navigation.hei import StationDrive, StationNavigation, front_geometry
from examples.hei_rebot.navigation.maps import Shelf
from examples.hei_rebot.navigation.params import parameters, polygon
from examples.hei_rebot.navigation.trial import controlled_map
from examples.hei_rebot.perception.spatial import Frame
from examples.hei_rebot.restocking.drive import BaseDrive, add_base_motors
from examples.hei_rebot.restocking.odometry import Odometry
from examples.hei_rebot.restocking.online import advance_wait
from examples.hei_rebot.restocking.realism import MotorBus
from examples.hei_rebot.robot import driver
from examples.hei_rebot.robot.channels import CHANNELS


class Bench:
    dt = 0.002
    sku = "Coke375"
    restock = mobile = True
    tabletop = False
    claim = None
    episode = {"seed": 42}

    def __init__(self, bus):
        self.sim = self
        self.timeline, self.events_log = [], []
        self.overlap_steps = self.other_pad_steps = 0
        spec = mj.MjSpec.from_string("""
        <mujoco>
          <option timestep="0.002" integrator="implicitfast"/>
          <worldbody>
            <body>
              <joint name="base_x" type="slide" axis="1 0 0"/>
              <joint name="base_y" type="slide" axis="0 1 0"/>
              <joint name="base_yaw" type="hinge" axis="0 0 1"/>
              <geom type="box" size=".284 .284 .1" mass="13.63"/>
            </body>
          </worldbody>
        </mujoco>
        """)
        add_base_motors(spec)
        self.model = spec.compile()
        self.data = mj.MjData(self.model)
        self.motor = BaseDrive(self.model)
        self.ticks = self.scores = 0
        self.decisions = SimpleNamespace(order_score=self, odometry=Odometry(0))
        self.base_goal = np.zeros(3)
        self.base_velocity = np.zeros(3)
        self.bus = MotorBus((np.zeros(3), np.zeros(3)), seed=5) if bus else None
        self.lift = -200.0
        self.arms = [0.0, -0.6, -0.6, 0.6, 0.0, 0.0, -0.45] * 2

    @property
    def measured_base(self):
        return self.data.qpos

    def state(self):
        return dict(
            ticks=self.ticks,
            names=CHANNELS,
            measured=[*self.arms, *self.data.qvel, self.lift],
            target=[*self.arms, *self.base_velocity, self.lift],
        )

    def _step(self):
        packet = (self.base_goal.copy(), self.base_velocity.copy())
        if self.bus:
            packet = self.bus.sample(self.data.time, packet)
        self.motor.command(self.data, *packet)
        # Raw MPPI and smoother commands are distinct from the physical wheel setpoints.
        assert driver.peak_wheel_speed(self.motor.pending) <= driver.chassis_max_wheel_speed_rad_s + 1e-9
        delta = self.motor.pending - self.motor.previous
        assert driver.peak_wheel_speed(delta) <= driver.chassis_max_wheel_accel_rad_s2 * self.dt + 1e-9
        mj.mj_step(self.model, self.data)
        self.ticks += 1

    def capture_frame(self, camera):
        if camera != "front":
            return Frame(self.rgb(camera), self.ticks)
        frame = Frame(
            np.zeros((96, 128, 3), np.uint8),
            self.ticks,
            np.full((96, 128), np.nan),
            [[125, 0, 64], [0, 125, 48], [0, 0, 1]],
            source="sim_rgbd",
        )
        tf = front_geometry(frame, self.state()["measured"])[0]
        v, u = np.indices((96, 128))
        rays = frame._camera(u, v, np.ones_like(u))
        z = rays @ tf[2, :3]
        frame.depth_m[:] = -tf[2, 3] / np.where(z < 0, z, np.nan)
        return frame

    def _guard(self):
        assert self.claim is None

    def rgb(self, camera):
        return np.zeros((96, 128, 3), np.uint8)

    def begin(self):
        assert self.scores == self.ticks

    def observe(self):
        self.scores += 1


@pytest.mark.parametrize("bus", [True, False])
def test_station_stop_after_steering_holds_positions_and_counts_every_tick(bus):
    sim = Bench(bus)
    drive = StationDrive(sim)
    before = sim.state()["target"]
    drive.advance([0, 0, 0.4], 500)
    drive.advance([0.1, 0.15, 0], 500)
    drive.advance([0, 0, 0], 500)
    pose, speed = drive.read()
    assert pose[1] > pose[0] and pose[2] > 0.1
    assert np.linalg.norm(speed) < 0.001
    assert sim.scores == sim.ticks == 1500
    np.testing.assert_allclose(sim.measured_base, pose, atol=1e-6)
    assert sim.state()["target"] == before
    np.testing.assert_array_equal(sim.base_velocity, 0)


@pytest.mark.parametrize("interrupt", [False, True])
def test_navigation_idle_realigns_velocity_reference_each_tick_without_releasing(tmp_path, interrupt):
    sim = Bench(bus=True)
    sim.phase = "move_base"
    nav = StationNavigation(sim, controlled_map(tmp_path), tmp_path)
    try:
        agent = Agent(sim, navigation=nav)
        sim.decisions.order_score = sim
        nav.session.released = False
        sim.base_goal[:] = [0.015, -0.01, 0.025]
        sim.base_velocity[:] = [0.05, 0.02, 0.1]
        sim.data.qvel[:] = [0.08, 0.01, -0.15]
        original = sim._step

        def step():
            assert sim.phase == "inference"
            np.testing.assert_array_equal(sim.base_velocity, 0)
            np.testing.assert_array_equal(sim.base_goal, sim.measured_base)
            original()
            if interrupt and sim.ticks == 3:
                raise KeyboardInterrupt

        sim._step = step
        targets = sim.state()["target"]
        if interrupt:
            with pytest.raises(KeyboardInterrupt):
                advance_wait(agent, 180)
        else:
            advance_wait(agent, 180)
            assert sim.scores == sim.ticks
            np.testing.assert_allclose(nav.session.drive.read()[0], sim.measured_base, atol=1e-6)
        assert sim.ticks == agent.bridge.ledger.env_steps() == (3 if interrupt else 180)
        assert sim.phase == "move_base" and not nav.session.released and not nav.session.receipts
        assert sim.state()["target"] == [*targets[:14], 0, 0, 0, targets[-1]]
        np.testing.assert_array_equal(sim.base_goal, sim.measured_base)
    finally:
        nav.session.close()


def test_replay_requires_explicit_zero_velocity_during_inference(tmp_path):
    cfg = controlled_map(tmp_path)

    def run(label, replay=None):
        sim = Bench(bus=False)
        sim.phase = "move_base"
        destination = tmp_path / label
        destination.mkdir()
        nav = StationNavigation(sim, cfg, destination, replay=replay)
        try:
            agent = Agent(sim, navigation=nav)
            sim.decisions.order_score = sim
            sim.base_goal[0] = 0.03
            advance_wait(agent, 300)
            nav.session.report()
            return sim.measured_base[0], destination / "navigation.jsonl"
        finally:
            nav.session.close()

    x, source = run("new")
    assert x == 0
    header = json.loads(source.read_text())
    assert header.pop("inference_base") == "zero_velocity"
    x, saved = run("repeated", source)
    assert x == 0 and saved.read_bytes() == source.read_bytes()
    for name, data in (("prior", json.dumps(header, separators=(",", ":")) + "\n"), ("headerless", "")):
        previous = tmp_path / (name + ".jsonl")
        previous.write_text(data)
        with pytest.raises(ValueError, match="replay"):
            run(name, previous)
        assert not (tmp_path / name / "navigation.jsonl").exists()
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text(json.dumps(dict(header, inference_base="other")))
    with pytest.raises(ValueError, match="replay"):
        run("invalid", invalid)


def test_camera_lift_tf_uses_encoders_only():
    sim = Bench(False)
    frame = sim.capture_frame("front")
    state = sim.state()["measured"]
    state[-1] = 0
    high, chain, mask, radius = front_geometry(frame, state)
    state[-1] = -700
    low = front_geometry(frame, state)[0]
    assert [c[1] for c in chain] == [
        "base_link",
        "lift_column_link",
        "lift_carriage_link",
        "front_camera_link",
        "front_camera_optical_frame",
    ]
    assert high[2, 3] - low[2, 3] == pytest.approx(0.70, abs=1e-5)
    assert 0 < low[2, 3] < high[2, 3] < 1.60
    assert mask.shape == frame.depth_m.shape
    assert radius >= 0.43


def test_measured_elbow_surface_is_excluded_from_both_clouds_without_hiding_other_depth():
    from examples.hei_rebot.navigation.maps import depth_clouds

    # Front rays at a link-3 edge during a loaded turn. All nine were missed by the capsules.
    joint = [
        0.334958,
        -3.024329,
        -0.842326,
        -1.395527,
        -0.908620,
        -0.657630,
        -3.417459,
        -0.001213,
        -1.508489,
        -0.546350,
        0.608677,
        -0.000007,
        -1.569847,
        -4.5,
        0,
        0,
        0,
        -169.246,
    ]
    u = np.array([532, 536, 540, 520, 524, 528, 532, 536, 540])
    v = np.array([224] * 3 + [228] * 6)
    z = np.array([0.383693, 0.383751, 0.383823, 0.380153, 0.380224, 0.380295, 0.380366, 0.380437, 0.380508])
    depth = np.zeros((480, 640), np.float32)
    depth[v, u] = z
    k = [[617.159, 0, 320], [0, 617.159, 240], [0, 0, 1]]
    frame = Frame(np.zeros((480, 640, 3), np.uint8), 1, depth_m=depth, K=k, source="rgbd")
    camera, _, mask, radius = front_geometry(frame, joint)
    assert mask.sum() == len(z)
    assert all(len(p) == 0 for p in depth_clouds(frame, camera, self_mask=mask))
    for delta in (-0.10, 0.10):
        frame.depth_m[v, u] = z + delta
        _, _, mask, unchanged = front_geometry(frame, joint)
        assert unchanged == radius
        assert not mask.any()
        assert all(len(p) == len(z) for p in depth_clouds(frame, camera, self_mask=mask))
    frame.depth_m[v, u] = z
    # Full-frame perception still needs every ray. A live costmap only consumes
    # the same subsampled rays for marking and clearing.
    frame.depth_m[240, 320] = 0.9
    frame.depth_m[224, 533] = z[0]
    _, _, dense, _ = front_geometry(frame, joint)
    assert dense[224, 533]
    for stride in (3, 4):
        _, _, sampled, unchanged = front_geometry(frame, joint, mask_stride=stride)
        assert radius == unchanged
        expected = np.zeros_like(dense)
        expected[::stride, ::stride] = dense[::stride, ::stride]
        np.testing.assert_array_equal(sampled, expected)
        for cloud, full in zip(
            depth_clouds(frame, camera, self_mask=sampled, stride=stride),
            depth_clouds(frame, camera, self_mask=dense, stride=stride),
            strict=True,
        ):
            np.testing.assert_array_equal(cloud, full)
    joint[0] += 0.8
    assert not front_geometry(frame, joint)[2].any()


def test_costmaps_reserve_arm_reach_without_enlarging_the_measured_footprint(tmp_path):
    sim = Bench(bus=False)
    nav = StationNavigation(sim, controlled_map(tmp_path), tmp_path)
    try:
        parked = nav.session._sense([0, 0, 0])
        # A driver-range right arm configuration projecting about 1 m from the chassis.
        sim.arms[:6] = [1.48749, -0.18172, -3.02440, -0.11544, 0.24586, -2.62526]
        extended = nav.session._sense([0, 0, 0])
        assert parked["radius"] < 0.50
        assert extended["radius"] == pytest.approx(0.996, abs=0.001)
        limit = parked["radius_limit"]
        assert limit == extended["radius_limit"] >= extended["radius"]
        config = parameters(parked["radius"], limit)
        for name in ("local_costmap", "global_costmap"):
            params = config[name][name]["ros__parameters"]
            assert params["inflation_layer"]["inflation_radius"] > limit
            assert literal_eval(params["footprint"]) == polygon(parked["radius"])
    finally:
        nav.session.close()


def test_missing_odometry_cannot_start_even_with_a_known_origin(tmp_path):
    sim = Bench(bus=True)
    del sim.decisions.odometry
    nav = StationNavigation(sim, controlled_map(tmp_path), tmp_path)
    try:
        result = nav.navigate(x=0.07, y=0, yaw=0)
        assert result["status"] == "unavailable"
        assert sim.ticks == 0 and nav.session.transport is None
    finally:
        nav.session.close()


def test_local_contour_tracks_the_real_arm_direction_and_ignores_submillimetre_jitter(tmp_path):
    sim = Bench(bus=False)
    nav = StationNavigation(sim, controlled_map(tmp_path), tmp_path)
    try:
        sense = nav.session._sense
        parked = sense([0, 0, 0])
        shape = np.asarray(parked["local_outline"])
        assert shape.shape == (16, 2)
        assert shape[:, 1].max() == pytest.approx(0.341, abs=0.003)
        assert shape[:, 0].max() > 0.38 and shape[:, 0].min() < -0.338
        assert parked["radius"] == 0.464
        sim.arms[0] += 0.0002
        assert sense([0, 0, 0])["local_outline"] == parked["local_outline"]
        sim.arms[:6] = [1.48749, -0.18172, -3.02440, -0.11544, 0.24586, -2.62526]
        extended = sense([0, 0, 0])
        assert extended["local_outline"] != parked["local_outline"]
        assert max(np.linalg.norm(extended["local_outline"], axis=1)) > 0.95
        sim.arms[:6] = [0, -0.6, -0.6, 0.6, 0, 0]
        assert sense([0, 0, 0])["local_outline"] == parked["local_outline"]
    finally:
        nav.session.close()


def test_encoder_only_geometry_updates_the_station_before_the_next_cloud(tmp_path):
    sim = Bench(bus=False)
    nav = StationNavigation(sim, controlled_map(tmp_path), tmp_path)
    try:
        parked = nav.session._sense([0, 0, 0])
        sim.lift += 2.0
        sim.arms[0] += 0.015
        current = nav.session._sense([0, 0, 0], with_cloud=False)
        assert "clouds" not in current
        assert current["edges"] != parked["edges"]
        assert current["local_outline"] != parked["local_outline"]
        projected = nav.session._sense([0, 0, 0])
        projected.pop("clouds")
        assert current == projected
        nav.session.drive._state = lambda: dict(sim.state(), ticks=sim.ticks - 1)
        with pytest.raises(ValueError, match="front_geometry_failed"):
            nav.session._sense([0, 0, 0], with_cloud=False)
    finally:
        nav.session.close()


def test_global_outline_does_not_flap_at_a_millimetre_boundary(tmp_path):
    sim = Bench(bus=False)
    nav = StationNavigation(sim, controlled_map(tmp_path), tmp_path)
    try:
        samples = []
        for angle in [-0.0017, -0.0019] * 4:
            sim.arms[0] = angle
            samples.append(nav.session._sense([0, 0, 0]))
        assert len({m["radius"] for m in samples[1:]}) == 1
        assert all(m["radius"] >= 0.46351 for m in samples[1:])
        assert all(m["local_outline"] == samples[0]["local_outline"] for m in samples)
    finally:
        nav.session.close()


def test_bad_final_replay_record_escapes_the_cell_interpreter(tmp_path):
    config = controlled_map(tmp_path, initial=None)
    source = tmp_path / "source"
    source.mkdir()
    # Keep a valid map binding but omit the motion and terminal records.
    StationNavigation(Bench(bus=True), config, source).session.close()
    sim = Bench(bus=True)
    nav = StationNavigation(sim, config, tmp_path, replay=source / "navigation.jsonl")
    agent = Agent(sim, navigation=nav)
    try:
        with pytest.raises(ValueError, match="replay.*tick"):
            agent.execute("robo.navigate(x=0.4, y=0, yaw=0)")
        assert sim.ticks == 0
    finally:
        nav.session.close()


@pytest.mark.skipif("PEAR_HEI_NAV2_TEST_OUT" not in os.environ, reason="requires isolated ROS image")
def test_native_station_goal_and_replay():
    base = Path(os.environ["PEAR_HEI_NAV2_TEST_OUT"])
    base.mkdir(parents=True, exist_ok=False)
    config = controlled_map(base)
    for mode in ("native", "replay"):
        out = base / mode
        out.mkdir()
        sim = Bench(bus=True)
        nav = StationNavigation(
            sim, config, out, replay=base / "native" / "navigation.jsonl" if mode == "replay" else None
        )
        agent = Agent(sim, navigation=nav)
        sim.decisions.order_score = sim
        try:
            results = []
            for target in [(0.18, 0.14, 0.45), (0.18, -0.20, 0)]:
                agent.observe_cameras()
                number, frame = agent.bridge.views.frames["front"]
                sensors = nav.observe(frame, sim.state(), frame_id=number)
                assert sensors["map"]["name"] == "test-pen"
                assert len(sensors["static_samples"]["rows"]) == 11
                feedback = agent.execute(f"n=robo.navigate(x={target[0]},y={target[1]},yaw={target[2]})")
                assert feedback["exception"] is None
                answer = feedback["call_results"][0]["result"]
                print(mode, answer)
                assert answer["status"] == "reached" and answer["stopped"]
                assert sim.scores == sim.ticks == agent.bridge.ledger.env_steps()
                assert sim.events_log[-1]["receipt_id"] == answer["receipt_id"]
                assert not agent.bridge.views.frames
                np.testing.assert_allclose(sim.measured_base, answer["measured"], atol=1e-6)
                results.append((sim.ticks, answer["measured"]))
            nav.session.report()
            if mode == "native":
                recorded = results
                # A second goal cannot reuse the previous pair of confirmations.
                rows = [json.loads(line) for line in (out / "navigation.jsonl").read_text().splitlines()]
                # At the first two submissions at most one real footprint stamp has been processed.
                controls = [r for r in rows if r["event"] == "control"]
                for row in controls[:2]:
                    assert row["response"].get("awaiting_footprint")
                    assert not row["response"]["plans"] and not any(row["velocity"])
                second = next(r for r in controls if r["tick"] == results[0][0])
                assert second["response"]["awaiting_footprint"]
                assert not second["response"]["plans"] and not any(second["velocity"])
            else:
                assert recorded == results
        finally:
            nav.session.close()


def test_measure_start_uses_only_synchronized_front_and_encoders(tmp_path, monkeypatch):
    from examples.hei_rebot.navigation._rgbd import Exposure, Fix, Survey
    from examples.hei_rebot.navigation._survey_start import measure_start

    sim = Bench(False)
    template = controlled_map(tmp_path, initial=None)
    dst = tmp_path / "trial" / "fix.json"
    dst.parent.mkdir()
    frame = sim.capture_frame("front")
    base, _, mask, _ = front_geometry(frame, sim.state()["measured"])
    pose = (0.11, -0.13, 0.05)

    def locate(packet):
        assert type(packet) is Exposure
        np.testing.assert_equal(packet.base_from_camera, base)
        np.testing.assert_equal(packet.mask, mask)
        np.testing.assert_equal(packet.depth_m, frame.depth_m)
        np.testing.assert_equal(packet.rgb, frame.rgb)
        np.testing.assert_equal(packet.K, frame.K)
        return Fix(pose, None, 100, 3, 3, 0.2, 45, 1.1)

    def load(path, grid):
        assert path == tmp_path / "reference.npz" and grid.name == "test-pen"
        return SimpleNamespace(
            locate=locate, shelves=tuple(Shelf(**s) for s in json.loads(template.read_text())["shelves"])
        )

    monkeypatch.setattr(Survey, "load", staticmethod(load))
    args = (template, tmp_path / "reference.npz", dst)
    fix = measure_start(*args, frame, sim.state())
    assert fix.pose == pose
    assert json.loads(template.read_text())["initial"] is None
    config = json.loads(dst.read_text())
    assert config["initial"] == list(pose)
    assert (dst.parent / config["map"]).resolve() == tmp_path / "pen.yaml"
    assert config["shelves"] == json.loads(template.read_text())["shelves"]
    with pytest.raises(FileExistsError):
        measure_start(*args, frame, sim.state())
    with pytest.raises(ValueError, match="initial"):
        measure_start(dst, args[1], tmp_path / "mix.json", frame, sim.state())


@pytest.mark.parametrize("issue", ["world", "skew", "late", "order", "moving", "missing"])
def test_measure_start_never_guesses_a_pose(tmp_path, monkeypatch, issue):
    from examples.hei_rebot.navigation._rgbd import Survey
    from examples.hei_rebot.navigation._survey_start import measure_start

    sim = Bench(False)
    frame, state = sim.capture_frame("front"), sim.state()
    template = controlled_map(tmp_path, initial=None)
    dst = tmp_path / "fix.json"
    shelves = tuple(Shelf(**s) for s in json.loads(template.read_text())["shelves"])
    monkeypatch.setattr(Survey, "load", staticmethod(lambda *_: SimpleNamespace(shelves=shelves)))
    if issue == "world":
        frame.world_from_camera = np.eye(4)
    if issue == "skew":
        state["ticks"] += 1
    if issue == "late":
        frame.tick = state["ticks"] = 25
    if issue == "order":
        state["names"] = CHANNELS[::-1]
    if issue in {"moving", "missing"}:
        if issue == "moving":
            state["measured"][-4] = 0.02
        else:
            frame = Frame(frame.rgb, frame.tick, K=frame.K)
        fix = measure_start(template, None, dst, frame, state)
        assert fix.pose is None
        assert fix.reason == ("moving" if issue == "moving" else "no_front_depth")
        assert json.loads(dst.read_text())["initial"] is None
    else:
        with pytest.raises(ValueError):
            measure_start(template, None, dst, frame, state)
        assert not dst.exists()


def test_measure_start_reuses_only_the_survey_and_rechecks_each_map(tmp_path, monkeypatch):
    from PIL import Image

    from examples.hei_rebot.navigation._rgbd import Fix, Survey
    from examples.hei_rebot.navigation._survey_start import measure_start
    from examples.hei_rebot.navigation.maps import StaticMap

    template = controlled_map(tmp_path, initial=None)
    grid = StaticMap.load(tmp_path / "pen.yaml", name="test-pen", revision="open-2")
    reference = Survey(grid, shelves=[Shelf(**s) for s in json.loads(template.read_text())["shelves"]])
    sim = Bench(False)
    frame = sim.capture_frame("front")

    def locate(packet):
        if not np.isfinite(packet.depth_m).any():
            return Fix(None, "insufficient_views", 0, 0, 0, 0, None, None)
        return Fix((0.11, -0.13, 0.05), None, 100, 3, 3, 0.2, 45, 1.1)

    monkeypatch.setattr(reference, "locate", locate)
    monkeypatch.setattr(Survey, "load", staticmethod(lambda *_: pytest.fail("Unexpected survey reload")))

    def measure(name):
        return measure_start(template, reference, tmp_path / name, frame, sim.state())

    assert measure("first.json").pose == (0.11, -0.13, 0.05)
    frame.depth_m.fill(np.nan)
    assert measure("empty.json").pose is None
    assert json.loads((tmp_path / "empty.json").read_text())["initial"] is None

    spec = json.loads(template.read_text())
    changed = dict(spec["shelves"][0], width=0.2)
    template.write_text(json.dumps(dict(spec, shelves=[changed])))
    with pytest.raises(ValueError, match="shelves"):
        measure("moved.json")
    assert not (tmp_path / "moved.json").exists()
    template.write_text(json.dumps(dict(spec, revision="changed")))
    with pytest.raises(ValueError, match="map"):
        measure("revision.json")
    template.write_text(json.dumps(spec))
    with Image.open(tmp_path / "pen.pgm") as pgm:
        pixels = np.array(pgm)
    pixels[50, 60] = 0
    Image.fromarray(pixels).save(tmp_path / "pen.pgm")
    with pytest.raises(ValueError, match="map"):
        measure("obstacle.json")
    assert not (tmp_path / "revision.json").exists() and not (tmp_path / "obstacle.json").exists()
