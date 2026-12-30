"""Run an HEI simulation with a live policy, saved policy cells or a diagnostic script."""

import argparse
import json
import re
from pathlib import Path

import mujoco as mj
import numpy as np

from .agent import Agent
from .perception.client import ObjectClient
from .perception.sku import SkuClassifier
from .restocking import RestockStation
from .restocking.motion import STAGES
from .restocking.online import advance_wait, interact, model_policy, replay_sensors
from .restocking.realism import FEATURES
from .robot import driver
from .robot.gripper import Drive
from .stt import load_segments, save_segments


def example_cells(demos, memory=None):
    """Explicit script control. Numeric corrections never enter a model's recall result."""
    for name in STAGES:
        source = "demo" if name in demos else "script"
        params = memory.parameters(name) if memory else None
        speed = params["speed_scale"] if params else 1.0
        offset = params["offset_xyz"] if params else [0.0, 0.0, 0.0]
        code = f'''p = robo.tune_segment(segment="{name}", reference="{source}", speed_scale={speed}, offset_xyz={offset})
if p["status"] == "ready":
    r = robo.execute_segment(plan_id=p["plan_id"])
else:
    robo.finish(status="stuck",summary=p["reason"])'''
        if name == "insert":
            code += f'''
if r["reason"] == "misaligned":
    v = {offset}
    d = r["correction_xyz"]
    p = robo.tune_segment(segment="insert",reference="{source}",offset_xyz=[v[0]+d[0],v[1]+d[1],0])
    if p["status"] == "ready":
        r = robo.execute_segment(plan_id=p["plan_id"])'''
        if name == "lower":
            code += f'''
if r["status"] == "uncertain":
    p = robo.tune_segment(segment="lower",reference="{source}",offset_xyz=[0,0,{offset[2] - 0.003}])
    if p["status"] == "ready":
        r = robo.execute_segment(plan_id=p["plan_id"])'''
        yield (
            code
            + """
if r["verified"] == False:
    robo.finish(status="stuck",summary=r["reason"])"""
        )
    yield 'robo.finish(status="success",summary="Shelf placement verified.")'


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _evaluation(agent):
    sim = agent.sim
    designated = dict(
        **sim.log.summary(),
        object=sim.objects[sim.obj],
        mass_kg=float(sim.model.body_subtreemass[sim.obj]),
        slot_z_m=sim.slot_z,
        slot=sim.slot.tolist(),
        max_lift_m=sim.max_lift,
        peak_external_force_n=sim.peak_external_force,
        neighbor_shift_m=float(np.linalg.norm(sim.data.xpos[sim.neighbors] - sim.origins, axis=1).max()),
        checks=sim.checks,
        tail_peak=getattr(sim, "tail_peak", None),
        final=sim._measurements(),
        contact_counts=sim.contact_counts,
        other_pad_steps=sim.other_pad_steps,
        stage=sim.stage,
    )
    student = agent.bridge.student
    if not student:
        return dict(scoring="designated", **designated)
    designated["archive"] = {
        "contacts.csv": "left finger contacts",
        "controls.npz": "verification",
        "events.json": "object measurements, contacts and support",
        "trace.csv": "obj_x, obj_y, obj_z, pads, supported, peak_external_force_n",
    }
    score = agent.decisions.order_score.result()
    last_motion = sim.events_log[-1]["stage"] if sim.events_log else "start"
    return dict(
        scoring="order",
        order=student.order,
        planogram=student.plan,
        order_score=score,
        checks=score["checks"],
        stage="done" if score["success"] else last_motion,
        designated_diagnostics=designated,
    )


def run(
    sim,
    out,
    *,
    cells=None,
    script=False,
    memory=None,
    develop=False,
    sensor_survey=None,
    replay_teacher=False,
    port=5599,
    segment_port=5598,
    sku_port=None,
    thinking=False,
    inference_physics=False,
    capture=None,
    navigation_config=None,
    navigation_replay=None,
):
    """Online Qwen requires a survey. Other controllers only execute offline recordings."""
    if replay_teacher and cells is None:
        raise ValueError("Teacher replay requires saved cells")
    if not script and (memory is not None or develop):
        raise ValueError("Numeric memory requires an explicit offline script")
    online = cells is None and not script
    if online and sku_port is None:
        sku_port = 5597
    if online and sensor_survey is None:
        raise ValueError("Online restocking requires --sensor-survey and --navigation-config")
    if sensor_survey is not None:
        if navigation_config is None or script or replay_teacher:
            raise ValueError("Sensor experiment requires a map and student controls")
        if sim.trajectory_history is not None:
            raise ValueError("Legacy history is offline only")
    if cells is not None and script:
        raise ValueError("Select only one controller")
    if thinking and not online:
        raise ValueError("Thinking mode requires online Qwen")
    if inference_physics and script:
        raise ValueError("Inference timing requires a model or recorded turns")
    if navigation_replay is not None and (navigation_config is None or cells is None):
        raise ValueError("Navigation replay requires a map configuration and saved cells")
    if navigation_config is not None and (script or replay_teacher):
        raise ValueError("Navigation requires student controls")
    if inference_physics and cells is not None:
        if (
            not isinstance(cells, list)
            or not cells
            or any(
                not isinstance(turn, dict)
                or not isinstance(turn.get("code"), str)
                or type(turn.get("wait_steps")) is not int
                or turn["wait_steps"] < 0
                for turn in cells
            )
        ):
            raise ValueError("Expected recorded turns with code and wait_steps")
    navigation = None
    try:
        privileged = script or replay_teacher
        segment = None
        if not privileged:
            classifier = SkuClassifier("beverage", port=sku_port) if sku_port is not None else None
            segment = ObjectClient(port=segment_port, classifier=classifier)
        out.mkdir(parents=True, exist_ok=False)
        _write(out / "episode.json", sim.episode)
        if script:
            sim._start_script_memory(memory, develop)
        else:
            sim.start_decisions()
        if sensor_survey is not None:
            from .navigation._mapped import sensor_navigation

            navigation = sensor_navigation(
                sim, navigation_config, sensor_survey, out, capture=capture, replay=navigation_replay
            )
        elif navigation_config is not None:
            from .navigation.hei import StationNavigation

            navigation = StationNavigation(sim, navigation_config, out, capture=capture, replay=navigation_replay)
        agent = Agent(sim, privileged=privileged, capture=capture, segment=segment, navigation=navigation)
        error = reason = model = None
        if online:
            controller = "qwen"
            try:
                policy = model_policy(out, port=port, thinking=thinking)
                model = policy.health
                reason = interact(agent, policy, out, inference_physics=inference_physics)
            except (Exception, KeyboardInterrupt) as exc:
                # Archive partial evidence and propagate the original failure. Never switch controllers.
                error = exc
                reason = f"{type(exc).__name__}: {exc}"
        elif sensor_survey is not None:
            controller = "saved_cells"
            replay_sensors(agent, cells, out, inference_physics=inference_physics)
        else:
            controller = "example" if script else "saved_cells"
            # A visual replay must reproduce all frame IDs. Motion-only logs can stay headless.
            visual_replay = agent.bridge.student is not None and any(
                re.search(
                    r"\b(?:image|show|find_object|pixel_to_world)\s*\(", turn["code"] if inference_physics else turn
                )
                for turn in cells
            )
            for code in example_cells(sim.demos, sim.memory) if script else cells:
                if sim.claim is not None or sim.failure:
                    break
                if not script:
                    # Reproduce the same camera frame IDs and capture time as the live request.
                    if navigation or visual_replay:
                        agent.observe_cameras()
                    if navigation:
                        frame_id, front = agent.bridge.views.frames["front"]
                        navigation.observe(front, agent.bridge.student.state(), frame_id=frame_id)
                    agent.bridge.views.attach([])
                if inference_physics:
                    advance_wait(agent, code["wait_steps"])
                    agent.execute(code["code"])
                    agent.history[-1]["wait_steps"] = code["wait_steps"]
                else:
                    agent.execute(code)
        ledger = agent.bridge.ledger
        sim.log.save(out)
        physical = agent.physical_success
        report = dict(
            **_evaluation(agent),
            success=agent.success,
            claim=sim.claim,
            reason=reason or sim.failure,
            controller=controller,
            model=model,
            physical_success=physical,
            claim_matches_physics=(sim.claim == "success") == physical if sim.claim else None,
            privileged=privileged,
            grasp_assist=False,
            gripper_drive=sim.drive.describe(),
            mujoco=mj.__version__,
            scene="supermarket",
            retail_pet=True,
            seed=sim.episode.get("scene_seed", 0),
            episode=sim.episode,
            registration_m=sim.registration,
            steps=sim.ticks,
            ledger_steps=ledger.env_steps(),
            inference_physics=inference_physics,
            depth_sources=navigation.sensors.raw_sources
            if sensor_survey is not None
            else agent.bridge.views.depth_sources,
            wait_steps=sum(entry.env_steps for entry in ledger if entry.tool == "inference_wait"),
            elapsed_s=sim.data.time,
            cells=len(agent.history),
            min_clearance_m=sim.clearance if sim.ticks else None,
            corrections=sim.corrections,
            timeline=sim.timeline,
            fixture_overlap_steps=sim.overlap_steps,
            fixture_contact_steps=sim.fixture_contact_steps,
            driver_profile=driver.profile(bus_enabled=sim.bus is not None),
        )
        if navigation:
            report["navigation"] = navigation.session.report()
        if not privileged and sku_port is not None:
            report["sku_classifier"] = dict(domain="beverage", port=sku_port)
        if sensor_survey is not None:
            report["sensor_experiment"] = dict(
                operation_frame="map",
                base_velocity="body_wheel_encoders",
                initial="front_rgbd_survey",
                front_pose="wheel_odometry_lift_urdf",
                features=sorted(sim.features),
            )
        _write(out / "report.json", report)
        if agent.bridge.student:
            _write(out / "order_window.json", agent.decisions.order_score.evidence())
        _write(out / "events.json", sim.events_log)
        _write(out / "turns.json", agent.history)
        _write(out / "ledger.json", [entry.to_dict() for entry in ledger])
        np.savetxt(
            out / "trace.csv",
            sim.traces,
            delimiter=",",
            header="seconds,x,y,yaw,lift,q1,q2,q3,q4,q5,q6,opening,obj_x,obj_y,obj_z,pads,supported,peak_external_force_n",
        )
        diagnostics = {}
        if sim.wheel_trace:
            diagnostics["wheels"] = np.asarray(sim.wheel_trace)
        if sim.bus is not None:
            diagnostics["command_sent_s"] = np.asarray(sim.bus.history)
            diagnostics["drive_trace"] = np.asarray(sim.drive_trace).reshape(-1, 4, 13)
            diagnostics["lift_motor_rad_s"] = np.asarray(sim.lift_motor_rad_s)
        np.savez_compressed(
            out / "controls.npz",
            **diagnostics,
            base_velocity=np.asarray(sim.base_controls).reshape(-1, 3),
            base_force=np.asarray(sim.base_forces).reshape(-1, 3),
            arm_lift=np.asarray(sim.controls).reshape(-1, 7),
            gripper=np.asarray(sim.grip_controls).reshape(-1, 2),
            right_arm_gripper=np.asarray(sim.right_controls).reshape(-1, 8),
            verification=np.asarray(sim.samples, dtype=float).reshape(-1, 6),
            dt=sim.dt,
        )
        if sim.attempts:
            save_segments(out / "attempts.json", sim.attempts)
        if sim.recorded and agent.success:
            save_segments(out / "segments.json", sim.recorded)
        if ledger.env_steps() != sim.ticks:
            raise RuntimeError("Ledger and physics steps differ")
        if script:
            _write(out / "memory.json", sim.memory.finish(agent.success, publish=error is None))
        if error is not None:
            raise error
        return report
    finally:
        try:
            if navigation:
                navigation.session.close()
        finally:
            sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--sensor-survey", type=Path, help="Independent RGB-D reference NPZ for a sensor-only map experiment"
    )
    mode.add_argument("--script", action="store_true", help="Offline deterministic control")
    parser.add_argument(
        "--inference-physics",
        action="store_true",
        help="Integrate measured model delay or replay timed turns.json with --cells",
    )
    parser.add_argument("--port", type=int, default=5599, help="Local Qwen MTP-3 port")
    parser.add_argument("--segment-port", type=int, default=5598, help="Local bottle detection service port")
    parser.add_argument(
        "--sku-port",
        type=int,
        help="Local beverage SKU service. Online default 5597. Set the same port for classified replays.",
    )
    parser.add_argument("--thinking", action="store_true", help="Use a local Qwen MTP service started with --thinking")
    mode.add_argument("--cells", type=Path, help="JSON list of bounded Python cells")
    parser.add_argument("--replay-teacher", action="store_true", help="Use teacher observations and tools with --cells")
    parser.add_argument("--sku", default="Coke375", help="RetailMJCF SKU or random")
    parser.add_argument("--scene-seed", type=int, default=0)
    parser.add_argument("--upper-z", type=float, default=0.92, help="Upper shelf height in metres (0.90 to 1.22)")
    parser.add_argument("--simulate", choices=FEATURES, action="append", default=[])
    parser.add_argument(
        "--optical-backend",
        choices=("cuda_ad_rgb", "scalar_rgb", "mujoco"),
        default="cuda_ad_rgb",
        help="Student RGB backend (default: CUDA Mitsuba with OptiX)",
    )
    parser.add_argument("--optical-spp", type=int, default=8)
    parser.add_argument("--drive", type=Path)
    parser.add_argument("--episode-seed", type=int, help="Reproduce the base, SKU draw and public shelf half")
    parser.add_argument("--slot-y-mm", type=float, help="Designated-point diagnostic only, Y in [-160, 160] mm")
    parser.add_argument("--registration-mm", type=float, default=0, help="Inject a shelf depth calibration bias")
    parser.add_argument("--demo", type=Path, help="Registered HEI trajectory JSON")
    parser.add_argument("--history", type=Path, help="Archived run for read-only measured trajectory queries")
    parser.add_argument("--navigation-config", type=Path, help="Map JSON with initial=null for sensor experiments")
    parser.add_argument(
        "--navigation-replay", type=Path, help="Replay navigation.jsonl with --cells and --navigation-config"
    )
    parser.add_argument("--memory", type=Path, help="Numeric corrections for the explicit script control")
    parser.add_argument("--develop", action="store_true", help="Allow independent retest and publication")
    args = parser.parse_args()
    if not (args.sensor_survey or args.cells or args.script):
        parser.error("Online restocking requires --sensor-survey and --navigation-config")
    if args.sensor_survey:
        if not args.navigation_config or args.script or args.replay_teacher:
            parser.error("--sensor-survey requires --navigation-config and student controls")
        if args.history or args.demo or args.memory or args.develop:
            parser.error("Legacy recordings and script memory are offline only")
        args.simulate.extend(("wheels", "bus"))
    if not args.script and (args.memory or args.develop):
        parser.error("--memory and --develop require --script")
    if args.thinking and (args.cells or args.script):
        parser.error("--thinking requires online Qwen")
    if args.replay_teacher and args.cells is None:
        parser.error("--replay-teacher requires --cells")
    if args.script and args.inference_physics:
        parser.error("--inference-physics requires a model or recorded turns")
    if args.navigation_replay and not (args.navigation_config and args.cells):
        parser.error("--navigation-replay requires --cells and --navigation-config")
    if args.navigation_config and (args.script or args.replay_teacher):
        parser.error("Navigation requires student controls")
    if args.navigation_config and not args.sensor_survey and args.episode_seed is None:
        parser.error("Offline controlled replay requires the original --episode-seed")
    cells = None
    if args.cells:
        cells = json.loads(args.cells.read_text())
        if not args.inference_physics and (
            not isinstance(cells, list) or not all(isinstance(code, str) for code in cells)
        ):
            parser.error("Expected a JSON list of code strings")
    refs = load_segments(args.demo) if args.demo else {}
    history = None
    if args.history is not None:
        from .restocking.history import TrajectoryHistory

        history = TrajectoryHistory(args.history)
    sim = RestockStation(
        drive=Drive.load(args.drive),
        features=args.simulate,
        optical_spp=args.optical_spp,
        optical_backend=args.optical_backend,
        episode_seed=args.episode_seed,
        sku=args.sku,
        scene_seed=args.scene_seed,
        upper_z=args.upper_z,
        slot_y=args.slot_y_mm / 1000 if args.slot_y_mm is not None else None,
        registration=args.registration_mm / 1000,
        demos=refs,
        trajectory_history=history,
    )
    report = run(
        sim,
        args.out,
        cells=cells,
        script=args.script,
        memory=args.memory,
        develop=args.develop,
        sensor_survey=args.sensor_survey,
        replay_teacher=args.replay_teacher,
        port=args.port,
        segment_port=args.segment_port,
        sku_port=args.sku_port,
        thinking=args.thinking,
        inference_physics=args.inference_physics,
        navigation_config=args.navigation_config,
        navigation_replay=args.navigation_replay,
    )
    print(json.dumps(report, allow_nan=False))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
