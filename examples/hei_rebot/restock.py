"""Run an HEI simulation with a live policy, saved policy cells or a diagnostic script."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .agent import Agent
from .restocking import RestockStation
from .restocking.motion import STAGES
from .restocking.online import interact, model_policy
from .robot.gripper import Drive
from .stt import load_segments, save_segments


def example_cells(demos):
    """A deterministic code policy. Each decision uses only the public ARI."""
    for name in STAGES:
        source = "demo" if name in demos else "script"
        code = f'''h = robo.recall(segment="{name}")
p = robo.tune_segment(segment="{name}", reference="{source}", speed_scale=h["speed_scale"], offset_xyz=h["offset_xyz"])
if p["status"] == "ready":
    r = robo.execute_segment(plan_id=p["plan_id"])
else:
    robo.finish(status="stuck",summary=p["reason"])'''
        if name == "insert":
            code += f'''
if r["reason"] == "misaligned":
    v = h["offset_xyz"]
    d = r["correction_xyz"]
    p = robo.tune_segment(segment="insert",reference="{source}",offset_xyz=[v[0]+d[0],v[1]+d[1],0])
    if p["status"] == "ready":
        r = robo.execute_segment(plan_id=p["plan_id"])'''
        if name == "lower":
            code += f'''
if r["status"] == "uncertain":
    p = robo.tune_segment(segment="lower",reference="{source}",offset_xyz=[0,0,h["offset_xyz"][2]-0.003])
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


def run(sim, out, *, cells=None, script=False, teacher_data=False, teacher_sft=False, replay_teacher=False, port=5599):
    """Run local Qwen unless explicitly collecting teacher data or replaying cells."""
    if sum((cells is not None, script, teacher_data, teacher_sft)) > 1:
        raise ValueError("Select only one controller")
    if replay_teacher and cells is None:
        raise ValueError("Teacher replay requires saved cells")
    out.mkdir(parents=True, exist_ok=False)
    try:
        _write(out / "episode.json", sim.episode)
        online = cells is None and not script
        if not script:
            sim.start_decisions()
        privileged = teacher_data or script or replay_teacher
        agent = Agent(sim, privileged=privileged)
        error = reason = model = None
        if online:
            controller = "astra_student_tools" if teacher_sft else "astra_teacher" if teacher_data else "qwen"
            try:
                policy = model_policy(out, teacher_data=teacher_data or teacher_sft, port=port)
                model = policy.model if teacher_data or teacher_sft else policy.health
                reason = interact(agent, policy, out)
            except (Exception, KeyboardInterrupt) as exc:
                # Archive partial evidence and propagate the original failure. Never switch controllers.
                error = exc
                reason = f"{type(exc).__name__}: {exc}"
        else:
            controller = "example" if script else "saved_cells"
            for code in example_cells(sim.demos) if script else cells:
                if sim.claim is not None or sim.failure:
                    break
                if not script:
                    # Consume the previous turn's focus as Agent.request does, without rendering new RGB.
                    agent.bridge.views.attach([])
                agent.execute(code)
        ledger = agent.bridge.ledger
        sim.log.save(out)
        report = dict(
            **sim.log.summary(),
            success=agent.success,
            claim=sim.claim,
            stage=sim.stage,
            reason=reason or sim.failure,
            controller=controller,
            model=model,
            physical_success=sim.success,
            claim_matches_physics=(sim.claim == "success") == sim.success if sim.checks and sim.claim else None,
            privileged=privileged,
            grasp_assist=False,
            gripper_drive=sim.drive.describe(),
            mujoco=mj.__version__,
            object=sim.objects[sim.obj],
            mass_kg=float(sim.model.body_mass[sim.obj]),
            scene="supermarket",
            retail_pet=True,
            seed=sim.episode.get("scene_seed", 0),
            episode=sim.episode,
            slot_z_m=sim.slot_z,
            slot=sim.slot.tolist(),
            registration_m=sim.registration,
            steps=sim.ticks,
            ledger_steps=ledger.env_steps(),
            elapsed_s=sim.data.time,
            cells=len(agent.history),
            max_lift_m=sim.max_lift,
            peak_external_force_n=sim.peak_external_force,
            min_clearance_m=sim.clearance if sim.ticks else None,
            neighbor_shift_m=float(np.linalg.norm(sim.data.xpos[sim.neighbors] - sim.origins, axis=1).max()),
            checks=sim.checks,
            tail_peak=getattr(sim, "tail_peak", None),
            final=sim._measurements(),
            corrections=sim.corrections,
            timeline=sim.timeline,
            contact_counts=sim.contact_counts,
            fixture_overlap_steps=sim.overlap_steps,
            fixture_contact_steps=sim.fixture_contact_steps,
            other_pad_steps=sim.other_pad_steps,
            driver_profile="hei-sdk-v1",
        )
        _write(out / "report.json", report)
        _write(out / "events.json", sim.events_log)
        _write(out / "turns.json", agent.history)
        _write(out / "ledger.json", [entry.to_dict() for entry in ledger])
        np.savetxt(
            out / "trace.csv",
            sim.traces,
            delimiter=",",
            header="seconds,x,y,yaw,lift,q1,q2,q3,q4,q5,q6,opening,obj_x,obj_y,obj_z,pads,supported,peak_external_force_n",
        )
        np.savez_compressed(
            out / "controls.npz",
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
        _write(out / "memory.json", sim.memory.finish(agent.success, publish=error is None))
        if error is not None:
            raise error
        if teacher_sft and agent.success:
            from .restocking.samples import export_verified

            export_verified(out)
        return report
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--teacher-data", action="store_true", help="Collect teacher trajectories with GPT-6.3-Astra")
    mode.add_argument(
        "--teacher-sft", action="store_true", help="Collect Astra with only student observations and tools"
    )
    mode.add_argument("--script", action="store_true", help="Offline deterministic control")
    parser.add_argument("--port", type=int, default=5599, help="Local Qwen MTP-3 port")
    mode.add_argument("--cells", type=Path, help="JSON list of bounded Python cells")
    parser.add_argument("--replay-teacher", action="store_true", help="Use teacher observations and tools with --cells")
    parser.add_argument("--sku", default="Coke375", help="RetailMJCF SKU or random")
    parser.add_argument("--scene-seed", type=int, default=0)
    parser.add_argument("--upper-z", type=float, default=0.92, help="Upper shelf height in metres (0.90 to 1.22)")
    parser.add_argument("--drive", type=Path)
    parser.add_argument("--episode-seed", type=int, help="Replay the same base, carton bottle and middle shelf target")
    parser.add_argument("--slot-y-mm", type=float, help="Override the sampled middle shelf Y in [-160, 160] mm")
    parser.add_argument("--registration-mm", type=float, default=0, help="Inject a shelf depth calibration bias")
    parser.add_argument("--demo", type=Path, help="Registered HEI trajectory JSON")
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--develop", action="store_true", help="Allow independent retest and publication")
    args = parser.parse_args()
    if args.replay_teacher and args.cells is None:
        parser.error("--replay-teacher requires --cells")
    cells = None
    if args.cells:
        cells = json.loads(args.cells.read_text())
        if not isinstance(cells, list) or not all(isinstance(code, str) for code in cells):
            parser.error("Expected a JSON list of code strings")
    refs = load_segments(args.demo) if args.demo else {}
    sim = RestockStation(
        drive=Drive.load(args.drive),
        episode_seed=args.episode_seed,
        sku=args.sku,
        scene_seed=args.scene_seed,
        upper_z=args.upper_z,
        slot_y=args.slot_y_mm / 1000 if args.slot_y_mm is not None else None,
        registration=args.registration_mm / 1000,
        memory=args.memory,
        develop=args.develop,
        demos=refs,
    )
    report = run(
        sim,
        args.out,
        cells=cells,
        script=args.script,
        teacher_data=args.teacher_data,
        teacher_sft=args.teacher_sft,
        replay_teacher=args.replay_teacher,
        port=args.port,
    )
    print(json.dumps(report, allow_nan=False))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
