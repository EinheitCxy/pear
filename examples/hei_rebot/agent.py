"""One causal program-and-receipt interface for teacher, student and evaluation."""

import json

from .ari import CAMERAS, STOCK_PROMPT, VISION_PROMPT, png
from .ari.dispatch import execute_cell
from .backend import Bridge
from .cells import Cells

SYSTEM = """Control HEI ReBot Lift with fixed chassis and lift. Respond only with a JSON object
containing one code string. Write short Python cells using named arguments on robo.
Locals persist. Assign one name per statement. Index lists by integer, no slicing. Use move_delta for vertical motion. No imports, functions, print, or tools outside this API. When any operation fails,
the cell stops; inspect the receipt and new images before retrying. You see front, left and right
wrist RGB. Axes in metres: +x forward, +y left, +z up. Arm is 'left' or 'right'.
robo.ground(query='red cube',camera='front') returns a dict with xyz (top center in metres).
The calibrated station recognizes 'blue cube', 'red cube' and 'yellow target'. Visibility is required.
robo.move_pose(arm=...,xyz=[x,y,z]) moves the finger pad center in world coordinates. Alternatively
target={'query':..., 'camera':'front','offset_xyz':[dx,dy,dz]} grounds and offsets the visible surface.
Optional quaternion_xyzw. robo.move_delta(arm=...,dxyz=[dx,dy,dz]) translates by a world delta,
optional rotation_vector_world in radians. Both hold orientation and grip by default.
robo.set_gripper(arm=...,gripper=1,steps=55) closes; -1 opens, 0 holds. Measured motor range -4.5 open to 0 closed.
robo.finish(status='success',summary='...') only after seeing placement and release in NEW images.
Write a factual English summary without salutations. Use status='stuck' if unable to proceed. A motion receipt alone never proves success.
First cell: locate both task surfaces with ground before occlusion. Next cell: approach, descend,
close and lift. Inspect images before transporting. Next cell: transport, lower, open, retract,
then keep open for 50 steps to settle. Inspect before finish. Use the measured and grounded XY.
Station calibration: horizontal travel z=0.905, grip z=0.821, release z=0.823.
Keep fingers vertical. Lift to travel height before carrying. Fixed budget 500 ticks.
A pose/delta takes at least 42 ticks. Use the selected arm for all movement."""


RETAIL_SYSTEM = """Control the selected HEI arm in simulation. Return JSON with one code string.
Use only named robo calls in bounded Python. Locals persist. A failed operation stops its cell.
Use world XYZ in metres, x forward, y left, z up. robo.move_pose(arm=...,xyz=[x,y,z],quaternion_xyzw=...)
holds orientation if omitted. robo.move_delta(arm=...,dxyz=[dx,dy,dz]) translates the gripper.
robo.set_gripper(arm=...,gripper=1) closes, -1 opens. robo.finish(status="success",summary="...") or status="stuck"
ends the episode. A claim does not prove task success. No pick or place macros, no suction."""
MOBILE_PROMPT = """robo.move_base(dx=0,dy=0,dyaw=0) uses world deltas in metres and radians (up to 0.5 m and pi/2).
robo.set_lift(height_mm=-100) uses an absolute target in [-700,0] mm.
Inspection sites are calibrated at the initial viewing pose only. Observe again after moving."""


class Agent:
    def __init__(self, sim, experience=None, *, segment=None, privileged=False, capture=None):
        self.sim = sim
        self.bridge = Bridge(
            sim, experience.manager if experience else None, segment=segment, privileged=privileged, capture=capture
        )
        self.notes = experience.read() if experience else ""
        self.cells = Cells(self.bridge.tools)
        self.history = []
        self.decisions = getattr(self.bridge.restock, "decisions", None)
        if self.bridge.student:
            from .restocking.context import EpisodeContext

            self.episode_context = EpisodeContext()
        if self.decisions:
            from .restocking.decision import GRASP_PROMPT, HISTORY_PROMPT, PROMPT, student_prompt

            grasps = "propose_grasps" in self.cells.tools
            if self.bridge.student:
                from .evaluation.order import OrderScore

                self.system = student_prompt(grasps=grasps)
                self.decisions.order_score = OrderScore(sim, self.bridge.student.plan["side"])
            else:
                self.system = PROMPT + "\n" + HISTORY_PROMPT
                if grasps:
                    self.system += "\n" + GRASP_PROMPT
            return
        rules = [
            SYSTEM if "ground" in self.cells.tools else RETAIL_SYSTEM,
            VISION_PROMPT,
            "image returns frame_id. Pass it with the same camera to segment or show to reuse that snapshot. Only the last capture per camera persists.",
            "robo.home(arm=...) returns that arm to its starting joints, retaining gripper command.",
        ]
        if "ground" in self.cells.tools:
            rules.append("robo.locate(query=...) uses the same front RGB table calibration as ground.")
        if "move_base" in self.cells.tools:
            rules.append(MOBILE_PROMPT)
        if "execute_segment" in self.cells.tools:
            rules.append(sim.policy_prompt)
        if "scan_sku" in self.cells.tools:
            rules.append(
                STOCK_PROMPT.replace("the whole carton", "the live front view, which may not include the carton")
            )
        self.system = "\n".join(rules)

    def observe_cameras(self):
        views = self.bridge.views
        return [views.snapshot(cam).rgb if self.bridge.student else self.sim.rgb(cam) for cam in CAMERAS]

    def request(self):
        system = self.system
        if self.bridge.student:
            task = self.bridge.student.order
            robot = self.bridge.student.state()
        else:
            task = self.sim.task
            robot = self.sim.state()
        prior = self.history
        if self.decisions:
            prior = self.decisions.prior(self.history)
        if self.decisions and not self.bridge.student:
            robot = dict(
                ticks=self.sim.ticks,
                lift_mm=round(robot["measured"][-1], 2),
                base_xyyaw=[round(x, 5) for x in robot["base_xyyaw"]],
                left_tcp_mm=[round(x * 1000, 2) for x in robot["arms"]["left"]["xyz"]],
                right_tcp_mm=[round(x * 1000, 2) for x in robot["arms"]["right"]["xyz"]],
                restock=robot["restock"],
            )
        images = [png(image) for image in self.observe_cameras()]
        payload = dict(task=task, robot=robot, prior=prior, reviewed_notes="" if self.bridge.student else self.notes)
        if self.bridge.student:
            from .restocking.context import measurement_note
            from .restocking.odometry import gripper_gap_mm
            from .robot.arm_fk import arm_fk

            payload["depth_sources"] = self.bridge.views.depth_sources
            sensors = dict(
                cameras={cam: self.bridge.views.frames[cam][1].camera_info() for cam in CAMERAS},
                base_from_start_m_rad=self.bridge.student.odometry.read(robot["ticks"]),
                gripper_gap_mm=gripper_gap_mm(robot),
                arm_fk=arm_fk(robot, self.bridge.views.frames["front"][1].world_from_camera),
            )
            payload["sensors"] = sensors
            payload["episode_context"] = self.episode_context.observe(images, robot, sensors)
        text = json.dumps(payload, allow_nan=False, separators=(",", ":") if self.decisions else None)
        blocks = [dict(type="text", text=text)]
        for cam, image in zip(CAMERAS, images, strict=True):
            blocks.extend([dict(type="text", text=cam), dict(type="image", image=image)])
        self.bridge.views.attach(blocks)
        if self.bridge.student:
            note = measurement_note(payload, self.history)
            if note:
                blocks.append(note)
        return dict(messages=[dict(role="system", content=system), dict(role="user", content=blocks)], max_tokens=512)

    def execute(self, code):
        if self.sim.claim is not None:
            raise ValueError("Episode ended")
        receipt = execute_cell(
            self.cells, code, self.bridge.call, stop_on_finish=True, archive_calls=self.decisions is not None
        )
        self.history.append(dict(code=code, feedback=receipt))
        if self.bridge.student:
            self.episode_context.record(self.history[-1])
        return receipt

    @property
    def physical_success(self):
        if self.bridge.student:
            return self.decisions.order_score.result()["success"]
        return self.sim.success

    @property
    def success(self):
        return self.sim.claim == "success" and self.physical_success
