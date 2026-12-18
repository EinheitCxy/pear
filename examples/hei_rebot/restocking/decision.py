"""Online action advice, free controls and evidence visible to the code policy."""

import numpy as np

GRASP_PROMPT = """robo.propose_grasps(sku=...,bottom_xyz=[x,y,z],approach="auto",top_k=3) ranks CAD grasps
for a supplied estimate of the package bottom centre in world metres. Optional approach "top" or "side",
yaw_rad and obstacles as [xmin,ymin,zmin,xmax,ymax,zmax] boxes. It does not find the object or move.
When count > 0, choose g from candidates by index. Use g["pre_xyz"] then g["xyz"] with
quaternion_xyzw=g["quaternion_xyzw"] in separate move_pose calls. Check visibility and clearance,
close with set_gripper and verify the lift with new images. Re-estimate after a miss."""

STUDENT_PROMPT = """Control HEI ReBot Lift. Respond only with a JSON object containing one code string.
Use short Python cells with named robo arguments, assignments, indexing and if. Locals persist.
New front and wrist RGB images arrive after each cell. Use them to identify the requested package,
its surroundings and the destination. State includes measured and target motor values in names order.
Arm and gripper angles are radians, lift is mm. A commanded closure alone cannot confirm a grasp.
World axes are +x forward, +y left, +z up. Arm is "left" or "right".
robo.move_base(dx=0,dy=0,dyaw=0) takes world deltas in metres and radians.
robo.set_lift(height_mm=-100) takes an absolute height in [-700,0] mm.
robo.move_delta(arm="left",dxyz=[x,y,z]) moves by a world delta in metres.
robo.move_pose(arm="left",xyz=[x,y,z]) targets the finger pad centre in world metres.
Both preserve grip and orientation by default. Optional pose rotation uses quaternion_xyzw.
robo.home(arm="left") returns to the initial joints with the same grip.
robo.set_gripper(arm="left",gripper=1) closes, -1 opens and 0 holds.
Inspect the current views after motion. Use robo.finish(status="success",summary="...") when the requested
item is visibly released, upright and stable at the destination. Use status="stuck" if unable to continue."""


def student_task(sim):
    """Only work-order fields, independent of live object poses and scoring."""
    row, column = divmod(sim.source_index, 4)
    x, y = sim.slot
    return (
        f"Move {sim.sku} from floor carton row {row + 1}, column {column + 1} "
        f"(3 rows along +x, 4 columns along -y, counted from 1) to the middle shelf "
        f"at world XY [{x:g}, {y:g}] metres."
    )


PROMPT = """Control HEI ReBot Lift in MuJoCo. Inspect the three RGB views and privileged measurements each turn.
Return JSON with one code string. Write a short Python cell starting with a # comment about visible evidence.
You may combine motions. New images arrive after your cell returns. Only named robo calls, assignments, indexing, if.
Segment names are STRING ARGUMENTS to robo.tune_segment. No segment is a callable function.
Hints are optional. Default reference="script" is a single trajectory, speed_scale=1, offset_xyz=[0,0,0] metres.
Registered demo and offsets only for clear_carton/align/insert (XY) and lower (Z). Limits ±0.030 m, speed 0.5-1.2.
World x forward, y left, z up. Measurements in mm. Inspect completed motions, last attempt and contacts.
completed describes past outcomes, not the current pose. Repeat any segment to realign from new observations.
Raw controls are independent of segment history. Either arm="left" or arm="right".
robo.move_base(dx=0,dy=0,dyaw=0) uses world metres and radians. robo.set_lift(height_mm=-100) in [-700,0].
robo.move_delta(arm="left",dxyz=[0,0,0]) translates by metres. robo.move_pose(arm="left",xyz=[x,y,z]) uses world metres.
robo.home(arm="left") returns the arm to its initial joints. Arm motion holds the current grip by default.
robo.set_gripper(arm="left",gripper=-1) opens, +1 closes, 0 holds. Releasing does not require shelf support.
Suggested sequence for named segments:
settle → base_x → base_y → ready → approach → descend → close → test_lift → clear → clear_carton → align → insert → lower → release.
Before descending compare left_tcp_mm XY to object_mm XY. Descend moves the lift only and cannot correct XY.
If the gripper is off-centre, approach above the neck first.
settle initializes contacts. base_x and base_y align the chassis in either order after settling.
ready sets lift, approach moves the left arm over the neck, descend moves the lift to -650 mm.
close grips at the current pose. For empty grip in carton, robo.set_gripper(arm="left",gripper=-1) reopens.
test_lift raises the lift. Compare object motion and finger contacts.
"clear" raises the tested grasp above the carton.
"clear_carton" is lateral travel to slot Y at clearance height.
"align" advances to shelf entrance X=300 mm when lateral travel is complete.
"insert" moves from shelf entrance to slot XY. Inspect XY after moving, even when the grip is secure.
"lower" sets down at the shelf after insertion. Aim for XY distance <=14 mm.
"release" opens and withdraws and measures the outcome.
If misaligned, choose a revised TOTAL offset or a raw action. robo.state() observes only.
Use robo.finish(status="success",summary="brief evidence") or status="stuck" to end the task.
Success needs continuous support without pad contact, upright cosine >0.98, XY distance <35 mm and peak
speeds <10 mm/s and <0.10 rad/s throughout the final 0.5 s. Use stuck any time you cannot proceed.

For named segments use this Python pattern in the code string. Change the value of name to your
chosen segment. You may replace hints with your own speed, reference or offset_xyz when adjusting.
# brief assessment of current evidence
name = "settle"
h = robo.recall(segment=name)
p = robo.tune_segment(segment=name, reference=h["reference"], speed_scale=h["speed_scale"], offset_xyz=h["offset_xyz"])
if p["status"] == "ready":
    r = robo.execute_segment(plan_id=p["plan_id"])
The only segment API is recall + tune_segment + execute_segment. Calls like robo.settle() or robo.insert() do not exist.
Compare the most recent measurements with the task goal before claiming success.
After withdrawal, inspect last_500ms and decide whether to finish or continue. A receipt alone does not prove placement."""


class Decisions:
    def __init__(self):
        self.completed = []

    def record(self, name, passed):
        if name == "release":
            return  # Do not disclose the independent terminal score.
        if not passed and name in self.completed:
            self.completed.remove(name)
        if passed and name not in self.completed:
            self.completed.append(name)

    def observation(self, sim):
        def mm(vector):
            return np.round(np.asarray(vector) * 1000, 2).tolist()

        velocity = sim.data.joint(sim.objects[sim.obj] + "_free").qvel
        facts = dict(
            privileged=True,
            completed=self.completed.copy(),
            object_mm=mm(sim.data.xpos[sim.obj]),
            slot_mm=[*mm(sim.slot), mm(sim.slot_z)],
            upright=round(float(sim.data.xmat[sim.obj, 8]), 6),
            speed_mm_s=round(float(np.linalg.norm(velocity[:3])) * 1000, 3),
            spin_rad_s=round(float(np.linalg.norm(velocity[3:])), 5),
            pads=sim.pad_count,
            right_pads=sim.right_pad_count,
            right_opening_mm=round(sim._measured_opening("right") * 1000, 2),
            slot_error_mm=round(float(np.linalg.norm(sim.data.xpos[sim.obj, :2] - sim.slot)) * 1000, 3),
            opening_mm=round(sim._measured_opening("left") * 1000, 2),
            shelf_support=bool(sim.supported),
            carton_support=bool(sim.in_carton),
            retries_used={k: v for k, v in sim.corrections.items() if k != "release"},
            demos=list(sim.demos),
            final_observation=bool(sim.checks),
        )
        if sim.events_log:
            event = sim.events_log[-1]
            facts["last_motion"] = {
                k: event[k]
                for k in (
                    "stage",
                    "arm",
                    "params",
                    "reference",
                    "executed_steps",
                    "overlap_steps",
                    "other_pad_steps",
                    "max_zero_pad_steps",
                )
            }
        if sim.stage != "release" and sim.stage in sim.retries:
            facts["last_motion"]["attempts"] = sim.retries[sim.stage]
            if sim.stage in ("clear_carton", "align", "insert", "lower"):
                facts["last_motion"]["offset_axes_m"] = "Z only" if sim.stage == "lower" else "XY only, Z must be 0"
        if len(sim.samples) == sim.samples.maxlen:
            window = np.asarray(sim.window_measurements)
            facts["last_500ms"] = dict(
                samples=len(window),
                shelf_contacts=sum(int(row[0]) for row in sim.samples),
                pad_contacts=sum(int(not row[1]) for row in sim.samples),
                min_upright=float(window[:, 0].min()),
                max_distance_mm=float(window[:, 1].max()) * 1000,
                peak_mm_s=float(max(row[4] for row in sim.samples)) * 1000,
                peak_rad_s=float(max(row[5] for row in sim.samples)),
            )
        return facts

    @staticmethod
    def prior(history):
        """Bound context even for cells that inspect multiple images or states."""
        if not history:
            return []
        turn = history[-1]
        feedback = turn["feedback"]
        row = {}
        if feedback.get("exception"):
            row["code"] = turn["code"][:300]
            row["exception"] = str(feedback["exception"])[:180]
        calls = feedback.get("call_results", [])
        if calls:
            call = calls[-1]
            row["tool"] = call["tool"]
            if "segment" in call["arguments"]:
                row["segment"] = call["arguments"]["segment"]
            fields = {"status", "reason", "executed_steps", "plan_id"}
            if call["tool"] == "recall":
                fields.update(("source", "version", "reference", "speed_scale", "offset_xyz"))
            elif call["tool"] == "propose_grasps":
                fields.update(("count", "candidates"))
            elif call["tool"] in {"move_pose", "move_delta", "set_gripper", "move_base", "set_lift", "home"}:
                row["arguments"] = call["arguments"]
            row["result"] = {k: v for k, v in call["result"].items() if k in fields}
        return [row]
