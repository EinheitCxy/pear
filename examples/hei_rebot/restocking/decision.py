"""Online action advice, free controls and evidence visible to the code policy."""

import numpy as np
from rpent.code_policy.feedback import project_call_results

from ..ari.prompts import OBSERVE_PROMPT
from .context import VERTICAL_GRASP_SPAN_MM

GRASP_CHOICE_PROMPT = """Use CAD for a known upright product with an accurately located bottom centre.
A box may also be available. In that case still pass sku and bottom_xyz.
Prefer front RGB-D for tilted, fallen or unknown bottles and cans. Recheck the axis
after a drop even if the SKU is known. Never invent a SKU or bottom_xyz."""

GRASP_PROMPT = f"""robo.propose_grasps(sku=...,bottom_xyz=[x,y,z],approach="auto",top_k=3) ranks CAD grasps
for an upright package given your estimate of its bottom centre in world metres. Optional approach "top" or "side",
yaw_rad and obstacles as [xmin,ymin,zmin,xmax,ymax,zmax] boxes. It does not find the object or move.
passed/total tests the grasp on the package only. For a vertical top grasp on level ground the
nominal horizontal mount-to-pad distance is at most {VERTICAL_GRASP_SPAN_MM / 1000:g} m even before joint limits. Compare
each mount_xyz with the candidate in world XY. The lift changes height, not horizontal span.
A shorter distance does not guarantee IK. You can choose a different viewpoint or matching item.
Use the original propose_grasps output as the source of truth for grasp geometry.
Request a proposal for the current target before grasping. Save the tool return in a
separate statement before indexing it. Read the actual variable name in recent code and
reuse it. Input fields prior and episode_context are not Python variables. Only use names
your cells assigned. Choose one candidate by index and keep it in g across cells. Read the
pose fields directly from g. Never rebuild g from numbers, even if all digits are visible.
Never mix candidates, retype rounded summaries, invent offsets or substitute a remembered pose.
If the result is unavailable, no candidate fits, the item moved or alignment is off,
reobserve and query again. Omitting quaternion_xyzw keeps the old wrist angle.
Example only if the current nonempty CAD result was saved as result and you chose index 0:
g = result["candidates"][0]
robo.move_pose(arm="left", xyz=g["pre_xyz"], quaternion_xyzw=g["quaternion_xyzw"])
Check alignment and clearance in the next view. If still aligned, use the same g:
robo.move_pose(arm="left", xyz=g["xyz"], quaternion_xyzw=g["quaternion_xyzw"])
contact_xyz is the intended midpoint between opposite pad contacts in world metres. Use xyz
as the move_pose target. Aim halfway up the straight sidewall of the cap or body. Centre the
bottle axis between the pads and touch both sides at the same height along that axis. Rims and sloping shoulders can
produce torque or squeeze the bottle out. Friction still has to support its weight.
recent keeps each candidate index, contact_xyz and width_mm (width_m times 1000). A single
proposal also retains xyz, quaternion_xyzw and pre_xyz. proposal_before_close records the
last single proposal before closing. It describes intended geometry, not measured contacts.
Verify the label, jaw alignment and gap with a small test lift. Compare gap_then with gap_now
and the wrist view during transport. A shrinking gap or a shifting bottle can signal slip
even while the fingers remain apart. A similar width alone can also be an obstruction."""

DEPTH_GRASP_PROMPT = """Choose one of the two calls below for the CURRENT target. Here h is a current front
find_object result and obj is the match you selected, for example obj = h["objects"][0].
Known upright item with a reliable bottom_xyz in world metres: use the CAD call.
result = robo.propose_grasps(sku=obj["sku"], bottom_xyz=obj["bottom_xyz"], top_k=3)
Tilted, fallen, unknown, or no reliable upright fit: use the front RGB-D call.
result = robo.propose_grasps(frame_id=h["frame_id"], box_xyxy=obj["box_xyxy"], top_k=3)
Never pass None for bottom_xyz. The tight front box must enclose ONE bottle or can.
For a manual box on the current front image, use f = robo.pixel_to_world(camera="front", pixel_xy=[u,v])
at its centre. Pass f["frame_id"] and that box in the same cell. Do not recapture between selection and fit.
Do not mix with sku, bottom_xyz, yaw_rad, obstacles or approach. Optional arm="left" or "right".
The tool fits a cylindrical band, screens visible open-jaw clearance and estimates sequential
pre-grasp and closing IK. axis_xyz is an unsigned axis, fit_residual_mm measures surface fit.
Use the same original-candidate rule for RGB-D. Pass arm=g["arm"] in both move_pose calls.
Top follows the estimated axis, side crosses it. Centre both contacts at the same position
along that axis, even when tilted. Inspect the wrist, support and occluded space. This cannot prove a clear
arm path, identify the product or predict grip strength. If count is zero, inspect reason and
reobserve as needed. Frames expire on motion or recapture. Proposals never move the robot."""

HISTORY_PROMPT = """You decide each action from the current images and robot feedback. Write the actual commands yourself.
Optional h=robo.recall(segment="move_arm",arm="left") reads a recorded trajectory from a previous run.
Use the recorded stage name (move_arm for move_pose/move_delta/home, move_base, set_lift, set_gripper,
or a named phase such as insert). A miss returns None. Check with if h is not None before indexing.
A hit contains source, run, receipt_id, episode_success and measured keyframes. Historical motion may
have failed. It never moves the robot or sets action parameters. Compare with the current observation."""

STUDENT_PROMPT = """Control HEI ReBot Lift. Respond only with a JSON object containing one code string.
Use short Python cells with named robo arguments, assignments, indexing and if. Locals persist.
Use + - * / for arithmetic. No imports, math functions, powers or f-strings.
Use block if statements and dict indexing. Inline conditionals and .get() are unsupported.
Use print(plan) or print(robo.get_planogram()) to inspect a value. get_planogram takes no arguments.
Read prior for the last cell's receipts and episode_context for the last six cells and the planogram
once queried. unchanged_observations counts consecutive repeats of all three RGB views and motor
readings and targets. turns_without_motion_call counts cells since a motion command or the start.
If queries repeat with no new evidence, consider changing viewpoint to see the floor carton.
Start cells with short Python comments "# hypothesis: ..." and "# pending: ..." to keep your
current interpretation and unfinished goal across turns. Keep pending for the goal, not a fixed
route. Revise the hypothesis when measured travel or the next image contradicts it.
model_notes are your earlier beliefs only. exploration lists recent distinct base/lift views,
observation counts and past search findings. Check frame and turn again before acting on old hints.
Check any remembered claim against last_search at that heading. An elevated match or empty
search gives no evidence that a floor carton was found there. A new hypothesis can be wrong.
Each view uses relative XY, heading in degrees from start and measured lift. Repeatedly returning
to one view may miss objects below the frame. Consider changing height or translating sideways.
unseen_bearings_deg samples headings outside recent front fields of view at this position and lift.
These are absolute bearings relative to your start. dyaw is an incremental rotation in radians.
Two half-turns return to the same heading. Coverage cannot rule out occlusion or a low blind spot.
Recheck geometry after motion. Shelf products are not the source.
New front and wrist RGB images arrive after each cell. Fulfil the order with any one matching
item from the floor carton. Check the label and size. Move to look again if the carton is out of view.
robo.get_planogram() reads the requested shelf, level, depth and side. Left and right are relative
to the centre of the shelf as you face it, independent of the camera crop. Choose a vacant spot
in that region from current images. Price tags do not identify products. Do not displace other items.
robo.find_object(query="<exact SKU>",camera="front") returns count and objects (0 to 3 RGB
hints). Check box_xyxy in RGB. A hint may be wrong. Choose the item yourself. For upright packages,
center_xyz and bottom_xyz are estimates in world metres or None. Check bottom_xyz before using it.
SAM 3.1 proposes visible regions from the requested product description. Its order reflects
text relevance, not a verified SKU. A similar brand or a different size may score higher.
Use the cap, label, package height and surrounding box in RGB and depth to identify the item.
An adjacent item has a different position. Revisit earlier evidence.
If a partial bottle has cap_patch_xyz, it is the measured centre of a cap-shaped upper
surface in world metres. It can be another product. Confirm the actual cap and label in RGB.
Only if it is the upright item, a bottom estimate uses the same X,Y and cap Z minus
task.package_height_m. This is a hypothesis when the side wall fit is missing.
support_hint uses height above the floor only. One possible_floor_carton fit is shown first
when available. A low shelf or a different SKU can match the geometry. Confirm
the box walls and the item in RGB. visible_z_m is the visible region's 10th–90th percentile,
not a bottle bottom. "elevated" describes visible pixels. "unknown" means insufficient evidence.
robo.pixel_to_world(camera="front",pixel_xy=[u,v]) measures the visible surface on the full image,
origin top left. world_xyz is in metres or None. A surface point does not certify an empty space.
recent keeps past pixel measurements as surface_m with their capture ticks. Recheck after motion.
Check depth_sources for each view. By default front has simulated RGB-D, left_wrist and right_wrist
are RGB only. A source of "none" still supports 2D boxes. Use wrist RGB to inspect grip and alignment.
Compare left_wrist and right_wrist separately. A hand can occupy the bottom centre of its own wrist view.
Look for a cardboard rim around bottles below the shelves, even at the edges of a view.
Name the camera and the visible cue in your hypothesis. Keep an uncertain sighting tentative.
For no_depth, select the item or pixel again in a depth view. Never reuse pixels across cameras.
Similar labels can occur on different sizes. Compare an upright bottle's cap height above its
support with task.package_height_m from the catalog. A label pixel is on the near wall, not the
cap or bottle axis. Even a good geometry fit on the shelf can be the wrong source.
Both use the last exposure of that camera. Read depth_source and capture_tick. Motion expires frames.
robo.image takes a new frame. Optional frame_id binds either query or show to that exact capture.
Depth spread and fit residual measure consistency only. A missing uncertainty is not zero.
State includes measured and target motor values in names order.
Use sensors.cameras width and height for full-frame pixels. show ends may equal width and height
but cannot exceed them. fov_deg is horizontal then vertical, null if uncalibrated.
The front camera rides on the lift. More negative height_mm lowers it. In floor_view, forward_xy
is the current viewing direction in world XY, height_m is camera height. bottom_ray_m is the
horizontal distance to where the bottom centre ray would meet the floor without occlusion.
Closer floor can be below frame. low_surface_m is the 5th percentile visible height from depth.
Compare it across views. If only high surfaces were visible, that direction's floor remains unverified.
A crop cannot reveal anything outside the frame. Use changed views to test your hypothesis.
base_from_start_m_rad is integrated [x,y,yaw] relative to the start, not a world position.
For move_base read tracking.requested, measured and error (requested minus measured) in [m,m,rad].
For set_lift tracking gives changes in mm. Null means unavailable. "moved" only means execution
ended. Check actual travel before repeating a command. Turning does not rotate the world axes.
For arm motions tracking gives motor changes in radians (six joints then gripper), not XYZ.
set_gripper reports only the gripper. Requested is motor target minus the starting reading.
sensors.arm_fk uses arm encoders, front calibration and robot geometry. When available, mount_xyz
and pad_xyz estimate the arm mount and finger pad centre in world metres. approach_axis points
toward the fingertips. target_error_mm is target minus measured pad XYZ at the current mount.
episode_context.last_reach_mm compares a single move_pose or move_delta with measured world XYZ
travel between views, including mount motion and any waiting. Error = requested minus measured.
episode_context.since_close_mm tracks each hand from the first view after closing until reopening.
Repeating the close command keeps the original measurement.
Compare gap_then, gap_now and pad_travel (net world XYZ displacement in mm). A stable nonzero
gap with a bottle between the fingers after rising supports a grasp. Other bottles can remain
in the carton. A near-zero gap can indicate an empty grip. The wrist camera moves with the hand.
Check front and wrist views together before deciding to regrasp. Old bottle coordinates may be stale.
Check the position, orientation and error before assuming the hand reached a grasp pose.
Arm and gripper angles are radians, lift is mm. A commanded closure alone cannot confirm a grasp.
World +z is up. Arm is "left" or "right".
robo.move_base(dx=0,dy=0,dyaw=0) takes world deltas in metres and radians, even after turning.
To drive forward by d metres, read floor_view.forward_xy=[fx,fy] when available and use
dx=d*fx, dy=d*fy with actual numbers. To move toward a measured point, compare its world XY
with the current arm mount_xyz. Recheck the direction after motion.
robo.set_lift(height_mm=-100) takes an absolute height in [-700,0] mm.
The lift carries BOTH arm mounts and the front camera together. Raising height_mm toward 0
moves them up while keeping arm and gripper commands. A move_delta changes the arm alone.
An unreachable arm pose can still be reachable after changing the mount height. Check actual travel.
robo.move_delta(arm="left",dxyz=[x,y,z]) moves by a world delta in metres.
robo.move_pose(arm="left",xyz=[x,y,z]) targets the finger pad centre in world metres.
Both preserve grip and orientation by default. Optional pose rotation uses quaternion_xyzw.
robo.home(arm="left") returns to the initial joints with the same grip.
robo.set_gripper(arm="left",gripper=1) closes, -1 opens and 0 holds.
The measured gripper.pos ranges from -4.5 rad open to 0 rad closed. sensors.gripper_gap_mm
estimates finger separation from measured and target angles (0 closed, 72 open). Check the selected
hand before approach. Closing a hand already at 0 rad adds no travel. Use the open fingers
to straddle the chosen bottle, then look for the bottle moving with the hand on a test lift.
Inspect the current views after motion. Use robo.finish(status="success",summary="...") when the requested
item is visibly released, upright and stable at the destination. Use status="stuck" if unable to continue."""


def student_prompt(*, grasps):
    parts = [STUDENT_PROMPT, OBSERVE_PROMPT, HISTORY_PROMPT]
    if grasps:
        parts.extend([GRASP_CHOICE_PROMPT, GRASP_PROMPT, DEPTH_GRASP_PROMPT])
    return "\n".join(parts)


PROMPT = """Control HEI ReBot Lift in MuJoCo. Inspect the three RGB views and privileged measurements each turn.
Return JSON with one code string. Write a short Python cell starting with a # comment about visible evidence.
You may combine motions. New images arrive after your cell returns. Only named robo calls, assignments, indexing, if.
Segment names are STRING ARGUMENTS to robo.tune_segment. No segment is a callable function.
Specify your own segment reference, speed_scale and offset_xyz in metres.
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
chosen segment. Select the parameters based on current evidence.
# brief assessment of current evidence
name = "settle"
p = robo.tune_segment(segment=name, reference="script", speed_scale=1.0, offset_xyz=[0,0,0])
if p["status"] == "ready":
    r = robo.execute_segment(plan_id=p["plan_id"])
Use tune_segment and execute_segment for named motions. Calls like robo.settle() or robo.insert() do not exist.
Compare the most recent measurements with the task goal before claiming success.
After withdrawal, inspect last_500ms and decide whether to finish or continue. A receipt alone does not prove placement."""


class Decisions:
    def __init__(self):
        self.completed = []
        self.order_score = None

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
        """Keep the previous cell's bounded RPent receipts in execution order."""
        if not history:
            return []
        turn = history[-1]
        feedback = turn["feedback"]
        # A fresh state accompanies every request. Avoid duplicating old snapshots.
        calls, seen = [], set()
        for call in feedback.get("call_results", []):
            if call["tool"] == "state":
                continue
            if call["tool"] == "find_object" and call["result"].get("hint_only"):
                # sku repeats the query used to fit geometry. Keep it in the raw
                # ARI result, but avoid labelling every box as a positive match.
                result = call["result"]
                objects = [{k: v for k, v in obj.items() if k != "sku"} for obj in result["objects"]]
                call = dict(call, result=dict(result, objects=objects))
            if call["tool"] == "recall":
                args = call["arguments"]
                query = args["segment"], args.get("arm")
                if query in seen:
                    continue
                seen.add(query)
            calls.append(call)
        rows, omitted = project_call_results(calls)
        if omitted:
            rows.insert(0, dict(omitted_call_results=omitted))
        if feedback.get("stdout") and not feedback.get("call_results"):
            rows.append(dict(printed=feedback["stdout"][:512]))
        if feedback.get("exception"):
            rows.append(dict(code=turn["code"][:300], exception=str(feedback["exception"])[:180]))
        return rows
