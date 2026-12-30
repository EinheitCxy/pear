"""Online action advice, free controls and evidence visible to the code policy."""

import json

import numpy as np
from rpent.code_policy.feedback import project_call_results

from ..ari.prompts import OBSERVE_PROMPT
from ..robot.arm_fk import PAD_SPAN_MM, VERTICAL_GRASP_SPAN_MM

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
A shorter distance does not guarantee IK. You can change viewpoint and request a fresh target."""

HORIZONTAL_PROMPT = f"""Coke375: horizontal side grasps only, including regrasp and changing hands.
robo.propose_grasps(sku="Coke375",bottom_xyz=[x,y,z],approach="side",top_k=3) ranks CAD grasps
on the straight middle of the body or cap wall. Omit yaw_rad for automatic headings. If specified, yaw_rad
sets the closing axis angle from world +X, with approach [sin(yaw),-cos(yaw),0]. Optional obstacles
are [xmin,ymin,zmin,xmax,ymax,zmax] boxes. passed/total tests the package only. The nominal
mount-to-pad span is at most {PAD_SPAN_MM} mm. Compare mount_xyz to xyz and pre_xyz, not the bottle axis.
Keep the wrist horizontal. Enter from the side at the same height with room for the open fingers.
If another bottle or the carton wall blocks the path, reconsider the view, band, bottle or base pose."""

GRASP_EXECUTION_PROMPT = """Use the original propose_grasps output as the source of truth for grasp geometry.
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
proposal also retains xyz, quaternion_xyzw and pre_xyz. proposal_before_close identifies
a uniquely commanded grasp by index, or records the sole proposal without an index.
It describes intended geometry, not measured contacts.
Verify jaw alignment and gap with a small test lift. Compare gap_then with gap_now
and the wrist view during transport. A shrinking gap or a shifting bottle can signal slip
even while the fingers remain apart. A similar width alone can also be an obstruction."""

DEPTH_GRASP_PROMPT = """Choose one of the two calls below for the CURRENT target. Here h is a current front
find_object result and obj is the selected target, for example obj = h["objects"][0].
Known upright item with a reliable bottom_xyz in world metres: use the CAD call.
h's query is the requested SKU. Use measured geometry to check the approach and clearance.
result = robo.propose_grasps(sku=h["query"], bottom_xyz=obj["bottom_xyz"], top_k=3)
Tilted, fallen, unknown, or no reliable upright fit: use the front RGB-D call.
result = robo.propose_grasps(frame_id=h["frame_id"], box_xyxy=obj["box_xyxy"], top_k=3)
Never pass None for bottom_xyz. The tight front box must enclose ONE bottle or can.
For a manual box on the current front image, use f = robo.pixel_to_world(camera="front", pixel_xy=[u,v])
at its centre. Pass f["frame_id"] and that box in the same cell. Do not recapture between selection and fit.
Do not mix with sku, bottom_xyz, yaw_rad, obstacles or approach. Optional arm="left" or "right".
The tool fits a cylindrical band, screens visible open-jaw clearance and estimates sequential
pre-grasp and closing IK. axis_xyz is an unsigned axis, fit_residual_mm measures surface fit.
Use the same original-candidate rule for RGB-D. Pass arm=g["arm"] in both move_pose calls.
A side grasp crosses the estimated axis. Centre both contacts at the same position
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
Each view uses {view_frame} and measured lift. Repeatedly returning
to one view may miss objects below the frame. Consider changing height or translating sideways.
unseen_bearings_deg samples headings outside recent front fields of view at this position and lift.
These are absolute bearings {bearing_frame}. dyaw is an incremental rotation in radians.
Two half-turns return to the same heading. Coverage cannot rule out occlusion or a low blind spot.
Recheck geometry after motion. Shelf products are not the source.
New front and wrist RGB images arrive after each cell. Fulfil the order with any one matching
item from the floor carton. Move to look again if the carton is out of view.
robo.get_planogram() reads the requested shelf, level, depth and side. Left and right are relative
to the centre of the shelf as you face it, independent of the camera crop. Choose a vacant spot
in that region from current images. Price tags do not identify products. Do not displace other items.
Use robo.find_object(query={order_sku},camera="front") to refresh the target.
Local SAM 3.1 and the SKU service identify and select the target. Use the resulting position for motion.
If count is zero, change the viewpoint or rescan. Otherwise use objects[0]. A match of
spec_match agrees on variant and nominal size. variant_only leaves size uncertain.
Use the measured position, source and surrounding clearances to decide the next motion.
For upright packages, center_xyz and bottom_xyz are estimates in world metres or None.
An adjacent item has a different position. Revisit earlier evidence.
If a partial bottle has cap_patch_xyz, it is the measured centre of a cap-shaped upper
surface in world metres. It can be another product. Check that the cap belongs to the selected box in RGB.
Only if it is the upright item, a bottom estimate uses the same X,Y and cap Z minus
task.package_height_m. This is a hypothesis when the side wall fit is missing.
support_hint uses height above the floor only. The selector prefers possible_floor_carton.
A low shelf can match the geometry. Confirm
the carton walls and target position in RGB. visible_z_m is the visible region's 10th–90th percentile,
not a bottle bottom. "elevated" describes visible pixels. "unknown" means insufficient evidence.
robo.pixel_to_world(camera="front",pixel_xy=[u,v]) measures the visible surface on the full image,
origin top left. world_xyz is in metres or None. A surface point does not certify an empty space.
recent keeps past pixel measurements as surface_m with their capture ticks. Recheck after motion.
Check depth_sources for each view. The front camera has RGB-D, left_wrist and right_wrist
are RGB only. A source of "none" still supports 2D boxes. Use wrist RGB to inspect grip and alignment.
Compare left_wrist and right_wrist separately. A hand can occupy the bottom centre of its own wrist view.
Look for a cardboard rim around bottles below the shelves, even at the edges of a view.
Name the camera and the visible cue in your hypothesis. Keep an uncertain sighting tentative.
For no_depth, select the item or pixel again in a depth view. Never reuse pixels across cameras.
Similar labels can occur on different sizes. Compare an upright bottle's cap height above its
support with task.package_height_m from the catalog. A label pixel is on the near wall, not the
cap or bottle axis. Even a good geometry fit on the shelf can be the wrong source.
Read depth_source and capture_tick. Motion expires all images. End the cell for new views or recapture
before querying in the same cell. After moving, these two lines get a new observation of the order SKU.
f = robo.image(camera="front")
h = robo.find_object(query={order_sku}, frame_id=f["frame_id"])
Recapturing replaces that camera's frame. Use its new frame_id for pixel queries and show too.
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


NAVIGATION_PROMPT = """Read sensors.navigation directly in this turn's input JSON for the map, localization and surroundings.
sensors and prior are available to you while reading the prompt. In Python use their observed values as literals.
robo.state() returns only ticks, names, measured and target. Assign a tool result to a local before indexing it.
The controlled pose is [map x,y,yaw]. static_samples is an 11x11 sample grid centred on you,
map +X right, +Y up, spacing step_m. # occupied, ? unknown, . sampled free. It omits live
obstacles and may miss narrow objects. It does not certify a route or arm clearance.
area_rows, when present, also checks whole tiles around the samples for thin obstacles. # means occupied somewhere in that tile, ? includes unsurveyed space.
shelf_map rectangles use local [x0,y0,x1,y1] metres from the front left corner origin.
Shelf products are local depth fits. A variant_only match leaves the size unverified.
Use history to choose a view to revisit. Confirm occupancy now before placing beside a product.
right_xy and inward_xy are the local X and Y unit vectors in map axes. Shelf yaw points along the width.
front_midpoint_xy is the centre of the whole front edge. d is the perpendicular aisle standoff.
Use signed numbers. Put the full arithmetic directly in the call, including factors 0, 1 and -1.
For the whole front midpoint:
robo.navigate(x=mx - d*(nx), y=my - d*(ny), yaw=a)
Choose the front edge point (mx,my) for the intended part of the shelf:
front_left_half_midpoint_xy for the left half, front_right_half_midpoint_xy for the right half,
front_midpoint_xy for the entire edge. These are shelf points. Keep the standoff in the call.
Use one line with literal numbers only, no assignments, names or imports:
robo.navigate(x=mx - d*(nx), y=my - d*(ny), yaw=a)
Replace mx,my with the chosen point, nx,ny with inward_xy and a with inward_yaw.
To face into the shelf, copy the numeric inward_yaw directly. Do not import math or compute angles.
If assigning, assign one variable per line. No tuple unpacking or sensors variable.
robo.navigate(x=...,y=...,yaw=...) requests one absolute chassis centre pose on that map in metres and radians.
Choose the chassis goal x, y and yaw using current evidence. Nav2 plans the route and avoids obstacles.
Never use a product location as the chassis goal.
static_standoff_m gives conservative [min,max] intervals for the robot envelope along each front normal.
Read left, right or whole for the relevant part. Empty means no confirmed interval.
Use move_base for relative deltas and navigate for absolute map poses.
Predicted self or shelf collisions can reject a motion or cancel navigation. Check the reason and
choose another path. Unseen space is unknown. Even a passed check can miss shelves, posts or a carried item.
Read status (reached, failed, canceled or unavailable), reason, receipt_id, frame and stopped.
target, measured and error use [x,y,yaw]. Error is target minus measured with the shortest yaw difference.
Null means unknown. Recheck fresh images, localization and clearance after travel.
Historical hints cannot prove a vacancy. Reaching a stance cannot verify the order."""


SENSOR_MAP_PROMPT = """World in these tools means the measured map. Use map axes for all XYZ and XY deltas,
arm quaternions and rotation_vector_world. Map yaw increases counterclockwise from +X.
The navigation pose starts from a front RGB-D survey match. Wheel odometry can drift.
After move_base, tracking.wheel and tracking.visual are independent estimates in map axes.
tracking.measured uses the bidirectional front RGB-D match when verified. An endpoint
angle alone cannot count revolutions. yaw_cycles_from_wheels, when present, gives the signed
whole turns assumed from wheel odometry in addition to tracking.visual yaw. If only wheel odometry
is available, visual_reason says why. Wheels can spin while the chassis barely moves. If the map
is unavailable, do not treat wheel travel as a position. Read sensors.last_fine_motion for the source.
close_sample records encoder gap_mm, pad_xyz and approach_axis at closure even before another motion in the same cell.
arm_fk.closing_axis spans the jaws. After a matched grasp, sensors.bottle_pose[arm] estimates the bottom
centre in map metres and axis from bottom to cap, assuming profile_sku. tilt_deg is from upright.
lowest_z_m is the lowest point on that tilted profile. Check XY alignment before comparing shelf heights.
front_rgbd fits this view. rigid_prediction moves a previous fit with the hand for one occluded view.
unavailable has no position. A changed wrist patch may indicate slip. None proves contact, identity or support.
Robot x.vel, y.vel, theta.vel are wheel-derived body m/s, m/s, rad/s. base_from_start_m_rad
is the change in map x,y,yaw. Exploration views use map positions and headings.
Reobserve before using an old estimate. No trajectory library is attached to this experiment."""


CAD_IK_PROMPT = """For CAD grasps nominal_ik_arms lists the arms with a pre_xyz to xyz joint solution at the
current base and lift. An empty list means no solution was found from this posture. Recheck after moving.
IK cannot check obstacles or prove contact. closing_axis is the line joining the opposing finger pads.
For side grasps tilt_rad is the downward tilt from horizontal. tcp_offset_m is the distance from xyz
to contact_xyz along the approach axis. Allow room for the whole arm, fingers and bottle.
When changing hands, check alignment, support and both wrist views before deciding whether to release."""


NEIGHBOR_PROMPT = """Protect neighboring products. Reobserve if unsure. If one fell or shifted, confirm its identity
and original shelf spot. Use front RGB-D robo.propose_grasps to regrasp it, then return it upright there
in small, checked moves. Verify the restored display and the order before finish."""


def student_prompt(*, grasps, navigation=False, sensor_map=False, sku=None):
    instructions = STUDENT_PROMPT.format(
        order_sku=json.dumps(sku or "<order SKU>"),
        view_frame="map XY, yaw in degrees from map +X" if sensor_map else "relative XY, heading in degrees from start",
        bearing_frame="from map +X" if sensor_map else "relative to your start",
    )
    parts = [instructions, OBSERVE_PROMPT, SENSOR_MAP_PROMPT if sensor_map else HISTORY_PROMPT]
    if navigation:
        parts.append(NAVIGATION_PROMPT)
    if grasps:
        cad = HORIZONTAL_PROMPT if sku == "Coke375" else GRASP_PROMPT
        parts.extend([GRASP_CHOICE_PROMPT, cad, GRASP_EXECUTION_PROMPT, DEPTH_GRASP_PROMPT])
        if sensor_map:
            parts.extend([CAD_IK_PROMPT, NEIGHBOR_PROMPT])
    return "\n".join(parts)


def _printed(history, rows):
    """Keep whole computed lines and any printed measurements missing from the projected receipts."""
    feedback = history[-1]["feedback"]
    text = feedback.get("stdout")
    if not text:
        return ""
    # Printed candidates can come from a saved local, even after their original receipt was dropped.
    for past in reversed(history):
        if "'sku':" not in text:
            break
        for call in past["feedback"].get("call_results", []):
            if call["tool"] == "find_object" and call["result"].get("hint_only"):
                for obj in call["result"]["objects"]:
                    text = text.replace(str(obj), str({k: v for k, v in obj.items() if k != "sku"}))

    # State is always supplied afresh. Deduplicate other results only when they remain visible.
    echoes = {str(c["result"]) for c in feedback.get("call_results", []) if c["tool"] == "state"}
    for row in rows:
        if "result" not in row:
            continue
        result = row["result"]
        echoes.add(str(result))
        if row["tool"] == "find_object" and result.get("hint_only") and isinstance(result["objects"], list):
            echoes.add(str(result["objects"]))
            echoes.update(map(str, result["objects"]))
    text = "".join(line for line in text.splitlines(keepends=True) if line.removesuffix("\n") not in echoes)
    if text:
        for echo in sorted(echoes, key=len, reverse=True):
            if echo.startswith(("{", "[{")):
                text = text.replace(echo, "[tool result]")
    # A saved grasp can exceed the display budget by its formatting alone.
    # Only compact exact recorded values. Never parse a cell's stdout as code.
    for past in reversed(history):
        if len(text) <= 512 or "'contact_xyz':" not in text:
            break
        for call in past["feedback"].get("call_results", []):
            if call["tool"] == "propose_grasps":
                for grasp in call["result"].get("candidates", []):
                    if str(grasp) in text:
                        text = text.replace(str(grasp), json.dumps(grasp, allow_nan=False, separators=(",", ":")))
    if len(text) > 512:
        marker = "[output truncated]\n"
        end = text.rfind("\n", 0, 512 - len(marker)) + 1
        return text[:end] + marker
    return text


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
        if text := _printed(history, rows):
            # Leave the latest structured receipt last for motion feedback.
            rows.insert(0, dict(printed=text))
        if feedback.get("exception"):
            rows.append(dict(code=turn["code"][:300], exception=str(feedback["exception"])[:180]))
        return rows
