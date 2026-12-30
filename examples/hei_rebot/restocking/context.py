"""Bounded, episode-local notes, observations and executed cells."""

import ast
import math
from collections import Counter, deque
from copy import deepcopy
from textwrap import shorten

from ..ari.schemas import MOBILE, MOTION, NAVIGATION
from ..perception.camera import repeated_rgb
from ..robot.driver import lift_max_height_mm, lift_min_height_mm, lift_position_tolerance_mm
from ..robot.stl import JAW_ZERO_OVERLAP_MM, nominal_clearance_mm
from .odometry import gripper_gap_mm
from .workspace import carton_span, grasp_span, lift_clearance_note, shelf_span

_MOVES = (MOBILE.keys() | MOTION.keys() | NAVIGATION.keys()) - {"finish"}


def _base_travel(payload, history):
    """Show up to three chassis receipts from the same six cells as recent."""
    if not history:
        return None
    latest = history[-1]["feedback"]["call_results"]
    if not any(call["tool"] in ("move_base", "navigate") for call in latest):
        return None
    tracks = []
    for cell in history[-6:]:
        for call in cell["feedback"]["call_results"]:
            if call["tool"] == "navigate":
                # Map goals interrupt the sequence of world-frame fine adjustments.
                tracks.clear()
            elif call["tool"] == "move_base":
                tracks.append(call["result"].get("tracking"))
    if tracks and (not tracks[-1] or tracks[-1]["measured"] is None):
        if tracks[-1] and tracks[-1].get("source") == "unavailable":
            return dict(type="text", text=f"Map pose unavailable. RGB-D check failed ({tracks[-1]['visual_reason']}).")
        return None

    def display(vector):
        x, y, yaw = vector
        return [round(1000 * x, 1), round(1000 * y, 1), round(math.degrees(yaw), 1)]

    lines = []
    if tracks:
        lines.append("Recent chassis motions in [world X mm, world Y mm, yaw degrees], oldest first.")
    for track in tracks[-3:]:
        if track and track["measured"] is not None:
            lines.append(f"Requested {display(track['requested'])}, measured {display(track['measured'])}.")
            if track.get("visual") is not None:
                lines.append(
                    f"Front RGB-D endpoint change {display(track['visual'])}. Wheel estimate {display(track['wheel'])}."
                )
                if cycles := track.get("yaw_cycles_from_wheels"):
                    lines.append(f"Continuous yaw includes {cycles:+d} full turn(s) estimated from wheels.")
            elif track.get("visual_reason"):
                lines.append(f"Wheel estimate only. RGB-D unavailable ({track['visual_reason']}).")
    hands = []
    for arm, grip in payload["episode_context"]["since_close_mm"].items():
        start, end = grip["gap_then"], grip["gap_now"]
        if start is not None and nominal_clearance_mm(end):
            travel = grip["pad_travel"]
            motion = f"net pad travel XYZ {travel} mm" if travel is not None else "pad travel unavailable"
            hands.append(f"{arm} opening {start:g} to {end:g} mm, {motion}.")
    if hands:
        height = round(1000 * payload["task"]["package_height_m"], 1)
        lines.append(
            "Since closing: "
            + " ".join(hands)
            + f" The ordered bottle is {height:g} mm tall. Verify what is still between the pads in the wrist view. "
            "A blocked drive can be contact at the hands or a carried item, even with a clear path for the wheels. "
            "Compare the vertical clearance with the lateral sweep. Raising the lift moves both hands up without steering the base."
        )
        return dict(type="text", text=" ".join(lines))
    if not tracks:
        return None
    lines.append(
        "Compare each measured axis with its request. A shelf or a carton can block a drive or the sweep of a turn. "
        "A wheeled base can slide sideways. If repeated commands go almost nowhere, consider gaining clearance first, "
        "approaching from a different side or working with another visible match. Choose from the actual evidence."
    )
    return dict(type="text", text=" ".join(lines))


def _low_fits(payload):
    return [
        item
        for item in payload["episode_context"]["exploration"]["findings"]
        if item["support_hint"] == "possible_floor_carton"
        and item["bottom_xyz"] is not None
        and item["query"] == payload["task"]["sku"]
    ]


def _candidate_range(payload, history):
    """Relate fresh front fits to measured arm mounts, including one immediately requested crop."""
    hands = payload["sensors"].get("arm_fk")
    if not hands or not history or payload["episode_context"]["since_close_mm"]:
        return None

    def successful_calls(turn):
        feedback = turn["feedback"]
        return [] if feedback.get("exception") else feedback["call_results"]

    calls = successful_calls(history[-1])
    crop = None
    if len(calls) == 1 and calls[0]["tool"] == "show" and len(history) > 1:
        crop = calls[0]["result"]
        if crop["camera"] != "front":
            return None
        x, y, r, b = crop["box_xyxy"]
        calls = successful_calls(history[-2])
    # A CAD query after a single fit neither moves the robot nor ages that exposure.
    if not calls or calls[0]["tool"] != "find_object" or any(c["tool"] != "propose_grasps" for c in calls[1:]):
        return None
    result = calls[0]["result"]
    if (
        result.get("camera") != "front"
        or result["query"] != payload["task"]["sku"]
        or result["capture_tick"] != payload["robot"]["ticks"]
    ):
        return None

    lines = []
    span, description = grasp_span(result["query"])
    references = {} if crop else _saved_references(history[-1], "find_object", "objects")
    for obj in result["objects"]:
        bottom = obj["bottom_xyz"]
        if bottom is None or obj["support_hint"] != "possible_floor_carton":
            continue
        u, v = obj["pixel_xy"]
        if crop and not (x <= u < r and y <= v < b):
            continue
        distances = [round(1000 * math.dist(bottom[:2], hands[a]["mount_xyz"][:2])) for a in ("left", "right")]
        lines.append(
            f"Estimated bottle axis at front pixel [{u}, {v}]: horizontal distance to arm mounts, "
            f"left {distances[0]} mm and right {distances[1]} mm. This fit cannot confirm the SKU."
        )
        if min(distances) > span:
            lines.append(
                f"Both horizontal distances exceed the {description} span "
                f"by {distances[0] - span} mm on the left "
                f"and {distances[1] - span} mm on the right. "
                "Lift and wrist yaw alone cannot shorten these distances. Changing the base pose moves both mounts."
            )
        for name, item in references.items():
            if item is obj:
                lines.append(f'Your saved 3D estimate for this detection is {name}["bottom_xyz"].')
    if not lines:
        return None
    if crop:
        lines.insert(
            0,
            f"The last image is your {r - x}x{b - y} px crop from front. Repeating a crop does not increase the resolution.",
        )
    lines.append(
        f"Nominal maximum horizontal span for a {description} is {span} mm before joint limits. "
        "Check target orientation and approach clearance in RGB."
    )
    if references and len(calls) == 1:
        lines.append(
            "Other detections with missing geometry do not invalidate a successful depth fit. "
            "For a matching upright item, robo.propose_grasps can assess reach before moving. "
            "Pass the observed bottom_xyz and check nominal_ik_arms on the original candidates."
        )
    return dict(type="text", text=" ".join(lines))


def _crop_after_motion(payload, history):
    """A crop stays in image coordinates even when the measured camera pose changes."""
    context = payload["episode_context"]
    if not history or context["since_close_mm"]:
        return None
    feedback = history[-1]["feedback"]
    calls = feedback["call_results"]
    if not calls or feedback.get("exception") or calls[0]["tool"] != "show":
        return None
    crop = calls[0]["result"]
    if crop["camera"] != "front" or any(c["tool"] != "image" for c in calls[1:]):
        return None

    exploration = context["exploration"]
    views = exploration.get("views")
    if not views or views[-1]["turn"] != exploration["turn"]:
        return None
    previous = next(
        (
            f["seen_from"]
            for f in reversed(exploration["findings"])
            if f["camera"] == "front" and f["query"] == payload["task"]["sku"]
        ),
        None,
    )
    if not previous or all(previous[k] == views[-1][k] for k in ("xy_m", "yaw_deg", "lift_mm")):
        return None
    camera = payload["sensors"]["cameras"]["front"]
    return dict(
        type="text",
        text=(
            f"Front crop {crop['box_xyxy']} in this {camera['width']}x{camera['height']} image. "
            "The camera pose has changed since the stored search. Old pixel coordinates do not track objects. "
            "A fresh find_object can update the target and its measured position."
        ),
    )


def _repeated_query(payload, history):
    """Compare repeated crops or measured 3D fits, retaining the latest raw detections."""
    context = payload["episode_context"]
    if len(history) < 2 or context.get("unchanged_observations", 0) < 2:
        return None

    def standalone(turn):
        feedback = turn["feedback"]
        calls = [c for c in feedback["call_results"] if c["tool"] != "image"]
        if not feedback.get("exception") and len(calls) == 1:
            return calls[0]

    latest = standalone(history[-1])
    if latest is None or latest["tool"] not in ("show", "find_object"):
        return None
    current = latest["result"]
    window = min(6, context["unchanged_observations"])
    if latest["tool"] == "show":
        if current["camera"] != "front" and not context["since_close_mm"]:
            return None
        for turn in history[-window:-1]:
            earlier = standalone(turn)
            if earlier and earlier["tool"] == "show":
                result = earlier["result"]
                if result["camera"] == current["camera"] and result["box_xyxy"] == current["box_xyxy"]:
                    return latest
        return None

    def matches(result):
        return result["camera"] == "front" and result["query"] == payload["task"]["sku"]

    def measurement(result):
        # Unlocated outlines can jitter even when every fitted position is identical.
        fits = [o["bottom_xyz"] for o in result["objects"] if o["bottom_xyz"] is not None]
        return (result["capture_tick"], fits) if fits else (None, result["objects"])

    if context["since_close_mm"] or not matches(current):
        return None
    sample = measurement(current)
    if sample[0] is not None:
        window = 6
    # A crop or another SKU can separate searches. Never skip a changed or empty
    # result for the same camera and SKU to find an older position that matches.
    for turn in reversed(history[-window:-1]):
        feedback = turn["feedback"]
        for call in reversed(feedback["call_results"]):
            if call["tool"] == "find_object" and matches(call["result"]):
                return latest if not feedback.get("exception") and sample == measurement(call["result"]) else None
    return None


def _grip_geometry(payload):
    """Keep the measured or predicted centre distinct from a deck clearance."""
    s = payload["sensors"]
    nav = s.get("navigation", {})
    parts = []
    for arm, grip in payload["episode_context"]["since_close_mm"].items():
        g = grip.get("proposal_before_close")
        if not g or "index" not in g or not nominal_clearance_mm(grip.get("gap_now")):
            continue
        parts.append(
            f"{arm} gap since closing {grip['gap_then']} to {grip['gap_now']} mm, "
            f"proposed {g['approach']} width {g['width_mm']:g} mm."
        )
        track = s.get("bottle_pose", {}).get(arm)
        if track is not None:
            if track["bottom_xyz"] is not None:
                for shelf in nav.get("shelf_map", {}).get("shelves", []):
                    delta = 1000 * (track["lowest_z_m"] - shelf["origin"][2])
                    parts.append(
                        f"{track['source']} lowest profile Z minus {shelf['name']} level {shelf['level']} deck "
                        f"{delta:+.1f} mm. Check XY overlap separately."
                    )
            continue
        if (
            "pad_above_bottom_mm" not in g
            or nav.get("pose") is None
            or s.get("operation_frame") != "map"
            or not s.get("arm_fk")
        ):
            continue
        bottom = s["arm_fk"][arm]["pad_xyz"][2] * 1000 - g["pad_above_bottom_mm"]
        parts.append(
            f"If the proposed upright grasp has not tilted or slipped, implied bottom Z {bottom:.1f} mm. "
            "This is a hypothesis, not a sensor reading."
        )
        for shelf in nav.get("shelf_map", {}).get("shelves", []):
            z = 1000 * shelf["origin"][2]
            parts.append(
                f"{shelf['name']} level {shelf['level']} deck Z {z:.1f} mm, nominal bottom minus deck {bottom - z:.1f} mm."
            )
    return " ".join(parts)


def _pad_height_changes(grips):
    return " ".join(
        f"{arm} pad Z change since closing {grip['pad_travel'][2]:+.1f} mm."
        for arm, grip in grips.items()
        if grip["pad_travel"] is not None
    )


def _repeated_evidence(payload, history):
    latest = _repeated_query(payload, history)
    if not latest:
        return None
    result = latest["result"]
    if latest["tool"] == "show":
        value = result["box_xyxy"]
        if grips := payload["episode_context"]["since_close_mm"]:
            question = (
                f"{_pad_height_changes(grips)} Did the product follow the pads? Pad motion alone cannot confirm this."
                if any(g["pad_travel"] and g["pad_travel"][2] > 0 for g in grips.values())
                else "What small motion tests whether the item follows the hand?"
            )
            text = (
                f"You have already seen this {result['camera']} crop {value}. {_grip_geometry(payload)} "
                f"Repeated crops have shown no change. {question} "
                "Use your measured opening, wrist images and height relative to the shelf. Write the executable cell."
            )
            return dict(type="text", text=text)
        text = (
            f"You already inspected front crop {value} on this nearly unchanged view. "
            "The same crop does not increase resolution."
        )
    else:
        count = len(result["objects"])
        located = sum(item["bottom_xyz"] is not None for item in result["objects"])
        if located:
            text = f"The latest front search returned the same {located} fitted 3D position(s) at this capture tick."
        else:
            text = (
                f"The repeated front search for {payload['task']['sku']} returned the same "
                f"{count} candidate{'s' if count != 1 else ''}, with 0 3D fits."
            )
    return dict(type="text", text=text)


def _candidate_heights(payload):
    """Contrast visible tops with same-order support hypotheses, never an instance identity."""
    result = next((c["result"] for c in reversed(payload["prior"]) if c.get("tool") == "find_object"), None)
    if not result or result["query"] != payload["task"]["sku"]:
        return None
    # RPent can replace an oversized intermediate field with an omission marker.
    if isinstance(result["objects"], dict) and result["objects"].get("_omitted"):
        return None
    if any(o["support_hint"] == "possible_floor_carton" for o in result["objects"]):
        return None
    floor = sorted({round(1000 * item["bottom_xyz"][2], 1) for item in _low_fits(payload)})
    if not floor:
        return None
    height = round(1000 * payload["task"]["package_height_m"], 1)
    tops = []
    for i, obj in enumerate(result["objects"]):
        if obj["bottom_xyz"] is not None:
            z = round(1000 * (obj["bottom_xyz"][2] + payload["task"]["package_height_m"]), 1)
        elif obj.get("cap_patch_xyz"):
            z = round(1000 * obj["cap_patch_xyz"][2], 1)
        else:
            continue
        tops.append(f"objects[{i}] top Z {z:g}, possible heights {[round(z - base, 1) for base in floor]}.")
    if not tops:
        return None
    text = (
        f"The order is {height:g} mm tall. A fitted bottom is calculated from top minus assumed height, not a measured support. "
        f"If these caps share an earlier possible carton bottom at Z {floor} mm, compare heights in mm. "
        + " ".join(tops)
        + " A different size, a shelf or a mistaken cap can explain a mismatch. Recheck appearance and location."
    )
    return dict(type="text", text=text)


def _pad_distances(payload, readings):
    """A measured surface may be part of the robot itself or an item between its fingers."""
    hands = payload["sensors"]["arm_fk"]
    lines = []
    for arm in payload["episode_context"]["since_close_mm"]:
        pad = hands[arm]["pad_xyz"]
        for point in readings:
            xyz = point["world_xyz"]
            distance = round(1000 * math.dist(xyz, pad))
            lines.append(
                f"Pixel {point['pixel_xy']} is {distance} mm from the {arm} pad centre, at Z {round(xyz[2] * 1000, 1):g} mm."
            )
    text = " ".join(lines) + (
        " A depth pixel can hit the fingers, arm or carried item. For placement, distinguish the requested shelf and level from adjacent displays. "
        "A price strip, another bottle or the gripper is not a horizontal support. Compare visible surfaces at several pixels. "
        "A close view can hide other shelf levels. The front camera moves with the lift."
    )
    return dict(type="text", text=text)


def _surface_heights(payload, history):
    """Compare a possible cap with previous bottom fits, without classifying the pixel."""
    if not history or any(c["tool"] in _MOVES for c in history[-1]["feedback"]["call_results"]):
        return None
    readings = [
        call["result"]
        for call in payload["prior"]
        if call.get("tool") == "pixel_to_world" and call["result"].get("world_xyz") is not None
    ][-3:]
    if not readings:
        return _candidate_heights(payload)
    if payload["episode_context"]["since_close_mm"]:
        # During inference the robot can move while pixel queries still refer to the request frame.
        readings = [point for point in readings if point.get("capture_tick") == payload["robot"]["ticks"]]
        note = _pad_distances(payload, readings) if readings and payload["sensors"]["arm_fk"] else None
    else:
        note = _bottle_offsets(payload, readings, history[-1]["feedback"]["call_results"])
    label = len({p.get("frame_id") for p in readings}) > 1 or any(
        p.get("capture_tick") != payload["robot"]["ticks"] for p in readings
    )

    def source(p):
        return f"{p['camera']} frame {p['frame_id']} tick {p['capture_tick']}"

    if note and label:
        sources = ", ".join(f"{source(p)} pixel {p['pixel_xy']}" for p in readings)
        note = dict(type="text", text=f"Depth readings in order: {sources}. {note['text']}")

    tilts = []
    for p in readings:
        if "surface_tilt_deg" in p:
            ref = f"{source(p)} " if label else ""
            tilts.append(f"{ref}pixel {p['pixel_xy']} = {p['surface_tilt_deg']:g}")
    if not tilts:
        return note
    text = (
        "Local depth patch tilt in degrees from horizontal for "
        + ", ".join(tilts)
        + ". Zero means horizontal, 90 means vertical. A steep surface can be a side wall. "
        "Check whether the pixel could be a cap or a shelf top."
    )
    return dict(type="text", text=f"{note['text']} {text}" if note else text)


def _bottle_offsets(payload, readings, calls):
    """Recover same-exposure fits before a later capture replaces them in exploration."""
    fits = _low_fits(payload)
    direct = {}
    for call in calls:
        if call["tool"] != "find_object":
            continue
        result = call["result"]
        if result["camera"] != "front" or result["query"] != payload["task"]["sku"]:
            continue
        direct[result["frame_id"]] = [
            dict(
                turn=payload["episode_context"]["exploration"]["turn"] - 1,
                bottom_xyz=[round(x, 4) for x in obj["bottom_xyz"]],
            )
            for obj in result["objects"]
            if obj["support_hint"] == "possible_floor_carton" and obj["bottom_xyz"] is not None
        ]
    if not fits and not direct:
        return None

    grouped = {}
    for point in readings:
        grouped.setdefault(point["frame_id"], []).append(point)
    rows = []
    for frame, points in grouped.items():
        current = direct.get(frame) or [fit for fit in fits if fit["frame_id"] == frame]
        # Earlier fits can describe other bottles. Exclude only later exposures.
        eligible = [fit for fit in fits if fit["frame_id"] < frame] + current
        if eligible:
            prefix = f"Frame {frame}. " if len(grouped) > 1 else ""
            rows.append(prefix + _offset_row(payload, points, eligible))
    return dict(type="text", text=" ".join(rows)) if rows else None


def _offset_row(payload, readings, fits):
    """Compare the selected surfaces with past fits without assuming the item stayed there."""
    points = [round(1000 * point["world_xyz"][2], 1) for point in readings]
    floor = [round(1000 * item["bottom_xyz"][2], 1) for item in fits]
    sku = payload["task"]["sku"]
    height = round(1000 * payload["task"]["package_height_m"], 1)
    radius = payload["task"]["max_diameter_mm"] / 2
    above = [[round(z - base, 1) for base in floor] for z in points]
    offsets = []
    for fit in fits:
        xy = fit["bottom_xyz"][:2]
        distances = [round(1000 * math.dist(point["world_xyz"][:2], xy)) for point in readings]
        offsets.append(f"Turn {fit['turn']} axis at XY {xy} m: {distances} mm.")
    return (
        f"Measured surface Z {points} mm. The ordered {sku} is {height:g} mm tall. "
        f"Above earlier possible carton supports at Z {floor} mm, those surfaces would be {above} mm high, one row per pixel. "
        "No part of an upright package is higher than its own height above its support. "
        "Check the size and the actual support before using a pixel as the top. "
        "Horizontal distances from these pixels to earlier low fits "
        f"follow in the same order. The ordered radius is at most {radius:g} mm. "
        + " ".join(offsets)
        + " If a surface is farther than the radius from an axis, it could be a different item. "
        "An item may have moved or the fit may be wrong. Check the current view."
    )


def _first_rise(payload, reach):
    """Compare a lift from the closing pose with the ordered package, without inferring contact."""
    if not reach or reach["requested"][2] <= 0:
        return None
    arm = reach["arm"]
    grip = payload["episode_context"]["since_close_mm"].get(arm)
    gap = payload["sensors"]["gripper_gap_mm"][arm]["measured"]
    if not grip or grip["from_tick"] != reach["from_tick"] or not nominal_clearance_mm(gap):
        return None
    if grip["pad_travel"] is None:
        return None
    dz = grip["pad_travel"][2]
    if dz <= 0:
        return None
    height = round(1000 * payload["task"]["package_height_m"], 1)
    text = (
        f"Since closing, the {arm} pads rose {dz:g} mm. The ordered bottle is {height:g} mm tall. "
        "If an upright bottle moved with the pads, its bottom rose only as far as the pads did. "
        "Turning sweeps the bottle sideways too. Compare the space below it with the carton rim and neighbouring bottles. "
        "The lift moves both arms and camera together. Recheck the wrist and gap for slip."
    )
    return dict(type="text", text=text)


def _query_assignments(turn, tool):
    """Pair each receipt with its unique assignment, or None if it has no stable binding."""
    feedback = turn["feedback"]
    results = [c["result"] for c in feedback["call_results"] if c["tool"] == tool]
    if not results or not turn.get("code") or feedback.get("exception"):
        return []
    nodes = list(ast.walk(ast.parse(turn["code"])))
    # Without loops each call site runs at most once. Only match receipts to
    # source order if every query ran, including those inside conditionals.
    queries = [
        n for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == tool
    ]
    if len(queries) != len(results) or any(isinstance(n, ast.For) for n in nodes):
        return []
    queries.sort(key=lambda n: (n.lineno, n.col_offset))
    assignments = {n.value: n for n in nodes if isinstance(n, ast.Assign)}
    stores = Counter(n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    pairs = []
    for query, result in zip(queries, results, strict=True):
        assignment = assignments.get(query)
        if assignment and stores[assignment.targets[0].id] != 1:
            assignment = None
        pairs.append((assignment, result))
    return pairs


def _saved_references(turn, tool, collection):
    """Refer only to unambiguous assignments that executed in the last cell."""
    return {
        f'{assignment.targets[0].id}["{collection}"][{index}]': candidate
        for assignment, result in _query_assignments(turn, tool)
        if assignment is not None
        for index, candidate in enumerate(result[collection])
    }


def _navigation_note(turn):
    calls = turn["feedback"]["call_results"]
    motion = next((call for call in reversed(calls) if call["tool"] in _MOVES), None)
    if not motion or motion["tool"] != "navigate":
        return None
    result = motion["result"]
    if result["status"] != "failed" or result["reason"] not in ("no_valid_path", "no_valid_control"):
        return None
    if not result["stopped"] or result["measured"] is None:
        return None
    goal = [round(v, 4) for v in result["target"]]
    measured = [round(v, 4) for v in result["measured"]]
    if result["reason"] == "no_valid_control":
        return (
            f"Nav2 local controller found no valid control (106) for stance {goal}. "
            f"Stopped at {measured}. Check remaining offset and footprint clearance in the current view. "
            "A failed navigation request applies to this particular stance. "
            "Which remaining options satisfy the task and measured clearance?"
        )
    return (
        f"Last navigation failed. On this map Nav2 found no valid path to the requested stance {goal}. "
        f"The chassis stopped at {measured}. Stopped describes velocity only. "
        "This measurement is newer than your hypothesis. Which options satisfy the task given this result?"
    )


def grip_note(payload):
    """Contrast same-hand encoder samples with beliefs written before the motion."""
    ctx = payload["episode_context"]
    changes = [
        f"{arm} encoder opening after closing {g['gap_then']} mm, now {g['gap_now']} mm."
        for arm, g in ctx["since_close_mm"].items()
        if nominal_clearance_mm(g.get("gap_now")) == 0 and nominal_clearance_mm(g.get("gap_then"))
    ]
    if not changes:
        for arm, sample in ctx["since_close_mm"].items():
            proposal = sample.get("proposal_before_close", {})
            if (
                proposal.get("approach") not in ("top", "side")
                or proposal.get("arm") != arm
                or "index" not in proposal
                or not nominal_clearance_mm(sample.get("gap_now"))
                or sample["pad_travel"] is None
                or sample["pad_travel"][2] > 0
                or payload["sensors"].get("operation_frame") != "map"
            ):
                continue
            changes.append(
                f"{arm} close executed at tick {sample['from_tick']}. "
                f"Encoder gap {sample['gap_then']} mm then, {sample['gap_now']} mm now. "
                f"{proposal['approach'].title()} proposal width {proposal['width_mm']:g} mm. "
                f"Measured pad travel since closing in map XYZ mm {sample['pad_travel']}. "
                "The contact_xyz describes the package. Only xyz was the grasp pose for the pad. "
                "Does your previous hypothesis still fit? How could you test whether the bottle rises with the fingers?"
            )
        return dict(type="text", text=" ".join(changes)) if changes else None
    if (count := ctx["turns_without_motion_call"]) >= 2:
        changes.insert(0, f"Your last {count} cells contained no motion request. Objects can move while you decide.")
    changes.append(
        "An earlier hypothesis that a bottle is between these pads conflicts with the current zero gap in nominal HEI jaw geometry. "
        "What new measurement could locate the product now?"
    )
    return dict(type="text", text=" ".join(changes))


def height_note(payload):
    """Summarize unresolved searches at the same viewpoint, without suggesting a setpoint."""
    ctx = payload["episode_context"]
    sensors, task = payload["sensors"], payload["task"]
    if (
        task.get("task") != "restock"
        or ctx["since_close_mm"]
        or sensors.get("operation_frame") != "map"
        or sensors["navigation"]["pose"] is None
    ):
        return None
    views = ctx["exploration"]["views"]
    if not views or "last_search" not in views[-1]:
        return None
    current = views[-1]
    heights = []
    for view in views:
        search = view.get("last_search")
        if not search or search["camera"] != "front" or search["sku"] != task["sku"]:
            continue
        if (
            math.dist(view["xy_m"], current["xy_m"]) > 0.05
            or abs(math.remainder(view["yaw_deg"] - current["yaw_deg"], 360)) > 7.5
        ):
            continue
        if search["located"] or not search["candidates"]:
            return None
        heights.append(view["lift_mm"])
    if len(heights) < 2 or current["lift_mm"] not in heights:
        return None
    heights.sort()
    low, high = max(zip(heights, heights[1:]), key=lambda pair: pair[1] - pair[0])
    if high - low < 100:  # One whole 50 mm view bin must fit between the readings.
        return None
    text = (
        f"At about this map position and heading, recent front searches at lift readings {heights} mm "
        f"saw regions but could not locate their bases. The {high - low} mm interval between {low} and {high} "
        "has no intermediate search in those readings. A higher view may hide a nearby bottle below the frame. "
        "A lower view can hide the cap behind its side. What new viewpoint could show the cap and side together?"
    )
    return dict(type="text", text=text)


def clearance_note(nav):
    """Render the same measured distances after the images, once per distinct shelf face."""
    if nav.get("localization") == "unavailable":
        return dict(
            type="text", text="Map pose unavailable. Shelf clearance is unknown. Arm self checks remain active."
        )
    if "static_envelope_m" not in nav:
        return None
    if not nav["shelf_map"]["shelves"]:
        return dict(type="text", text="No measured deck extents. Clearance beyond observed structure is unknown.")
    lines = [
        f"Surveyed free space for the current {nav['static_envelope_m']:.3f} m robot rotation radius. "
        "Perpendicular standoffs in metres from each front point, ignoring moving obstacles and carried items."
    ]
    seen = set()
    if any(shelf.get("unknown_cells", 0) for shelf in nav["shelf_map"]["shelves"]):
        lines.append("Some shelf cells are unseen. Their contents and clearance are unknown even after a motion check.")
    for shelf in nav["shelf_map"]["shelves"]:
        name = shelf["name"]
        for label, ranges in shelf["static_standoff_m"].items():
            point = shelf["front_midpoint_xy" if label == "whole" else f"front_{label}_half_midpoint_xy"]
            spans = " or ".join(f"{lo:.2f} <= distance <= {hi:.2f}" for lo, hi in ranges)
            line = (
                f"{name} {label} front midpoint at XY {point}. Static clearance at {spans or 'no measured distances'}."
            )
            if line not in seen:
                seen.add(line)
                lines.append(line)
    lines.append(
        "A free centre alone does not imply body clearance. When choosing a distance, read the interval "
        "on the same line as the selected midpoint. Allow for parking error. These ranges cannot confirm "
        "a route. Use literal numbers in the navigation call, no imports. "
        "Static intervals estimate clearance. They do not tell you whether a navigation request failed. "
        "Distinguish a first distance explicitly requested by the task from your choice after a failed receipt. "
        "For a point on the front edge, move toward the aisle by subtracting the signed inward vector: "
        "x=mx - d*(nx), y=my - d*(ny), yaw=a. Substitute numbers from the selected midpoint, inward_xy and inward_yaw."
    )
    return dict(type="text", text="\n".join(lines))


def _short_travel(length, turn_rad, travel):
    return abs(turn_rad) <= 0.01 and length >= 0.02 and travel < 0.1 * length


def translation_note(payload, history):
    """Report one fresh displacement after the images, separately from the six-cell summary."""
    sensors = payload["sensors"]
    if not history or payload["task"].get("task") != "restock" or sensors.get("navigation", {}).get("pose") is None:
        return None
    sample = sensors.get("last_fine_motion")
    if not sample or sample["tick"] != payload["robot"]["ticks"] or sample["source"] != "front_rgbd_map":
        return None
    feedback = history[-1]["feedback"]
    calls = feedback["call_results"]
    if feedback.get("exception") or len(calls) != 1 or calls[0]["tool"] != "move_base":
        return None
    motion = calls[0]["result"].get("tracking")
    if not motion or motion.get("source") != "front_rgbd_map":
        return None
    dx, dy, yaw = motion["requested"]
    length = math.hypot(dx, dy)
    travel = math.hypot(*motion["visual"][:2])
    if not _short_travel(length, yaw, travel):
        return None
    text = (
        f"Last translation: {length * 1000:.0f} mm requested, {travel * 1000:.1f} mm observed by front RGB-D. "
        f"Distance is {100 * travel / length:.1f}% of the request. Which different action could test the cause or change the outcome?"
    )
    return dict(type="text", text=text)


def _along_command(dx, dy, vector):
    """Project map displacement onto the commanded translation, retaining reverse motion."""
    length = math.hypot(dx, dy)
    return (dx * vector[0] + dy * vector[1]) / length if length else 0.0


def _stalled_drives(history):
    """Count same-direction stalls across brief observations or zero commands."""
    stalls = []
    for turn in history[-6:]:
        for call in turn["feedback"]["call_results"]:
            if call["tool"] == "navigate":
                stalls.clear()
            if call["tool"] != "move_base":
                continue
            t = call["result"].get("tracking")
            if not t or t.get("source") != "front_rgbd_map":
                stalls.clear()
                continue
            dx, dy, turn_rad = t["requested"]
            length = math.hypot(dx, dy)
            travel = math.hypot(*t["visual"][:2])
            if length == turn_rad == 0 and travel < 0.001 and abs(t["visual"][2]) < 0.001:
                continue

            progress = _along_command(dx, dy, t["visual"])
            if not _short_travel(length, turn_rad, progress):
                stalls.clear()
                continue
            bearing = math.atan2(dy, dx)
            if stalls and abs(math.remainder(bearing - stalls[0][0], math.tau)) > math.radians(15):
                stalls.clear()
            stalls.append((bearing, length, travel, progress, _along_command(dx, dy, t["wheel"])))
    if not stalls:
        return ""
    _, requested, measured, progress, wheel = map(sum, zip(*stalls, strict=True))
    n = len(stalls)
    return (
        f"Low progress in {n} drive{'s' if n > 1 else ''}. Front RGB-D measured {progress * 1000:.1f} mm along "
        f"the commanded direction for {requested * 1000:.0f} mm requested ({measured * 1000:.1f} mm total distance). "
        f"The wheels indicated {wheel * 1000:.0f} mm along the command. "
        "Check for slip or obstruction before repeating."
    )


def _drive_echo(recent):
    """Keep every requested and measured displacement without echoing a stalled cell."""
    if len(recent) < 3:
        return recent
    code = recent[-1].get("code", "")
    if (
        not code.startswith("robo.move_base(")
        or not code.endswith(")")
        or code.count("(") != 1
        or any(r.get("code") != code or not r["feedback"].startswith("move_base requested") for r in recent)
    ):
        return recent
    return [dict(feedback=r["feedback"]) for r in recent]


def _lift_after_close(payload):
    """Compare a lift receipt with pad travel. The model still has to verify the grasp."""
    grips = payload["episode_context"]["since_close_mm"]
    prior = payload.get("prior")
    if not grips or not prior or prior[-1].get("tool") != "set_lift":
        return ""
    result = prior[-1].get("result") or {}
    track = result.get("tracking") or {}
    if track.get("source") != "lift_encoder_mm" or not track.get("requested") or not track.get("measured"):
        return ""
    lines = [
        f"Lift at {payload['robot']['measured'][-1]:.1f} mm, target range {lift_min_height_mm:g} to {lift_max_height_mm:g} mm.",
        f"Last lift requested {track['requested'][0]:+.1f} mm, measured {track['measured'][0]:+.1f} mm.",
    ]
    if result.get("reason"):
        lines.append(f"Driver result {result['reason']}.")
    if changes := _pad_height_changes(grips):
        lines.append(changes)
    if geometry := _grip_geometry(payload):
        lines.extend([geometry, "Compare the gap to the proposed local width, not the maximum package diameter."])
    # A past close command can outlive the available space between the pads.
    if any(nominal_clearance_mm(g.get("gap_now")) for g in grips.values()):
        lines.append(
            "What does the measured lift tell you about the grasp? Use the wrist view too. "
            "If satisfied, advance the restocking order. How can you get the bottle over a clear spot before releasing?"
        )
    return " ".join(lines)


def _still_lift(call):
    result = call.get("result") or {}
    track = result.get("tracking") or {}
    if result.get("status") != "moved" or track.get("source") != "lift_encoder_mm" or not track.get("measured"):
        return None
    return track if abs(track["measured"][0]) < 0.01 else None


def _repeated_lift(payload, history):
    """Only a new lift receipt can trigger a repeated-command notice."""
    if not history or not any(c["tool"] == "set_lift" for c in history[-1]["feedback"]["call_results"]):
        return ""
    goal, count = None, 0
    calls = (c for t in reversed(history[-6:]) for c in reversed(t["feedback"]["call_results"]))
    for call in calls:
        if call["tool"] not in _MOVES:
            continue
        if call["tool"] != "set_lift" or not (track := _still_lift(call)):
            break
        end = call.get("arguments", {}).get("height_mm")
        if end is None or (count and end != goal):
            break
        if not track.get("error") or abs(track["error"][0]) < lift_position_tolerance_mm:
            break
        goal, count = end, count + 1
    if count < 2:
        return ""
    robot = payload["robot"]
    error = goal - robot["measured"][-1]
    if abs(error) < lift_position_tolerance_mm or abs(goal - robot["target"][-1]) >= lift_position_tolerance_mm:
        return ""
    return (
        f"Last {count} lift commands to {goal:g} mm each changed the encoder by less than 0.01 mm. "
        f"Requested height minus current encoder {error:+.2f} mm. Check clearance before repeating."
    )


def _lift_limit(payload, history):
    """A camera query must not turn a motor deadband into usable camera travel."""
    cells = (turn["feedback"]["call_results"] for turn in reversed(history))
    calls = (call for cell in cells for call in reversed(cell))
    call = next((c for c in calls if c["tool"] == "set_lift"), None)
    if call is None or not (track := _still_lift(call)):
        return ""
    end = call.get("arguments", {}).get("height_mm")
    if end not in (lift_min_height_mm, lift_max_height_mm):
        return ""
    target = payload["robot"]["target"][-1]
    change = track["measured"][0]
    if abs(end - target) >= lift_position_tolerance_mm:
        return ""
    limit = "lower" if end == lift_min_height_mm else "upper"
    lift = payload["robot"]["measured"][-1]
    return (
        f"Lift readout {lift:.2f} mm. Last request {end:g} mm is already the {limit} limit. "
        f"Motor target {target:.2f} mm is within {lift_position_tolerance_mm:g} mm driver tolerance. "
        f"The last lift command changed the encoder by {change:.3f} mm. No {limit} setpoint exists."
    )


def _motion_echo(payload, history):
    """Compress only standalone stalled commands in the model copy. Keep receipts and bindings."""
    context = payload["episode_context"]
    recent = context["recent"]
    if payload["sensors"].get("operation_frame") != "map":
        return recent
    if len(recent) >= 3 and recent[-1]["code"].startswith("robo.move_base(") and _stalled_drives(history):
        return _drive_echo(recent)
    if context["since_close_mm"]:
        latest = _repeated_query(payload, history)
        if not latest or latest["tool"] != "show":
            return recent
        crop = latest["result"]
        summary = recent.copy()
        window = min(6, len(recent), len(history), context["unchanged_observations"])
        for back in range(1, window + 1):
            r = recent[-back]
            calls = history[-back]["feedback"]["call_results"]
            if (
                r["feedback"] == "show ok"
                and r["code"].startswith("robo.show(")
                and r["code"].endswith(")")
                and r["code"].count("(") == 1
                and len(calls) == 1
                and calls[0]["tool"] == "show"
                and calls[0]["result"]["camera"] == crop["camera"]
                and calls[0]["result"]["box_xyxy"] == crop["box_xyxy"]
            ):
                summary[-back] = dict(feedback=r["feedback"])
        return summary
    if _lift_limit(payload, history) and recent:
        code = next((r["code"] for r in reversed(recent) if r["feedback"].startswith("set_lift requested")), "")
        if code.startswith("robo.set_lift(") and code.endswith(")") and code.count("(") == 1:
            return [
                dict(feedback=r["feedback"])
                if r["code"] == code and r["feedback"].startswith("set_lift requested")
                else r
                for r in recent
            ]
    return recent


def _reach_after_motion(payload, history):
    """Compare a recent, observed bottle axis with the mounts after a fine translation."""
    hands = payload["sensors"].get("arm_fk")
    if not hands or len(history) < 2:
        return ""
    latest = history[-1]["feedback"]
    if latest.get("exception") or len(latest["call_results"]) != 1:
        return ""
    call = latest["call_results"][0]
    if call["tool"] != "move_base":
        return ""
    delta = (call["result"].get("tracking") or {}).get("measured")
    if not delta or math.hypot(*delta[:2]) < 0.001:
        return ""
    previous = history[-2]["feedback"]
    if previous.get("exception") or not previous["call_results"]:
        return ""
    probe = previous["call_results"][-1]
    if probe["tool"] != "propose_grasps":
        return ""
    options = probe["result"].get("candidates", [])
    args = probe.get("arguments", {})
    if not options or any(g.get("nominal_ik_arms") != [] for g in options):
        return ""
    if args.get("sku") != payload["task"]["sku"] or not args.get("bottom_xyz"):
        return ""
    point = [round(v, 4) for v in args["bottom_xyz"]]
    current = payload["episode_context"]["exploration"]["turn"]
    fit = next((r for r in reversed(_low_fits(payload)) if r["bottom_xyz"] == point and current - r["turn"] <= 6), None)
    if fit is None:
        return ""
    left, right = [round(1000 * math.dist(point[:2], hands[a]["mount_xyz"][:2])) for a in ("left", "right")]
    span, _ = grasp_span(args["sku"])
    if min(left, right) > span:
        return ""
    return (
        f"Your previous IK result was for another pose. If the turn {fit['turn']} bottle has not moved, "
        f"its axis is now {left} mm horizontally from the left mount and {right} mm from the right. "
        f"That is within the {span} mm horizontal bound for at least one arm. It does not guarantee IK. "
        "Check the current views before assuming a further drive is needed. A fresh find_object can update the fit "
        "and propose_grasps can test the current posture."
    )


def _stale_ik(payload, history):
    """Mark an earlier negative IK result as pose-specific after measured travel."""
    s = payload["sensors"]
    if (
        s.get("operation_frame") != "map"
        or s.get("navigation", {}).get("pose") is None
        or not s.get("arm_fk")
        or payload["episode_context"]["since_close_mm"]
    ):
        return ""
    net = {}
    for turn in reversed(history[-8:]):
        for call in reversed(turn["feedback"]["call_results"]):
            tool = call["tool"]
            if tool in ("find_object", "set_gripper", "navigate"):
                return ""
            if tool == "propose_grasps":
                args = call.get("arguments", {})
                options = call["result"].get("candidates", [])
                if (
                    any(math.hypot(*v) >= (1.0 if k == "set_lift" else 0.001) for k, v in net.items())
                    and args.get("bottom_xyz")
                    and args.get("sku") == payload["task"]["sku"]
                    and options
                    and all(g.get("nominal_ik_arms") == [] for g in options)
                ):
                    return (
                        "The last nominal_ik_arms result was for a different posture. The robot has moved since that test. "
                        "Current reach is untested. No current measurement establishes that either arm is still out of reach. "
                        "How can you refresh the visual estimate and use propose_grasps to check the new posture?"
                    )
                return ""
            if tool in ("move_base", "set_lift", "move_delta", "move_pose", "home"):
                delta = (call["result"].get("tracking") or {}).get("measured")
                if not delta:
                    return ""
                # Base translations are in fixed map axes. Joint readings can cancel
                # only on the same arm. The seventh channel is the gripper, not an IK seed.
                key = tool if tool in ("move_base", "set_lift") else call.get("arguments", {}).get("arm")
                values = delta[:6]
                prior = net.get(key, [0.0] * len(values))
                net[key] = [x + y for x, y in zip(prior, values, strict=True)]
                if tool == "move_base":
                    net[key][2] = math.remainder(net[key][2], math.tau)
    return ""


def _lift_travel(robot):
    """Do not round an in-tolerance residual into a usable lift increment."""
    height = robot["measured"][-1]
    down = max(0, height - lift_min_height_mm)
    up = max(0, lift_max_height_mm - height)
    if robot.get("target"):
        target = robot["target"][-1]
        if abs(target - height) > lift_position_tolerance_mm:
            return (
                f"Lift encoder {height:.2f} mm, motor target {target:.2f} mm. "
                f"Target minus encoder {target - height:+.2f} mm. The target has not been reached. "
                "Use the encoder for camera and arm height. Check clearance in the current views."
            )
        for name, end, room, other in (
            ("lower", lift_min_height_mm, up, "up"),
            ("upper", lift_max_height_mm, down, "down"),
        ):
            if max(abs(height - end), abs(target - end)) < lift_position_tolerance_mm:
                return (
                    f"Lift {height:.2f} mm, at the {name} limit within {lift_position_tolerance_mm:g} mm "
                    f"of both encoder and target. Available {room:.0f} mm {other}."
                )
            if abs(target - end) < lift_position_tolerance_mm:
                return (
                    f"Lift encoder {height:.2f} mm, motor target {target:.2f} mm within "
                    f"{lift_position_tolerance_mm:g} mm of the {name} limit. Available {room:.0f} mm {other}."
                )
    return f"Lift {height:.0f} mm, remaining travel {down:.0f} mm down and {up:.0f} mm up."


def _active_view(payload, history, *, lift_risk=False):
    """Report camera limits and remaining measurement gaps without selecting a motion."""
    s, ctx = payload["sensors"], payload["episode_context"]
    if s.get("operation_frame") != "map":
        return ""
    task = payload["task"]
    if task.get("task") != "restock":
        return ""
    lift = _repeated_lift(payload, history)
    if s["navigation"]["pose"] is None:
        return lift
    stall = _stalled_drives(history)
    if ctx["since_close_mm"]:
        return " ".join(filter(None, (stall, lift)))
    notes = [stall] if stall else []
    views = ctx["exploration"]["views"]
    last = views[-1].get("last_search") if views else None
    if last and last["camera"] == "front" and last["sku"] == task["sku"] and last["candidates"] and not last["located"]:
        notes.append(
            f"Last front search from this area found {last['candidates']} regions but no 3D bottoms. "
            "An RGB crop cannot reveal a missing depth surface."
        )
    elif (
        last
        and last["camera"] == "front"
        and last["sku"] == task["sku"]
        and ctx["unchanged_observations"] >= 2
        and last.get("hints", {}).get("likely_shelf")
        and not last["hints"].get("possible_floor_carton")
    ):
        notes.append(
            f"The last front search in this area returned {last['located']} 3D bottom fit(s). "
            f"{last['hints']['likely_shelf']} likely shelf. No floor-carton fit. "
            "This is height evidence, not an identity verdict. A repeated crop shows only the same pixels. "
            "Which change of viewpoint could expose more of the low bottles?"
        )
    limit = lift or _lift_limit(payload, history)
    if limit:
        notes.append(limit)
    floor = s["cameras"]["front"].get("floor_view") or {}
    if (ray := floor.get("bottom_ray_m")) and ray > 0 and floor["height_m"] > 0:
        if not limit:
            notes.append(_lift_travel(payload["robot"]))
        # A rectified image centre can be off the optical axis. Its range is
        # not a visibility limit for the entire image or the forward bearing.
        notes.append(
            f"The front bottom centre ray meets the floor at {ray * 1000:.0f} mm horizontal range without occlusion."
        )
        if floor["height_m"] > task["package_height_m"]:
            near = ray * (1 - task["package_height_m"] / floor["height_m"])
            notes.append(f"At package-top height it crosses {near * 1000:.0f} mm. Closer objects can be below frame.")
    if reach := _reach_after_motion(payload, history) or _stale_ik(payload, history):
        notes.append(reach)
    elif payload.get("prior") and payload["prior"][-1].get("tool") in ("move_base", "find_object"):
        if span := carton_span(ctx["exploration"], s.get("arm_fk"), task["sku"]):
            notes.append(span)
            if not lift_risk:
                notes.append(
                    "The larger absolute component tells you which map axis contributes more to the distance. "
                    "Which measured change would reduce it? Leave room for the base."
                )
    if (n := ctx["unchanged_observations"]) >= 2:
        notes.append(f"Observation unchanged for {n} turns. Which new measurement would resolve the uncertainty?")
        repeated = _repeated_query(payload, history)
        if repeated and repeated["tool"] == "show":
            notes.append(
                "The same front crop has already been delivered. It cannot add new RGB or depth. "
                "robo.find_object tests identity and depth on the full frame. Base or lift motion changes the camera viewpoint. "
                "Which different measurement would test your hypothesis? Write an executable cell."
            )
        elif repeated and repeated["result"]["capture_tick"] == payload["robot"]["ticks"]:
            fits = [
                f"[{i}] pixel {obj['pixel_xy']}, estimated bottom_xyz {[round(x, 4) for x in obj['bottom_xyz']]} m, "
                f"{obj['support_hint']}."
                for i, obj in enumerate(repeated["result"]["objects"])
                if obj["bottom_xyz"] is not None
            ]
            if fits:
                notes.append(
                    f"The repeated measurement already returned {len(fits)} 3D fit(s) at this capture tick. "
                    + " ".join(fits)
                    + " The fitted positions have not changed. Check the RGB for identity. Which fit matches the order? "
                    "For an upright match, robo.propose_grasps can test pre_xyz and xyz at this posture using the saved "
                    "bottom_xyz. If uncertain, which new viewpoint could show more of it?"
                )
    return " ".join(notes)


def _grasp_queries(calls, end):
    """Competing proposals in one cell, since the last geometry-changing call."""
    group = []
    for i in range(end, -1, -1):
        call = calls[i]
        if call["tool"] in _MOVES or call["tool"] == "find_object":
            break
        if call["tool"] == "propose_grasps":
            group.append(call)
    return group


def _matched_pose(queries, move, keys, *, turn=None, previous=None):
    """Only bind an exact arm, position and orientation with one possible source."""
    if not move or not move.get("quaternion_xyzw"):
        return None
    options = [(turn, query, i, g) for query in queries for i, g in enumerate(query["result"].get("candidates", []))]
    if previous is not None:
        _, source, _, _ = previous
        if not any(query is source for query in queries):
            options.append(previous)
    matches = [
        (origin, query, i, g)
        for origin, query, i, g in options
        if g.get("arm", move["arm"]) == move["arm"]
        and g["quaternion_xyzw"] == move["quaternion_xyzw"]
        and any(g[key] == move.get("xyz") for key in keys)
    ]
    return matches[0] if len(matches) == 1 else None


def _approach_note(payload, history):
    """Compare a commanded pre-grasp with its proposal using measured FK in the same map."""
    s = payload["sensors"]
    if s.get("operation_frame") != "map" or s.get("navigation", {}).get("pose") is None or not s.get("arm_fk"):
        return ""
    move = None
    for turn in reversed(history[-8:]):
        calls = turn["feedback"]["call_results"]
        for i in range(len(calls) - 1, -1, -1):
            call = calls[i]
            tool = call["tool"]
            if tool == "find_object":
                return ""
            if tool in _MOVES and tool != "set_gripper":
                if move is not None or tool != "move_pose" or (call.get("result") or {}).get("status") != "moved":
                    return ""
                move = call["arguments"]
            if tool != "propose_grasps":
                continue
            match = _matched_pose(_grasp_queries(calls, i), move, ("pre_xyz",))
            if match is None:
                return ""
            _, _, _, g = match
            arm = move["arm"]
            pad = s["arm_fk"][arm]["pad_xyz"]
            pre = 1000 * math.dist(g["pre_xyz"], pad)
            grasp = 1000 * math.dist(g["xyz"], pad)
            if pre >= grasp:
                return ""
            gap = s["gripper_gap_mm"][arm]["measured"]
            width = round(g["width_m"] * 1000, 2)
            delta = [round(1000 * (x - p), 1) for x, p in zip(g["xyz"], pad, strict=True)]
            contact = [round(x, 4) for x in g["contact_xyz"]]
            geometry = (
                f"Measured {arm} pad is {pre:.1f} mm from pre_xyz (approach only) and {grasp:.1f} mm from xyz (grasp). "
            )
            clearance = nominal_clearance_mm(gap)
            if clearance is not None and clearance >= width:
                geometry += f"Closing here would be {grasp:.1f} mm away from the proposed grasp. "
            geometry += (
                f"Grasp xyz minus pad in map mm: {delta}. The proposed material center contact_xyz is {contact} m. "
            )
            if gap is None:
                return (
                    geometry
                    + f"The {arm} opening is unavailable. The proposed {g['approach']} grasp spans {width:g} mm."
                )
            if clearance < width:
                return geometry + (
                    f"The {arm} encoder reads {gap:g} mm of total rack travel ({clearance:g} mm nominal clearance). "
                    f"The proposed {g['approach']} grasp spans {width:g} mm. "
                    "The nominal clearance is smaller than that width. "
                    "gripper=0 keeps the current command, -1 opens and 1 closes."
                )
            return geometry + "Did you insert to the grasp pose yet? What would a close at this height touch?"
    return ""


def measurement_note(payload, history, *, lift_risk=False):
    """Keep the original Python references alongside the public measurement after the images."""
    note = _measurement_note(payload, history)
    if history and "navigation" in payload["sensors"] and (text := _navigation_note(history[-1])):
        note = dict(type="text", text=f"{note['text']} {text}" if note else text)
    for extra in (
        _active_view(payload, history, lift_risk=lift_risk),
        _approach_note(payload, history),
        _lift_after_close(payload),
    ):
        if extra:
            note = dict(type="text", text=f"{note['text']} {extra}" if note else extra)
    sensors = payload["sensors"]
    if sensors.get("navigation", {}).get("localization") == "unavailable":
        reason = (sensors.get("last_fine_motion") or {}).get("visual_reason")
        parts = [
            f"Map pose unavailable ({reason})." if reason else "Map pose unavailable.",
            "Map translations and map arm poses need a fix. A rotation alone with "
            "robo.move_base(dyaw=...) checks the new front RGB-D view against the survey. "
            "Choose the angle from the scene. Wheel travel alone cannot restore a position.",
        ]
        if note:
            parts.append(note["text"])
        if (geometry := _grip_geometry(payload)) and geometry not in " ".join(parts):
            parts.append(geometry)
        note = dict(type="text", text=" ".join(parts))
    if span := shelf_span(sensors, payload["episode_context"]):
        parts = [note["text"]] if note else []
        parts.append(span)
        geometry = _grip_geometry(payload)
        if geometry and (not note or geometry not in note["text"]):
            parts.append(geometry)
        if not lift_risk:
            parts.append(
                "How can the robot reduce the gap to the shelf? Use your observations to choose a physical action and remeasure."
            )
        note = dict(type="text", text=" ".join(parts))
    if not history or not (refs := _saved_references(history[-1], "propose_grasps", "candidates")):
        return note
    text = (
        "Your last cell saved these Python grasp candidates: " + ", ".join(refs) + ". "
        "If using one, assign g directly from that expression and read its pose fields."
    )
    if all("nominal_ik_arms" in g for g in refs.values()):
        text += " Package contact checks and arm reach are separate. At the query joint readings, nominal IK through pre_xyz and xyz: "
        for ref, g in refs.items():
            arms = " or ".join(g["nominal_ik_arms"]) or "neither arm"
            text += f"{ref} {arms}. "
        text += " ".join(f"{a} gap {v['measured']} mm." for a, v in payload["sensors"]["gripper_gap_mm"].items())
        if any(g["nominal_ik_arms"] for g in refs.values()):
            text += " Which arm can execute the candidate you want? The example arm in the prompt does not identify a reachable arm."
        else:
            text += " Changing the base or lift changes the IK test. How would you recheck reach?"
    if any("arm" in candidate for candidate in refs.values()):
        text += (
            ' For an RGB-D candidate, use arm=g["arm"], xyz=g["pre_xyz"], quaternion_xyzw=g["quaternion_xyzw"] '
            'for approach. For insertion change only xyz to g["xyz"]. Never hard-code left or right for RGB-D.'
        )
    return dict(type="text", text=f"{note['text']} {text}" if note else text)


def _measurement_note(payload, history):
    """Emphasize a public measurement after the images, without assigning a grasp state."""
    context = payload["episode_context"]
    gaps = payload["sensors"]["gripper_gap_mm"]
    lines = []
    reach = context["last_reach_mm"]
    for arm, gap in gaps.items():
        data = context["since_close_mm"].get(arm)
        # A reach can keep a hand closed from startup. It has no closure baseline.
        if data is None and not (reach and reach["arm"] == arm and gap["target"] == 0):
            continue
        if nominal_clearance_mm(gap["measured"]) != 0:
            continue
        if gap["measured"] == 0:
            line = f"The {arm} fingers now have space for at most 0 mm of rigid material between their inner faces."
            line += " In nominal geometry the two pads have met at encoder precision."
        else:
            line = (
                f"The {arm} encoder reads {gap['measured']:g} mm of total rack travel. "
                f"The HEI jaw faces overlap by {JAW_ZERO_OVERLAP_MM:g} mm at CAD zero. "
                "This leaves no positive nominal clearance. Contact is not measured."
            )
        if data and (proposal := data.get("proposal_before_close")):
            line += f" The proposal recorded before the {arm} gripper closed was {proposal['width_mm']:g} mm wide."
        lines.append(line + " A neck of positive width does not fit in that space.")
    if not lines:
        if history:
            feedback = history[-1]["feedback"]
            calls = feedback["call_results"]
            if calls and not feedback.get("exception") and all(c["tool"] == "state" for c in calls):
                return dict(
                    type="text",
                    text=(
                        "Your last cell only read robo.state(). The robot field already contains the latest motor readings. "
                        "Reading state does not change the viewpoint. What evidence is missing and which command could obtain it?"
                    ),
                )
        return (
            _first_rise(payload, reach)
            or _base_travel(payload, history)
            or _surface_heights(payload, history)
            or _candidate_range(payload, history)
            or _crop_after_motion(payload, history)
            or _repeated_evidence(payload, history)
        )
    lines.append(
        "Check what fits between the fingers at this instant before deciding how to proceed. Earlier comments may describe a different state."
    )
    return dict(type="text", text=" ".join(lines))


def _grasp_summary(options):
    """Keep the contact geometry for each option without selecting one for the policy."""
    parts = ["propose_grasps"]
    if len(options) != 1:
        parts.append(f"{len(options)} candidates")
    for index, g in enumerate(options):
        parts.append(f"[{index}] {g['approach']} width_mm {round(g['width_m'] * 1000, 1)}")
        if "arm" in g:
            parts.append(g["arm"])
        if "nominal_ik_arms" in g:
            parts.append(f"nominal_ik_arms {g['nominal_ik_arms']}")
            parts.append(f"closing_axis {[round(v, 3) for v in g['closing_axis']]}")
            if "tilt_rad" in g:
                parts.append(f"tilt_rad {g['tilt_rad']:.3f}")
        keys = ("contact_xyz", "xyz", "quaternion_xyzw", "pre_xyz") if len(options) == 1 else ("contact_xyz",)
        for key in keys:
            parts.append(f"{key} {[round(v, 4) for v in g[key]]}")
    return " ".join(parts)


def _outcome(call):
    tool, result = call["tool"], call["result"]
    if result is None:
        return f"{tool} miss"
    if result.get("status") == "execution_failed":
        steps = result.get("executed_steps")
        suffix = f" after {steps} executed steps" if steps else ""
        return f"{tool} failed {result.get('reason', '')}{suffix}"
    if tool == "navigate":
        parts = [f"navigate {result['status']}"]
        if result["reason"]:
            parts.append(result["reason"])
        stopped = result["stopped"]
        parts.append(f"{result['frame']} stopped {stopped if stopped is not None else 'unknown'}")
        for key in ("target", "measured", "error"):
            vector = result[key]
            parts.append(f"{key} {[round(v, 4) for v in vector] if vector is not None else 'unknown'}")
        return " ".join(parts)
    if tool == "pixel_to_world" and result["world_xyz"] is not None:
        xyz = [round(v, 4) for v in result["world_xyz"]]
        return f"{result['camera']} {result['pixel_xy']} tick {result['capture_tick']} surface_m {xyz}"
    if tool == "find_object":
        objects = result["objects"]
        details = [
            f"[{i}] bottom_xyz {[round(x, 4) for x in obj['bottom_xyz']]}"
            if obj["bottom_xyz"] is not None
            else f"[{i}] no bottom ({obj.get('reason', 'unlocated')})"
            for i, obj in enumerate(objects)
        ]
        return " ".join([f"{len(objects)} candidates.", *details])
    if tool == "propose_grasps":
        if "reason" in result:
            return f"propose_grasps 0 candidates {result['reason']}"
        return _grasp_summary(result["candidates"])
    if track := result.get("tracking"):
        if "visual_start_body" in track:
            visual = track["visual_start_body"]
            observed = (
                f"RGB-D yaw {visual[2]:g} rad" if visual else f"local RGB-D unavailable ({track['local_reason']})"
            )
            return f"{tool} requested yaw {track['requested'][2]:g} rad, {observed}, map travel unknown"
        if track["measured"] is None:
            return f"{tool} travel unknown"
        requested = [round(v, 4) for v in track["requested"]]
        measured = [round(v, 4) for v in track["measured"]]
        source = f" via {track['source']}" if "wheel" in track else ""
        return f"{tool} requested {requested} measured {measured}{source}"
    if tool in _MOVES and "executed_steps" in result:
        return f"{tool} {result['status']} {result['executed_steps']} steps"
    return f"{tool} {result.get('reason') or result.get('status', 'ok')}"


def _view(robot, sensors):
    pose = (
        sensors["navigation"]["pose"] if sensors.get("operation_frame") == "map" else sensors["base_from_start_m_rad"]
    )
    if pose is None:
        return None, None
    x, y, yaw = pose
    lift = robot["measured"][-1]
    key = (round(x / 0.05), round(y / 0.05), round(math.degrees(yaw) / 15) % 24, round(lift / 50))
    front = sensors["cameras"]["front"]
    fov = front["fov_deg"]
    return key, dict(
        xy_m=[round(x, 3), round(y, 3)],
        yaw_deg=round(math.degrees(yaw) % 360, 1) % 360,
        lift_mm=round(lift),
        hfov_deg=fov[0] if fov else None,
        low_surface_m=(front.get("floor_view") or {}).get("low_surface_m"),
    )


def _search_origin(view):
    return {k: view[k] for k in ("xy_m", "yaw_deg", "lift_mm")}


def _shelf_snapshot(sensors, view, tick):
    """Keep only the occupied rectangles of this exposure, before another view supersedes them."""
    nav = sensors.get("navigation", {})
    grid = nav.get("shelf_map") or {}
    frame = grid.get("view") or {}
    survey = nav.get("map")
    if (
        view is None
        or sensors.get("operation_frame") != "map"
        or sensors.get("front_pose_source") != "rgbd_survey_wheels_lift_urdf"
        or nav.get("frame") != "map"
        or nav.get("localization") != "front_rgbd_survey_wheel_odometry"
        or nav.get("depth") != "rgbd"
        or not survey
        or (grid.get("name"), grid.get("revision")) != (survey["name"], survey["revision"])
        or frame.get("camera") != "front"
        or frame.get("source") != "rgbd"
        or frame.get("tick") != tick
        or frame.get("stamp") is None
        or frame["stamp"] != nav.get("stamp")
        or frame.get("frame_id") is None
    ):
        return None
    fields = ("name", "level", "origin", "yaw", "right_xy", "inward_xy", "size_m", "cell_m")
    geometry = [[shelf[k] for k in fields] for shelf in grid["shelves"]]
    return dict(
        basis=deepcopy((survey, geometry, _search_origin(view))),
        tick=tick,
        stamp=frame["stamp"],
        frame=frame["frame_id"],
        occupied=[tuple(map(tuple, shelf["occupied"])) for shelf in grid["shelves"]],
    )


def _shelf_change(previous, current, sensors):
    """Report one measured change between adjacent views without inferring an object or a cause."""
    if not previous or not current or previous["basis"] != current["basis"]:
        return None
    if any(current[k] <= previous[k] for k in ("tick", "stamp", "frame")):
        return None
    shelves = sensors["navigation"]["shelf_map"]["shelves"]
    largest = 0
    for i, (occupied, shelf) in enumerate(zip(previous["occupied"], shelves, strict=True)):
        width, depth = shelf["cell_m"]
        for a, b, c, d in occupied:
            for x, y, r, s in shelf["free"]:
                x0, y0, x1, y1 = max(a, x), max(b, y), min(c, r), min(d, s)
                # ShelfMap publishes rectangle edges rounded to micrometres.
                if x1 - x0 < width - 1e-6 or y1 - y0 < depth - 1e-6:
                    continue
                area = (x1 - x0) * (y1 - y0)
                if area > largest:
                    largest, index = area, i
                    center = [round(500 * (x0 + x1)), round(500 * (y0 + y1))]
    if largest:
        text = (
            f"Front frame {previous['frame']} to frame {current['frame']}, shelf_map.shelves[{index}] "
            f"near local XY {center} mm changed from occupied to measured free. "
            "A shift is possible. Compare the earlier observation with current RGB-D and check for occlusion."
        )
        return dict(type="text", text=text)


_BEARINGS = range(0, 360, 45)


def _covered(view, sensors):
    """Use the calibrated map heading for the optical field, independently of chassis yaw."""
    if view["hfov_deg"] is None:
        return None
    heading = view["yaw_deg"]
    floor = sensors["cameras"]["front"].get("floor_view") or {}
    if sensors.get("operation_frame") == "map" and "forward_xy" in floor:
        forward = floor["forward_xy"]
        if forward is None:
            return None
        heading = math.degrees(math.atan2(forward[1], forward[0]))
    return {a for a in _BEARINGS if abs(math.remainder(a - heading, 360)) <= view["hfov_deg"] / 2}


def _unseen(views, current):
    x, y, _, lift = current
    seen = set()
    for (a, b, _, h), (_, covered) in views.items():
        if (a, b, h) == (x, y, lift):
            seen.update(covered)
    return [angle for angle in _BEARINGS if angle not in seen]


def _remember(entries, key, row, limit):
    entries.pop(key, None)
    entries[key] = row
    if len(entries) > limit:
        entries.pop(next(iter(entries)))


def _reach_request(motions, hands, tick):
    # Only one motion can be attributed to an observed pair of exposures.
    if not hands or len(motions) != 1:
        return None
    call = motions[0]
    if call["tool"] not in ("move_pose", "move_delta") or call["result"].get("status") != "moved":
        return None
    args = call["arguments"]
    side = args["arm"]
    start = hands[side]["pad_xyz"]
    delta = args.get("dxyz")
    if args.get("xyz") is not None:
        delta = [x - s for x, s in zip(args["xyz"], start, strict=True)]
    if delta is None:
        return None
    return side, tick, start, [round(x * 1000, 2) for x in delta]


def _reach_feedback(request, hands, tick):
    if request is None or hands is None:
        return None
    side, before, start, requested = request
    end = hands[side]["pad_xyz"]
    measured = [round(1000 * (x - s), 2) for x, s in zip(end, start, strict=True)]
    error = [round(r - m, 2) for r, m in zip(requested, measured, strict=True)]
    return dict(arm=side, from_tick=before, to_tick=tick, requested=requested, measured=measured, error=error)


def split_cell_notes(code):
    """Separate the model's leading public notes from its executable cell."""
    lines = code.strip().splitlines()
    start = 0
    notes = {}
    for line in lines:
        if line.strip() and not line.lstrip().startswith("#"):
            break
        start += 1
        key, sep, value = line.lstrip()[1:].partition(":")
        key = key.strip().lower()
        if sep and key in ("hypothesis", "pending"):
            notes[key] = value.strip()
    return notes if start < len(lines) else {}, "\n".join(lines[start:])


def _recent_code(code, has_proposal, turn):
    """Keep a real binding for the latest query, never a comment or an unexecuted branch."""
    if not has_proposal:
        return code if len(code) <= 100 else code[:97] + "..."
    if len(code) <= 512:
        return code
    pairs = _query_assignments(turn, "propose_grasps")
    if not pairs or pairs[-1][0] is None:
        return "# Long cell omitted. Saved name for the last propose_grasps result is unknown."
    assignment = ast.get_source_segment(turn["code"], pairs[-1][0])
    return assignment if len(assignment) <= 512 else assignment[:509] + "..."


class EpisodeContext:
    """Record one transition per executed cell, even if the same request is inspected twice."""

    def __init__(self):
        self.recent = deque(maxlen=6)
        self.planogram = None
        self.without_motion = 0
        self._previous = self._current = None
        self._previous_shelf = self._current_shelf = None
        self._unchanged = self._pending = 0
        self.notes = {}
        self.views = {}  # Each bucket keeps the latest public view and its cumulative angular coverage.
        self._coverage = None
        self._bearings = deque(maxlen=6)
        self.findings = {}
        self.view_key = self.view = self.tick = None
        self._late_searches = []
        self.hands = self.reach = None
        self._grasp_query = self._last_pose = self._positioned = None
        self._closing = {}
        self._closed_at = {}
        self._bottles = {}
        self._pending_open = {}
        self.turn = self.queries = 0

    @property
    def tracking_grasp(self):
        return bool(self._bottles)

    def _since_close(self, sensors):
        """Measure pad travel from closure. No contact or grasp state is inferred."""
        if self._pending_open:
            self._check_openings(sensors["gripper_gap_mm"], self.tick)
        closing, self._closing = self._closing, {}
        if not self.hands and sensors.get("operation_frame") != "map":
            return {}
        for arm, proposal in closing.items():
            gap = sensors["gripper_gap_mm"][arm]["measured"]
            pad = self.hands[arm]["pad_xyz"] if self.hands else None
            self._closed_at[arm] = self.turn, self.tick, gap, pad, proposal
        result = {}
        for arm, (turn, tick, gap, start, proposal) in self._closed_at.items():
            end = self.hands[arm]["pad_xyz"] if self.hands else None
            result[arm] = dict(
                after_turn=turn,
                from_tick=tick,
                to_tick=self.tick,
                gap_then=gap,
                gap_now=sensors["gripper_gap_mm"][arm]["measured"],
                pad_travel=[round(1000 * (x - s), 2) for x, s in zip(end, start, strict=True)]
                if start is not None and end is not None
                else None,
            )
            if proposal is not None:
                result[arm]["proposal_before_close"] = deepcopy(proposal)
        return result

    def _bind_pose(self, move):
        # A search can refresh the scene between pre-grasp, approach and close.
        # Only an exact command by the same arm can carry a candidate across queries.
        turn, queries = self._grasp_query or (None, ())
        prior = self._positioned if self._last_pose and self._last_pose["arm"] == move["arm"] else None
        self._positioned = _matched_pose(queries, move, ("pre_xyz", "xyz"), turn=turn, previous=prior)
        self._last_pose = move

    def _proposal_at_close(self, arm):
        self._bottles.pop(arm, None)
        turn, queries = self._grasp_query or (None, ())
        if self._positioned:
            turn, query, index, g = self._positioned
            if self._last_pose["arm"] != arm or self._last_pose["xyz"] != g["xyz"]:
                return None
        elif self._last_pose is None and len(queries) == 1 and len(queries[0]["result"].get("candidates", [])) == 1:
            (query,) = queries
            (g,) = query["result"]["candidates"]
        else:
            return None
        if g.get("arm", arm) != arm:
            return None
        args = query["arguments"]
        proposal = dict(
            turn=turn, sku=args.get("sku"), width_mm=round(g["width_m"] * 1000, 1), contact_xyz=g["contact_xyz"].copy()
        )
        if "arm" in g:
            proposal.update(arm=g["arm"], frame_id=query["result"]["frame_id"])
        if self._positioned:
            from ..perception.in_hand import BottleTrack

            self._bottles[arm] = BottleTrack(query, g)
            proposal.update(index=index, arm=arm, approach=g["approach"])
            if args.get("bottom_xyz") is not None:
                proposal["pad_above_bottom_mm"] = round(1000 * (g["xyz"][2] - args["bottom_xyz"][2]), 1)
        return proposal

    def _check_opening(self, arm, gap, *, tick=None):
        if arm not in self._pending_open or gap is None:
            return
        baseline, reclosed = self._pending_open[arm]
        if gap > baseline:
            self._pending_open.pop(arm)
            self._closed_at.pop(arm, None)
            self._closing.pop(arm, None)
        elif reclosed is not None and tick is not None and tick > reclosed:
            # The first fresh reading after reclose did not confirm the short open.
            self._pending_open.pop(arm)

    def _check_openings(self, gaps, tick):
        for arm in tuple(self._pending_open):
            self._check_opening(arm, gaps[arm]["measured"], tick=tick)

    def _record_grip(self, call):
        from .odometry import grip_endpoints_mm, opening_baseline_mm

        args = call.get("arguments", {})
        grip = args.get("gripper", "hold")
        result = call["result"]
        if grip in ("hold", 0):
            return
        # A failed read after driving an open command invalidates the old close baseline.
        if result.get("status") != "moved" and not (grip < 0 and result.get("executed_steps")):
            return
        arm = args["arm"]
        start, end = grip_endpoints_mm(grip, result.get("tracking"))
        self._check_opening(arm, start)
        # A delayed opening can take effect during the following close command.
        # Use the direct endpoint when available. Rounded deltas can lose a hundredth of a mm.
        sample = result.get("close_sample")
        self._check_opening(arm, sample["gap_mm"] if sample is not None else end)
        if grip < 0:
            if arm in self._bottles and self._last_pose and self._last_pose["arm"] == arm:
                self._last_pose = self._positioned = None
            self._pending_open.pop(arm, None)
            # A short pulse can be superseded between motor updates. Keep the original close until
            # the encoders show widening, including a delayed response before the next close command.
            if (
                (arm in self._closed_at or arm in self._closing)
                and start is not None
                and end is not None
                and end <= start
                and result["tracking"]["requested"][-1] < 0
            ):
                self._pending_open[arm] = opening_baseline_mm(result["tracking"]), None
                return
            self._closed_at.pop(arm, None)
            self._closing.pop(arm, None)
            return
        if arm in self._pending_open:
            baseline, reclosed = self._pending_open[arm]
            if sample and reclosed is None:
                # The close receipt can precede the next independent motor reading.
                self._pending_open[arm] = baseline, sample["tick"]
            else:
                self._pending_open.pop(arm)
        if arm not in self._closed_at and arm not in self._closing:
            # Reasserting the same target must not erase an earlier test lift.
            proposal = self._proposal_at_close(arm)
            if sample is None:
                # Offline traces only recorded encoders at observation boundaries.
                self._closing.setdefault(arm, proposal)
            else:
                self._closed_at[arm] = self.turn, sample["tick"], sample["gap_mm"], sample["pad_xyz"], proposal

    def observe(self, images, robot, sensors):
        self._current = (tuple(robot["measured"]), tuple(robot["target"]), tuple(images))
        self._pending = 0
        # Tiny motor roundoff during inference must not erase a visually identical exposure.
        # Targets stay exact. Keep the first sample as the reference so slow drift cannot accumulate.
        if (
            self._previous is not None
            and self._previous[1] == self._current[1]
            and all(abs(a - b) <= math.ulp(1.0) for a, b in zip(self._previous[0], self._current[0], strict=True))
            and all(repeated_rgb(a, b) for a, b in zip(self._previous[2], self._current[2], strict=True))
        ):
            self._current = self._previous
            self._pending = self._unchanged + 1
        self.tick = robot["ticks"]
        self.hands = sensors.get("arm_fk")
        self.view_key, self.view = _view(robot, sensors)
        self._current_shelf = _shelf_snapshot(sensors, self.view, self.tick)
        views = self.views.copy()
        sampled = None
        if self.view is not None:
            previous, covered = views.get(self.view_key, ({}, set()))
            sampled = _covered(self.view, sensors)
            self._coverage = covered | sampled if sampled is not None else covered
            self.view.update(observations=previous.get("observations", 0) + 1, turn=self.turn + 1)
            if self._late_searches:
                # Several cameras can be recaptured at one pose. Never project an earlier exposure onto it.
                for tick, frame_id, search in self._late_searches:
                    if tick != self.tick:
                        continue
                    self.view["last_search"] = search
                    for key, item in self.findings.items():
                        if item["turn"] == self.turn and item["frame_id"] == frame_id:
                            self.findings[key] = dict(item, seen_from=_search_origin(self.view))
            elif "last_search" in previous and _search_origin(previous) == _search_origin(self.view):
                self.view["last_search"] = previous["last_search"]
            _remember(views, self.view_key, (self.view, self._coverage), 64)
        return dict(
            recent=list(self.recent),
            planogram=self.planogram,
            unchanged_observations=self._pending,
            turns_without_motion_call=self.without_motion,
            model_notes=self.notes.copy(),
            last_reach_mm=_reach_feedback(self.reach, self.hands, self.tick),
            since_close_mm=self._since_close(sensors),
            exploration=dict(
                turn=self.turn + 1,
                views=[view for view, _ in list(views.values())[-6:]],
                unseen_bearings_deg=_unseen(views, self.view_key) if sampled is not None else None,
                searches=self.queries,
                findings=list(self.findings.values()),
            ),
        )

    def student_observation(self, task, robot, sensors, history, images, depth_sources, *, front=None, self_mask=None):
        """Build the same causal history and notes for live decisions and independent SFT checks."""
        from .decision import Decisions

        state = self.observe(images, robot, sensors)
        for arm in self._bottles.keys() - state["since_close_mm"].keys():
            del self._bottles[arm]
        if self._bottles and sensors.get("operation_frame") == "map":
            poses = {
                arm: track.observe(arm, task.get("sku"), self.tick, sensors, images, front, self_mask)
                for arm, track in self._bottles.items()
            }
            sensors = dict(sensors, bottle_pose=poses)
        elif "bottle_pose" in sensors:
            raise ValueError("Bottle pose without a matched grasp")
        payload = dict(
            task=task,
            robot=robot,
            prior=Decisions.prior(history),
            depth_sources=depth_sources,
            sensors=sensors,
            episode_context=state,
        )
        payload["episode_context"]["recent"] = _motion_echo(payload, history)
        lift_note = lift_clearance_note(sensors["navigation"], robot, payload["prior"]) if self._current_shelf else None
        notes = [
            clearance_note(sensors.get("navigation", {})),
            measurement_note(payload, history, lift_risk=lift_note is not None),
            grip_note(payload) or height_note(payload) or self.bearing_note(payload),
            translation_note(payload, history),
            _shelf_change(self._previous_shelf, self._current_shelf, sensors),
            lift_note,
        ]
        return payload, [note for note in notes if note]

    def bearing_note(self, payload):
        """Describe a return to an earlier view, without selecting an action."""
        state = payload["episode_context"]
        if (
            self.view_key is None
            or payload["sensors"].get("operation_frame") != "map"
            or payload["task"].get("task") != "restock"
            or state["since_close_mm"]
        ):
            return None
        x, y, angle, lift = self.view_key
        headings = [(angle, self.view["yaw_deg"])]
        for key, yaw in reversed(self._bearings):
            if key is None or (key[0], key[1], key[3]) != (x, y, lift):
                break
            if key[2] != headings[-1][0]:
                headings.append((key[2], yaw))
        if not any(k == angle for k, _ in headings[2:]):
            return None
        order = [a for _, a in reversed(headings)]
        text = (
            f"At about the same map XY and lift your recent distinct headings in degrees were {order}. "
            "You returned to a view you already sampled. "
        )
        unseen = state["exploration"]["unseen_bearings_deg"]
        if unseen:
            offsets = [round(math.radians(math.remainder(a - order[-1], 360)), 3) for a in unseen]
            text += (
                f"Unseen sampled map bearings {unseen} degrees have signed offsets {offsets} radians "
                "from current heading, in the same order. "
            )
        elif unseen == []:
            text += (
                "The sampled bearings have all been in a field of view here. The view can still miss occluded items. "
            )
        text += "What different measurement could reveal the source? Decide from current evidence and write one executable cell."
        return dict(type="text", text=text)

    def _record_search(self, result):
        camera, sku = result["camera"], result["query"]
        search = dict(
            turn=self.turn,
            camera=camera,
            sku=sku,
            candidates=len(result["objects"]),
            located=sum(o["bottom_xyz"] is not None for o in result["objects"]),
            hints=dict(Counter(o["support_hint"] for o in result["objects"])),
        )
        if result["objects"] and "match" in result["objects"][0]:
            search["match"] = result["objects"][0]["match"]
        view = None
        if result["capture_tick"] != self.tick:
            self._late_searches.append((result["capture_tick"], result["frame_id"], search))
        elif self.view is not None:
            view = _search_origin(self.view)
            self.views[self.view_key] = dict(self.view, last_search=search), self._coverage
        for index, obj in enumerate(result["objects"]):
            hint = obj["support_hint"]
            xyz = obj["bottom_xyz"]
            item = dict(
                turn=self.turn,
                camera=camera,
                query=sku,
                frame_id=result["frame_id"],
                pixel_xy=obj["pixel_xy"],
                support_hint=hint,
                bottom_xyz=[round(x, 4) for x in xyz] if xyz is not None else None,
                seen_from=view,
            )
            for field in ("cap_patch_xyz", "reason", "visible_z_m", "box_xyxy", "match"):
                if field in obj:
                    item[field] = deepcopy(obj[field])
            self._remember_finding(item, index)

    def _remember_finding(self, item, index):
        # Same-frame ranks are distinct. Associate 3D sites only across
        # exposures, with the same 10 mm distance as the shelf map.
        xyz = item["bottom_xyz"]
        frame_id = item["frame_id"]
        source = (item["camera"], item["query"], item["support_hint"])
        key = (*source, frame_id if xyz is not None else None, index)
        if xyz is not None and key not in self.findings:
            closest, distance = None, 0.01
            for past, previous in self.findings.items():
                if past[:3] != source or past[3] in (None, frame_id):
                    continue
                gap = math.dist(xyz, previous["bottom_xyz"])
                if gap < distance:
                    closest, distance = past, gap
            if closest is not None:
                del self.findings[closest]
        _remember(self.findings, key, item, 6)

    def record(self, turn):
        for track in self._bottles.values():
            track.commit()
        self.turn += 1
        self._late_searches.clear()
        self._bearings.append((self.view_key, self.view["yaw_deg"] if self.view is not None else None))
        if self.view is not None:
            _remember(self.views, self.view_key, (self.view, self._coverage), 64)
        notes, code = split_cell_notes(turn["code"])
        self.notes.update({key: value[:120] for key, value in notes.items()})
        feedback = turn["feedback"]
        calls = feedback["call_results"]
        motions = []
        last_proposal = None
        searches = {}
        self._closing.clear()
        for i, call in enumerate(calls):
            if call["tool"] == "state" and self._pending_open:
                # The arm can open and reclose before the next decision boundary.
                reading = call["result"]
                self._check_openings(gripper_gap_mm(reading), reading["ticks"])
            if call["tool"] == "get_planogram" and call["result"].get("status") != "execution_failed":
                self.planogram = call["result"].copy()
            if call["tool"] == "find_object" and call["result"].get("hint_only"):
                # Ranks can change when a repeated fit loses depth. Associate only
                # the last complete list per exposure and SKU with earlier views.
                result = call["result"]
                self.queries += 1
                key = result["camera"], result["query"], result["frame_id"]
                searches.pop(key, None)
                searches[key] = result
            if call["tool"] == "propose_grasps":
                last_proposal = call
                self._grasp_query = self.turn, _grasp_queries(calls, i)
            if call["tool"] == "find_object":
                self._grasp_query = None
            if call["tool"] in ("find_object", "propose_grasps") and self._positioned is None:
                self._last_pose = None
            if call["tool"] in _MOVES:
                if call["tool"] == "move_pose" and call["result"].get("status") == "moved":
                    self._bind_pose(call["arguments"])
                elif call["tool"] != "set_gripper":
                    self._grasp_query = self._last_pose = self._positioned = None
                motions.append(call)
                self._record_grip(call)
        for result in searches.values():
            self._record_search(result)
        self.reach = _reach_request(motions, self.hands, self.tick)
        self.hands = None
        self.without_motion = 0 if motions else self.without_motion + 1
        recent = calls[-3:]
        if last_proposal is not None and last_proposal not in recent:
            recent.insert(0, last_proposal)
        # Grasp summaries contain at most three indexed candidates. Keep each coordinate vector intact.
        outcomes = [
            _outcome(call) if call["tool"] == "propose_grasps" else shorten(_outcome(call), 160) for call in recent
        ]
        if error := feedback["exception"]:
            outcomes.insert(0, shorten(f"{error['type']} {error['message']}", 160))
        summary = ", ".join(outcomes) or ("printed" if feedback.get("stdout") else "no calls")
        self.recent.append(dict(code=_recent_code(code, last_proposal is not None, turn), feedback=summary))
        self._unchanged, self._pending = self._pending, 0
        self._previous, self._current = self._current, None
        camera_moved = any(c["tool"] in ("move_base", "navigate", "set_lift") for c in motions)
        self._previous_shelf = None if camera_moved else self._current_shelf
        self._current_shelf = None
        self.view = self.view_key = self._coverage = self.tick = None
