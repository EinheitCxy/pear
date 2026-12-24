"""Bounded, episode-local notes, observations and executed cells."""

import ast
import math
from collections import Counter, deque
from copy import deepcopy
from textwrap import shorten

from ..ari.schemas import MOBILE, MOTION
from ..perception.camera import repeated_rgb

VERTICAL_GRASP_SPAN_MM = 613
_MOVES = (MOBILE.keys() | MOTION.keys()) - {"finish"}


def _base_travel(payload, history):
    """Show up to three chassis receipts from the same six cells as recent."""
    if not history:
        return None
    latest = history[-1]["feedback"]["call_results"]
    if not any(call["tool"] == "move_base" for call in latest):
        return None
    tracks = [
        call["result"].get("tracking")
        for cell in history[-6:]
        for call in cell["feedback"]["call_results"]
        if call["tool"] == "move_base"
    ]
    if not tracks[-1] or tracks[-1]["measured"] is None:
        return None

    def display(vector):
        x, y, yaw = vector
        return [round(1000 * x, 1), round(1000 * y, 1), round(math.degrees(yaw), 1)]

    lines = ["Recent chassis motions in [world X mm, world Y mm, yaw degrees], oldest first."]
    for track in tracks[-3:]:
        if track and track["measured"] is not None:
            lines.append(f"Requested {display(track['requested'])}, measured {display(track['measured'])}.")
    hands = []
    for arm, grip in payload["episode_context"]["since_close_mm"].items():
        start, end = grip["gap_then"], grip["gap_now"]
        if start is not None and end is not None and end > 0:
            hands.append(f"{arm} opening {start:g} to {end:g} mm, net pad travel XYZ {grip['pad_travel']} mm.")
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

    def single(turn):
        feedback = turn["feedback"]
        calls = feedback["call_results"]
        return calls[0] if len(calls) == 1 and not feedback.get("exception") else None

    call = single(history[-1])
    crop = None
    if call and call["tool"] == "show" and len(history) > 1:
        crop = call["result"]
        if crop["camera"] != "front":
            return None
        x, y, r, b = crop["box_xyxy"]
        call = single(history[-2])
    if not call or call["tool"] != "find_object":
        return None
    result = call["result"]
    if (
        result.get("camera") != "front"
        or result["query"] != payload["task"]["sku"]
        or result["capture_tick"] != payload["robot"]["ticks"]
    ):
        return None

    lines = []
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
    if not lines:
        return None
    if crop:
        lines.insert(
            0,
            f"The last image is your {r - x}x{b - y} px crop from front. Repeating a crop does not increase the resolution.",
        )
    lines.append(
        f"Nominal maximum horizontal span for a vertical top grasp is {VERTICAL_GRASP_SPAN_MM} mm before joint limits. "
        "Compare the current view and reach. What changes the evidence available to you?"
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
            "What evidence in the current full view could update the product's identity and 3D location?"
        ),
    )


def _repeated_evidence(payload, history):
    """Compare successful front queries within both the current streak and the six visible cells."""
    context = payload["episode_context"]
    if len(history) < 2 or context["since_close_mm"] or context["unchanged_observations"] < 2:
        return None

    def evidence(turn):
        feedback = turn["feedback"]
        calls = feedback["call_results"]
        if feedback.get("exception") or not calls or any(c["tool"] != "image" for c in calls[1:]):
            return None
        tool, result = calls[0]["tool"], calls[0]["result"]
        if tool not in ("show", "find_object") or result["camera"] != "front":
            return None
        if tool == "show":
            return tool, result["box_xyxy"]
        if result["query"] == payload["task"]["sku"]:
            return tool, result["objects"]

    latest = evidence(history[-1])
    recent = history[-min(6, context["unchanged_observations"]) : -1]
    if not latest or not any(evidence(turn) == latest for turn in recent):
        return None
    tool, value = latest
    if tool == "show":
        text = (
            f"You already inspected front crop {value} on this nearly unchanged view. "
            "The same crop does not increase resolution."
        )
    else:
        count = len(value)
        located = sum(item["bottom_xyz"] is not None for item in value)
        text = (
            f"The repeated front search for {payload['task']['sku']} returned the same "
            f"{count} candidate{'s' if count != 1 else ''}, with {located} 3D fit{'s' if located != 1 else ''}."
        )
    return dict(type="text", text=text)


def _candidate_heights(payload):
    """Contrast visible tops with same-order support hypotheses, never an instance identity."""
    result = next((c["result"] for c in reversed(payload["prior"]) if c.get("tool") == "find_object"), None)
    if not result or result["query"] != payload["task"]["sku"]:
        return None
    if any(o["support_hint"] == "possible_floor_carton" for o in result["objects"]):
        return None
    floor = sorted({round(1000 * item["bottom_xyz"][2], 1) for item in _low_fits(payload)})
    if not floor:
        return None
    height = round(1000 * payload["task"]["package_height_m"], 1)
    tops = []
    for i, obj in enumerate(result["objects"], 1):
        if obj["bottom_xyz"] is not None:
            z = round(1000 * (obj["bottom_xyz"][2] + payload["task"]["package_height_m"]), 1)
        elif obj.get("cap_patch_xyz"):
            z = round(1000 * obj["cap_patch_xyz"][2], 1)
        else:
            continue
        tops.append(f"Box {i}: top Z {z:g}, possible heights {[round(z - base, 1) for base in floor]}.")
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
        note = _pad_distances(payload, readings)
    else:
        note = _bottle_offsets(payload, readings)
    tilts = [f"pixel {p['pixel_xy']} = {p['surface_tilt_deg']:g}" for p in readings if "surface_tilt_deg" in p]
    if not tilts:
        return note
    text = (
        "Local depth patch tilt in degrees from horizontal for "
        + ", ".join(tilts)
        + ". Zero means horizontal, 90 means vertical. A steep surface can be a side wall. "
        "Check whether the pixel could be a cap or a shelf top."
    )
    return dict(type="text", text=f"{note['text']} {text}" if note else text)


def _bottle_offsets(payload, readings):
    """Compare the selected surfaces with past fits without assuming the item stayed there."""
    points = [round(1000 * point["world_xyz"][2], 1) for point in readings]
    fits = _low_fits(payload)
    if not fits:
        return None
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
    text = (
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
    return dict(type="text", text=text)


def _first_rise(payload, reach):
    """Compare a lift from the closing pose with the ordered package, without inferring contact."""
    if not reach or reach["requested"][2] <= 0:
        return None
    arm = reach["arm"]
    grip = payload["episode_context"]["since_close_mm"].get(arm)
    gap = payload["sensors"]["gripper_gap_mm"][arm]["measured"]
    if not grip or grip["from_tick"] != reach["from_tick"] or gap is None or gap <= 0:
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


def _grasp_references(turn):
    """Map unambiguous Python references to the candidates saved by the last cell."""
    feedback = turn["feedback"]
    results = [c["result"] for c in feedback["call_results"] if c["tool"] == "propose_grasps"]
    if not results or feedback.get("exception"):
        return {}
    nodes = list(ast.walk(ast.parse(turn["code"])))
    # Without loops each call site runs at most once. Only match receipts to
    # source order if every proposal ran, including those inside conditionals.
    queries = [
        n
        for n in nodes
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "propose_grasps"
    ]
    if len(queries) != len(results) or any(isinstance(n, ast.For) for n in nodes):
        return {}
    queries.sort(key=lambda n: (n.lineno, n.col_offset))
    names = {n.value: n.targets[0].id for n in nodes if isinstance(n, ast.Assign)}
    stores = Counter(n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    return {
        f'{name}["candidates"][{index}]': candidate
        for query, result in zip(queries, results, strict=True)
        if (name := names.get(query)) and stores[name] == 1
        for index, candidate in enumerate(result["candidates"])
    }


def measurement_note(payload, history):
    """Keep the original Python references alongside the public measurement after the images."""
    note = _measurement_note(payload, history)
    if not history or not (refs := _grasp_references(history[-1])):
        return note
    text = (
        "Your last cell saved these Python grasp candidates: " + ", ".join(refs) + ". "
        "If using one, assign g directly from that expression and read its pose fields."
    )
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
        if gap["measured"] != 0:
            continue
        line = f"The {arm} fingers now have space for at most 0 mm of rigid material between their inner faces."
        if data and (proposal := data.get("proposal_before_close")):
            line += f" The last grasp proposal was for {proposal['width_mm']:g} mm."
        lines.append(
            line + " The two pads have met at encoder precision. A neck of positive width does not fit in that space."
        )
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
        keys = ("contact_xyz", "xyz", "quaternion_xyzw", "pre_xyz") if len(options) == 1 else ("contact_xyz",)
        for key in keys:
            parts.append(f"{key} {[round(v, 4) for v in g[key]]}")
    return " ".join(parts)


def _outcome(call):
    tool, result = call["tool"], call["result"]
    if result is None:
        return f"{tool} miss"
    if result.get("status") == "execution_failed":
        return f"{tool} failed {result.get('reason', '')}"
    if tool == "pixel_to_world" and result["world_xyz"] is not None:
        xyz = [round(v, 4) for v in result["world_xyz"]]
        return f"{result['camera']} {result['pixel_xy']} tick {result['capture_tick']} surface_m {xyz}"
    if tool == "find_object":
        objects = result["objects"]
        located = sum(obj["bottom_xyz"] is not None for obj in objects)
        reason = next((obj["reason"] for obj in objects if obj.get("reason")), "")
        return f"{len(objects)} candidates, {located} located {reason}".strip()
    if tool == "propose_grasps":
        if "reason" in result:
            return f"propose_grasps 0 candidates {result['reason']}"
        return _grasp_summary(result["candidates"])
    if track := result.get("tracking"):
        if track["measured"] is None:
            return f"{tool} travel unknown"
        requested = [round(v, 4) for v in track["requested"]]
        measured = [round(v, 4) for v in track["measured"]]
        return f"{tool} requested {requested} measured {measured}"
    if tool in _MOVES and "executed_steps" in result:
        return f"{tool} {result['status']} {result['executed_steps']} steps"
    return f"{tool} {result.get('reason') or result.get('status', 'ok')}"


def _view(robot, sensors):
    pose = sensors["base_from_start_m_rad"]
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
        low_surface_m=front.get("floor_view", {}).get("low_surface_m"),
    )


def _unseen(views, current):
    """Sample relative horizontal headings at this XY and lift. Occlusion stays unknown."""
    if current is None or views[current]["hfov_deg"] is None:
        return None
    x, y, _, lift = current
    nearby = [v for (a, b, _, h), v in views.items() if (a, b, h) == (x, y, lift) and v["hfov_deg"] is not None]
    return [
        angle
        for angle in range(0, 360, 45)
        if not any(abs((angle - v["yaw_deg"] + 180) % 360 - 180) <= v["hfov_deg"] / 2 for v in nearby)
    ]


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


def _recent_code(code, has_proposal):
    """Keep the binding of the latest grasp query so later cells can use its full result."""
    if not has_proposal:
        return code if len(code) <= 100 else code[:97] + "..."
    if len(code) <= 512:
        return code
    # Leave room for both ellipses and for the assignment before the method name.
    width = 512 - 6
    start = max(0, min(code.rfind("propose_grasps") - 100, len(code) - width))
    end = start + width
    return ("..." if start else "") + code[start:end] + ("..." if end < len(code) else "")


class EpisodeContext:
    """Record one transition per executed cell, even if the same request is inspected twice."""

    def __init__(self):
        self.recent = deque(maxlen=6)
        self.planogram = None
        self.without_motion = 0
        self._previous = self._current = None
        self._unchanged = self._pending = 0
        self.notes = {}
        self.views = {}
        self.findings = {}
        self.view_key = self.view = self.tick = None
        self.hands = self.reach = None
        self._proposal = None
        self._closing = {}
        self._closed_at = {}
        self.turn = self.queries = 0

    def _since_close(self, sensors):
        """Measure from the first observation after a close, without inferring contact."""
        closing, self._closing = self._closing, {}
        if not self.hands:
            return {}
        for arm, proposal in closing.items():
            gap = sensors["gripper_gap_mm"][arm]["measured"]
            self._closed_at[arm] = self.turn, self.tick, gap, self.hands[arm]["pad_xyz"], proposal
        result = {}
        for arm, (turn, tick, gap, start, proposal) in self._closed_at.items():
            end = self.hands[arm]["pad_xyz"]
            result[arm] = dict(
                after_turn=turn,
                from_tick=tick,
                to_tick=self.tick,
                gap_then=gap,
                gap_now=sensors["gripper_gap_mm"][arm]["measured"],
                pad_travel=[round(1000 * (x - s), 2) for x, s in zip(end, start, strict=True)],
            )
            if proposal is not None:
                result[arm]["proposal_before_close"] = deepcopy(proposal)
        return result

    def _record_grip(self, call):
        args = call.get("arguments", {})
        grip = args.get("gripper", "hold")
        if grip in ("hold", 0) or call["result"].get("status") != "moved":
            return
        arm = args["arm"]
        if grip < 0:
            self._closed_at.pop(arm, None)
            self._closing.pop(arm, None)
        elif arm not in self._closed_at:
            # Reasserting the same target must not erase an earlier test lift.
            proposal = self._proposal
            if proposal and proposal.get("arm", arm) != arm:
                proposal = None
            self._closing.setdefault(arm, proposal)

    def observe(self, images, robot, sensors):
        self._current = (tuple(robot["measured"]), tuple(robot["target"]), tuple(images))
        self._pending = 0
        if self._previous is not None and self._previous[:2] == self._current[:2]:
            if all(repeated_rgb(a, b) for a, b in zip(self._previous[2], self._current[2], strict=True)):
                # Compare against the first exposure of the streak so slow drift cannot accumulate.
                self._current = self._previous
                self._pending = self._unchanged + 1
        self.tick = robot["ticks"]
        self.hands = sensors.get("arm_fk")
        self.view_key, self.view = _view(robot, sensors)
        views = self.views.copy()
        if self.view is not None:
            previous = views.get(self.view_key, {})
            self.view.update(observations=previous.get("observations", 0) + 1, turn=self.turn + 1)
            if "last_search" in previous:
                self.view["last_search"] = previous["last_search"]
            _remember(views, self.view_key, self.view, 64)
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
                views=list(views.values())[-6:],
                unseen_bearings_deg=_unseen(views, self.view_key),
                searches=self.queries,
                findings=list(self.findings.values()),
            ),
        )

    def _record_search(self, result):
        self.queries += 1
        camera, sku = result["camera"], result["query"]
        # An explicit recapture after a move must not inherit the old viewpoint.
        view = self.view if result["capture_tick"] == self.tick else None
        if view is not None:
            view = {k: view[k] for k in ("xy_m", "yaw_deg", "lift_mm")}
            search = dict(
                turn=self.turn,
                camera=camera,
                sku=sku,
                candidates=len(result["objects"]),
                located=sum(o["bottom_xyz"] is not None for o in result["objects"]),
                hints=dict(Counter(o["support_hint"] for o in result["objects"])),
            )
            self.views[self.view_key] = dict(self.views[self.view_key], last_search=search)
        for index, obj in enumerate(result["objects"]):
            hint = obj["support_hint"]
            xyz = obj["bottom_xyz"]
            # Keep separate 3D sites for same-SKU bottles. 2D ranks only describe one snapshot.
            site = tuple(round(v / 0.05) for v in xyz) if xyz is not None else index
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
            if "cap_patch_xyz" in obj:
                item["cap_patch_xyz"] = obj["cap_patch_xyz"].copy()
            _remember(self.findings, (camera, sku, hint, site), item, 6)

    def record(self, turn):
        self.turn += 1
        if self.view is not None:
            _remember(self.views, self.view_key, self.view, 64)
        notes, code = split_cell_notes(turn["code"])
        self.notes.update({key: value[:120] for key, value in notes.items()})
        feedback = turn["feedback"]
        calls = feedback["call_results"]
        motions = []
        last_proposal = None
        self._closing.clear()
        for call in calls:
            if call["tool"] == "get_planogram" and call["result"].get("status") != "execution_failed":
                self.planogram = call["result"].copy()
            if call["tool"] == "find_object" and call["result"].get("hint_only"):
                self._record_search(call["result"])
            if call["tool"] == "propose_grasps":
                last_proposal = call
                options = call["result"].get("candidates", [])
                self._proposal = None
                if len(options) == 1:
                    g = options[0]
                    self._proposal = dict(
                        turn=self.turn,
                        sku=call["arguments"].get("sku"),
                        width_mm=round(g["width_m"] * 1000, 1),
                        contact_xyz=g["contact_xyz"].copy(),
                    )
                    if "arm" in g:
                        self._proposal.update(arm=g["arm"], frame_id=call["result"]["frame_id"])
            if call["tool"] in _MOVES:
                motions.append(call)
                self._record_grip(call)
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
        self.recent.append(dict(code=_recent_code(code, last_proposal is not None), feedback=summary))
        self._unchanged, self._pending = self._pending, 0
        self._previous, self._current = self._current, None
        self.view = self.view_key = self.tick = None
