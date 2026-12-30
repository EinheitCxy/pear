"""Workspace comparisons from measured mounts, map surfaces and recent RGB-D fits."""

import math

import numpy as np

from ..robot.arm_fk import PAD_SPAN_MM, VERTICAL_GRASP_SPAN_MM
from ..robot.driver import lift_min_height_mm, lift_position_tolerance_mm
from ..robot.stl import nominal_clearance_mm


def _descent_start(prior, target):
    """The receipt's requested delta is relative to the encoder at command start."""
    if not prior or prior[-1].get("tool") != "set_lift":
        return None
    call = prior[-1]
    result = call.get("result") or {}
    track = result.get("tracking") or {}
    goal = call.get("arguments", {}).get("height_mm")
    if (
        result.get("status") == "moved"
        and track.get("source") == "lift_encoder_mm"
        and goal is not None
        and abs(goal - target) < lift_position_tolerance_mm
        and track.get("requested")
        and track["requested"][0] < 0
        and track.get("measured")
        and track["measured"][0] <= -lift_position_tolerance_mm
    ):
        return goal - track["requested"][0]
    return None


def lift_clearance_note(nav, robot, prior):
    """Screen a downward sweep against finite surveyed shelves. No contact sensing."""
    from ..navigation.footprint import carriage_at_zero

    x, y, yaw = nav["pose"]
    c, s = math.cos(yaw), math.sin(yaw)
    hull = carriage_at_zero()
    xy = hull[:, :2] @ np.array([[c, s], [-s, c]]) + [x, y]
    bottom = float(hull[:, 2].min())
    height = robot["measured"][-1]
    # The surveyed front is quantized. Half a cell is a warning band, not a localization guarantee.
    margin = nav["map"]["resolution"] / 2
    risks = []
    for shelf in nav["shelf_map"]["shelves"]:
        origin = shelf["origin"]
        crossing = (origin[2] - bottom) * 1000
        if not lift_min_height_mm <= crossing <= height + margin * 1000:
            continue
        local = (xy - origin[:2]) @ np.array([shelf["right_xy"], shelf["inward_xy"]]).T
        near = local.min(axis=0)
        far = local.max(axis=0)
        if (near > np.array(shelf["size_m"][:2]) + margin).any() or (far < -margin).any():
            continue
        risks.append((abs(height - crossing), shelf, -far[1] * 1000, crossing))
    if not risks:
        return None
    _, shelf, gap, crossing = min(risks, key=lambda row: row[0])
    remaining = height - robot["target"][-1]
    outward = [0.0 - round(v, 4) for v in shelf["inward_xy"]]
    signs = " and ".join(
        f"{'positive' if v > 0 else 'negative'} {axis}" for axis, v in zip(("dx", "dy"), outward, strict=True) if v
    )
    text = (
        f"Possible lift carriage collision with {shelf['name']} level {shelf['level']} near lift {crossing:.0f} mm. "
        f"Underside minus deck {height - crossing:+.0f} mm. Front gap {gap:+.0f} mm "
        f"(positive outside, map margin {margin * 1000:.0f} mm). Contact unknown. "
        f"Shelf outward map XY {outward}. At fixed yaw, {signs} in move_base increases the gap. "
        "Parallel travel adds no clearance. "
    )
    if remaining >= lift_position_tolerance_mm and robot["target"][-1] <= crossing:
        text += (
            f"Downward goal still {remaining:.0f} mm below encoder. Repeating it risks the same obstruction. "
            "Check overhead clearance to raise the carriage off the deck before translating."
        )
        start = _descent_start(prior, robot["target"][-1])
        if start is not None and start > height:
            text += (
                f" This descent started at {start:.0f} mm on the encoder. "
                "A larger rise goes beyond the observed path and may hit an upper shelf."
            )
    else:
        text += "Lowering here risks hitting the shelf. What small move away from the shelf would increase clearance?"
    return dict(type="text", text=text)


def grasp_span(sku):
    """Upper bound from a mount to an upright CAD contact, not a reachability test."""
    if sku == "Coke375":
        from ..robot.retail_cad import envelope

        offset_mm = math.ceil(1000 * (envelope(sku).radius + 0.003))
        return PAD_SPAN_MM + offset_mm, "horizontal side grasp including the pad-to-axis offset"
    return VERTICAL_GRASP_SPAN_MM, "vertical top grasp"


def carton_span(exploration, hands, sku):
    """Express a recent low fit in the same axes as move_base. Never pick a bottle."""
    if not hands:
        return ""
    span, description = grasp_span(sku)
    lines = []
    for item in exploration["findings"]:
        if (
            item["support_hint"] != "possible_floor_carton"
            or item["query"] != sku
            or item["camera"] != "front"
            or item["bottom_xyz"] is None
            or not 0 <= exploration["turn"] - item["turn"] <= 6
        ):
            continue
        xy = item["bottom_xyz"][:2]
        offsets = []
        outside = True
        for arm in ("left", "right"):
            mount = hands[arm]["mount_xyz"][:2]
            delta = [round((x - y) * 1000) for x, y in zip(xy, mount, strict=True)]
            distance = round(1000 * math.dist(xy, mount))
            outside &= distance > span
            offsets.append(f"{arm} {delta}, distance {distance} mm.")
        if outside:
            lines.append(
                f"Turn {item['turn']} possible floor carton at {item['bottom_xyz']} m. "
                "If this estimate is still valid, bottle minus arm mount in map [X,Y] mm: " + " ".join(offsets)
            )
    if not lines:
        return ""
    lines.append(f"The nominal horizontal limit for a {description} is {span} mm. Refresh the target after motion.")
    return " ".join(lines)


def shelf_span(sensors, context):
    """Only compare to a measured front plane shared by all visible shelf levels."""
    nav = sensors.get("navigation", {})
    hands = sensors.get("arm_fk")
    if (
        sensors.get("operation_frame") != "map"
        or nav.get("pose") is None
        or not hands
        or not context.get("planogram")
        or not context["since_close_mm"]
    ):
        return ""
    fronts = {(tuple(s["origin"][:2]), tuple(s["inward_xy"])) for s in nav.get("shelf_map", {}).get("shelves", [])}
    if len(fronts) != 1:
        return ""
    origin, inward = fronts.pop()
    lines = []
    for arm, grip in context["since_close_mm"].items():
        if not nominal_clearance_mm(grip.get("gap_now")) or "index" not in grip.get("proposal_before_close", {}):
            continue
        mount, pad = (
            round(1000 * sum((x - y) * n for x, y, n in zip(origin, hands[arm][key][:2], inward, strict=True)))
            for key in ("mount_xyz", "pad_xyz")
        )
        if mount > PAD_SPAN_MM:
            lines.append(
                f"The {arm} mount is {mount} mm outside the measured shelf front. Its pad is {pad} mm outside."
            )
    if not lines:
        return ""
    return (
        "Arm workspace at the current base pose. "
        + " ".join(lines)
        + f" Shelf inward map XY unit vector {list(inward)}. "
        f"Horizontal mount-to-pad span is at most {PAD_SPAN_MM} mm in any arm configuration before joint limits. "
        "The pad itself cannot reach that edge from this base pose. Changing lift height will not shorten this horizontal distance."
    )
