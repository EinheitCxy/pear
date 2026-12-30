"""Workspace comparisons from measured mounts, map surfaces and recent RGB-D fits."""

import math

from ..robot.arm_fk import PAD_SPAN_MM, VERTICAL_GRASP_SPAN_MM
from ..robot.stl import nominal_clearance_mm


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
    lines.append(
        f"The nominal horizontal limit for a {description} is {span} mm. "
        "Refresh the target after motion. The larger absolute component tells you which map axis "
        "contributes more to the distance. Which measured change would reduce it? Leave room for the base."
    )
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
