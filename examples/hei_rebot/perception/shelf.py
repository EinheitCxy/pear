"""RGB marker detection and calibrated shelf coordinates."""

import cv2
import numpy as np

# Nominal cap heights and front-camera top edges for three fixed inspection sites.
# Calibration is constant across resets, independent of the shelf contents.
_CAPS = {
    "spring": (1.095, (129, 86, 52)),
    "lager": (1.064, (155, 111, 77)),
    "juice": (1.144, (70, 33, 5)),
    "cola": (1.144, (70, 33, 5)),
}


def markers(frame, query):
    r, g, b = frame.astype(np.float32).transpose(2, 0, 1)
    if query == "spring":
        mask = (b > 100) & (b > 1.7 * r) & (r > 1.7 * g)
    elif query == "lager":
        mask = (r >= 125) & (r <= 155) & (g - r >= 3) & (g - r <= 10) & (b - g >= 7) & (b - g <= 16)
    elif query == "juice":
        mask = (r > 175) & (g > 0.7 * r) & (b < 0.15 * r)
    elif query == "cola":
        mask = (r > 155) & (g < 0.12 * r) & (b < 0.12 * r)
    elif query == "red cube":
        mask = (r > 1.7 * g) & (r > 1.7 * b) & (r > 55)
    elif query == "blue cube":
        mask = (b > 1.7 * r) & (b > 1.35 * g) & (b > 55)
    elif query == "yellow target":
        mask = (r > 80) & (g > 0.75 * r) & (g < r) & (b < 0.25 * r)
    else:
        raise ValueError("Unsupported marker query")
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < 90:
            break
        x, y, w, h = cv2.boundingRect(c)
        poly = cv2.approxPolyDP(c, max(1.5, 0.015 * cv2.arcLength(c, True)), True)
        yield dict(box_xyxy=[x, y, x + w, y + h], pixel_xy=[x + w // 2, y + h // 2], polygon_xy=poly[:, 0].tolist())


def _tags(frame):
    """Read shelf-edge identifiers from the calibrated lip, including empty facings."""
    if frame.shape != (480, 640, 3):
        return {}
    r, g, b = frame[370:410].transpose(2, 0, 1)
    tags = {}
    for name, mask in (("A", (b > 130) & (g > 130) & (r < 65)), ("B", (b > 130) & (r > 130) & (g < 65))):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        centers = []
        for contour in contours:
            x, _, w, h = cv2.boundingRect(contour)
            if 48 <= w <= 72 and 16 <= h <= 32:
                centers.append(x + w // 2)
        if len(centers) == 1:
            tags[name] = centers[0]
    return tags


def _lane(frame, anchor):
    """Recognize visible markers on the calibrated sparse fixture. Reject gaps and collisions."""
    if anchor is None:
        return None
    hits = {}
    for sku, (_, rows) in _CAPS.items():
        for marker in markers(frame, sku):
            x, y = marker["pixel_xy"]
            if abs(x - anchor) > 32 or y > 195:
                continue
            top = marker["box_xyxy"][1]
            idx = min(range(3), key=lambda i: abs(rows[i] - top))
            if abs(rows[idx] - top) > 9 or idx in hits:
                return None
            hits[idx] = (sku, [x, y])
    if set(hits) != set(range(len(hits))):
        return None
    # Require exposed shelf and backboard before calling an empty facing.
    if not hits:
        shelf = frame[205:300, anchor - 25 : anchor + 25]
        board = frame[60:125, anchor - 25 : anchor + 25]
        if (shelf > 235).mean() < 0.93 or ((board > 180) & (board < 225)).mean() < 0.8:
            return None
    return [hits[i] for i in range(len(hits))]


def locate(frame, query, camera, index):
    tags = _tags(frame)
    rows = [(anchor, _lane(frame, anchor)) for anchor in tags.values()]
    if len(rows) != 2 or any(row is None for _, row in rows):
        return dict(status="execution_failed", reason="ambiguous_or_occluded")
    matches = [
        (i, px, anchor)
        for anchor, row in rows
        for i, (sku, px) in enumerate(row)
        if sku == query and index in (None, i)
    ]
    if len(matches) != 1:
        return dict(status="execution_failed", reason="ambiguous_or_occluded")
    i, pixel, anchor = matches[0]
    return dict(
        status="completed",
        camera=camera,
        pixel_xy=pixel,
        index=i,
        xyz=[0.565 + 0.095 * i, (319.5 - anchor) * 0.07 / 82, _CAPS[query][0]],
        source="nominal_slot",
    )


def scan(frame, lane):
    row = _lane(frame, _tags(frame).get(lane)) if frame is not None else None
    if row is None:
        return dict(status="unknown", lane=lane, items=None, count=None)
    return dict(status="completed", lane=lane, items=[sku for sku, _ in row], count=len(row))
