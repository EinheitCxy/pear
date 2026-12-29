import json
from http.client import HTTPException
from urllib.request import Request, urlopen

import cv2
import numpy as np

from .camera import png

MAX_OBJECT_REGIONS = 32


class SegmentClient:
    route = "segment"
    field = "outline"

    def __init__(self, port=5598):
        self.endpoint = f"http://127.0.0.1:{port}/v1/{self.route}"

    def __call__(self, frame, prompt):
        return self._request(frame, prompt)

    def _request(self, frame, prompt, **options):
        payload = dict(model="SAM 3.1", image=png(frame, compress_level=1), prompt=prompt, **options)
        data = json.dumps(payload).encode()
        req = Request(self.endpoint, data, {"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=90) as response:
                result = json.load(response)
        except (OSError, HTTPException) as exc:
            raise ValueError(f"Vision request failed: {exc}") from exc
        if (
            not isinstance(result, dict)
            or result.get("prompt") != prompt
            or not isinstance(result.get(self.field), list)
        ):
            raise ValueError("Bad vision response")
        return result


class ObjectClient(SegmentClient):
    route = "objects"
    field = "outlines"

    def __call__(self, frame, prompt, *, limit=3):
        return self._request(frame, prompt, limit=limit)


def product_hint(client, frame, product, *, depth_ranking=False):
    """Turn SAM outlines into pixel evidence without asserting identity."""
    if depth_ranking and isinstance(client, ObjectClient):
        limit = MAX_OBJECT_REGIONS
        response = client(frame, product, limit=limit)
    else:
        limit = 3
        response = client(frame, product)
    if not isinstance(response, dict) or set(response) != {"prompt", "outlines"} or response["prompt"] != product:
        raise ValueError("Mismatched vision product prompt")
    outlines = response["outlines"]
    if not isinstance(outlines, list) or len(outlines) > limit:
        raise ValueError("Invalid vision candidates")
    return [_region(points, *frame.shape[:2]) for points in outlines]


def interior_pixel(mask, x, y):
    """Return a full-frame pixel far from the boundary of a nonempty local mask."""
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    v, u = np.unravel_index(distance.argmax(), mask.shape)
    return [x + int(u), y + int(v)]


def _region(points, h, w):
    if (
        not isinstance(points, list)
        or len(points) < 3
        or any(
            not isinstance(p, list)
            or len(p) != 2
            or type(p[0]) is not int
            or type(p[1]) is not int
            or not (0 <= p[0] < w and 0 <= p[1] < h)
            for p in points
        )
    ):
        raise ValueError("Invalid vision outline")
    contour = np.asarray(points, dtype=np.int32)
    if cv2.contourArea(contour) == 0:
        raise ValueError("Degenerate vision outline")
    x, y, width, height = cv2.boundingRect(contour)
    pixel = [x + width // 2, y + height // 2]
    if cv2.pointPolygonTest(contour, tuple(pixel), False) < 0:
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [contour], 1, offset=(-x, -y))
        pixel = interior_pixel(mask, x, y)
    return dict(box_xyxy=[x, y, x + width, y + height], pixel_xy=pixel, polygon_xy=points)
