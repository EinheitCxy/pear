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

    def __init__(self, port=5598, *, classifier=None):
        self.port = port
        self.classifier = classifier
        self.endpoint = f"http://127.0.0.1:{port}/v1/{self.route}"

    def __call__(self, frame, prompt):
        result = self._request(frame, prompt)
        if self.classifier is not None and result["outline"]:
            box = _region(result["outline"], *frame.shape[:2])["box_xyxy"]
            (result["classification"],) = self.classifier(frame, [box])
        return result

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

    def regions(self, frame, prompt, *, limit=MAX_OBJECT_REGIONS):
        """Attach optional SKU predictions to validated proposals from this exposure."""
        response = self(frame, prompt, limit=limit)
        regions = _regions(response, frame, prompt, limit)
        if self.classifier is not None and regions:
            predictions = self.classifier(frame, [r["box_xyxy"] for r in regions])
            for region, prediction in zip(regions, predictions, strict=True):
                region["classification"] = prediction
        return regions


def product_hint(client, frame, product, *, depth_ranking=False):
    """Return the proposals for local selection before presentation to the policy."""
    if isinstance(client, ObjectClient):
        rank = depth_ranking or client.classifier is not None
        return client.regions(frame, product, limit=MAX_OBJECT_REGIONS if rank else 3)
    return _regions(client(frame, product), frame, product, 3)


def _regions(response, frame, product, limit):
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
