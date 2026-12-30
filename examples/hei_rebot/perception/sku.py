"""Local food and beverage SKU inference using the original Harbor /api contract."""

import csv
import json
from functools import cache
from http.client import HTTPException
from io import BytesIO
from typing import Literal
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from ..resources import CONFIGS

_PROJECTS = {"beverage": ("1", 5597), "snack": ("213", 5596)}
MIN_CONFIDENCE = 0.8
FIT_CANDIDATES = ("spec_match", "variant_only")


class Classification(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    domain: Literal["beverage", "snack"]
    sku_id: str = Field(pattern=r"^[0-9]+$", max_length=20)
    sku_name: str = Field(min_length=1, max_length=200)
    confidence: float = Field(ge=MIN_CONFIDENCE, le=1)


@cache
def _packages():
    from ..robot.retail_cad import catalog

    variants = {sku: name.rsplit(" ", 1)[0] for sku, (name, _, _) in catalog().items()}
    rows = {}
    with (CONFIGS / "sku_packages.csv").open(encoding="utf-8", newline="") as table:
        for row in csv.DictReader(table):
            key, asset = row["sku_id"], row["asset_sku"]
            if key in rows or (asset and variants.get(asset) != row["variant"]):
                raise ValueError(f"Invalid package mapping for SKU {key}")
            rows[key] = row
    return rows, variants


def package_binding(prediction, query=None):
    """Use variant for ranking and reserve asset_sku for matching PET specifications."""
    empty = dict(asset_sku=None, variant=None)
    if prediction is None:
        return dict(empty, status="unknown")
    label = Classification.model_validate(prediction)
    if label.domain != "beverage":
        return dict(empty, status="unmapped")
    rows, variants = _packages()
    row = rows.get(label.sku_id)
    if not row:
        return dict(empty, status="unmapped")
    if label.sku_name != row["sku_name"] or not row["variant"]:
        return dict(empty, status="conflict")
    asset = row["asset_sku"] or None
    variant = row["variant"]
    status = "spec_match" if asset else "variant_only"
    if query and (variants.get(query) != variant or (asset and asset != query)):
        status = "different"
    return dict(asset_sku=asset, variant=variant, status=status)


def classified_box(box, prediction):
    return dict(box_xyxy=box, classification=prediction, binding=package_binding(prediction))


def _prediction(domain, label, confidence):
    # Same ID^name convention as 3D_Recognization's SKU master-data client.
    if not isinstance(label, str) or type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError("Invalid SKU prediction")
    sku_id, _, name = label.partition("^")
    sku_id, name = sku_id.strip(), name.strip()
    if not sku_id.isascii() or not sku_id.isdecimal() or not name:
        raise ValueError("Expected SKU ID^name")
    if confidence < MIN_CONFIDENCE or name.startswith(("其他", "负样本", "堆头_", "组合装_", "Non-beverage - ")):
        return None
    return Classification(domain=domain, sku_id=sku_id, sku_name=name, confidence=confidence).model_dump()


class SkuClassifier:
    """Classify the original RGB rectangles in one request, without supplying the requested SKU."""

    def __init__(self, domain, *, port=None):
        if domain not in _PROJECTS:
            raise ValueError("Expected beverage or snack")
        self.domain = domain
        self.project, default_port = _PROJECTS[domain]
        port = default_port if port is None else port
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid local SKU port")
        # Check the optional codec before the first model turn, even if SAM finds no boxes.
        try:
            from bson import BSON
            from bson.errors import BSONError
        except ImportError as exc:
            raise ImportError("SKU classification needs PyMongo. Run uv pip install pymongo==4.20.3") from exc
        self._codec, self._codec_error = BSON, BSONError
        self.endpoint = f"http://127.0.0.1:{port}/api"

    def __call__(self, frame, boxes):
        if not boxes:
            return []
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected uint8 RGB for SKU classification")
        h, w = frame.shape[:2]
        objects = []
        for box in boxes:
            if len(box) != 4 or any(type(v) is not int for v in box):
                raise ValueError("Expected four integer SKU box coordinates")
            x, y, r, b = box
            if not (0 <= x < r <= w and 0 <= y < b <= h):
                raise ValueError("SKU box outside exposure")
            objects.append(dict(position=box, classes={}, confidences={}))
        buf = BytesIO()
        Image.fromarray(frame).save(buf, "PNG", compress_level=1)
        record = json.dumps(dict(classes={}, objects=objects))
        data = self._codec.encode(dict(images=[buf.getvalue()], skus=[record]))
        request = Request(self.endpoint, data, {"Content-Type": "application/octet-stream"})
        try:
            with urlopen(request, timeout=15) as response:
                payload = self._codec(response.read()).decode()
        except (OSError, HTTPException, self._codec_error) as exc:
            raise ValueError(f"SKU inference failed: {exc}") from exc
        if str(payload.get("project_id")) != self.project:
            raise ValueError("Wrong SKU classifier project")
        try:
            (raw,) = payload["skus"]
            result = json.loads(raw)
            key = payload.get("output_key") or "cls"
            names = result["classes"][key]
            predictions = []
            if not isinstance(names, list) or not isinstance(result["objects"], list):
                raise ValueError("Invalid class table or objects")
            for obj, box in zip(result["objects"], boxes, strict=True):
                index = obj["classes"][key]
                if obj["position"] != box or type(index) is not int or not 0 <= index < len(names):
                    raise ValueError("Mismatched box or class index")
                predictions.append(_prediction(self.domain, names[index], obj["confidences"][key]))
            return predictions
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid SKU response") from exc
