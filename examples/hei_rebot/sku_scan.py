"""Scan a local food or beverage photo with SAM 3.1 and the matching SKU classifier."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .perception.client import ObjectClient
from .perception.sku import SkuClassifier, classified_box


def scan(rgb, prompt, detector, classifier):
    """Letterbox for HEI detection only. Keep classification and output in original pixels."""
    h, w = rgb.shape[:2]
    scale = min(640 / w, 480 / h)
    width, height = max(1, round(scale * w)), max(1, round(scale * h))
    left, top = (640 - width) // 2, (480 - height) // 2
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[top : top + height, left : left + width] = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    boxes = []
    for region in detector.regions(frame, prompt):
        x, y, r, b = region["box_xyxy"]
        x, y = max(0, (x - left) * w // width), max(0, (y - top) * h // height)
        r, b = min(w, ((r - left) * w + width - 1) // width), min(h, ((b - top) * h + height - 1) // height)
        if x < r and y < b:
            boxes.append([x, y, r, b])
    predictions = classifier(rgb, boxes)
    return [classified_box(box, label) for box, label in zip(boxes, predictions, strict=True)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--domain", choices=("beverage", "snack"), required=True)
    parser.add_argument("--prompt", required=True, help="Visible package type for SAM, e.g. bottle or snack box")
    parser.add_argument("--segment-port", type=int, default=5598)
    parser.add_argument("--sku-port", type=int, help="Local classifier override. Beverage 5597, snack 5596.")
    args = parser.parse_args()
    with Image.open(args.image) as photo:
        frame = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
    client = SkuClassifier(args.domain, port=args.sku_port)
    items = scan(frame, args.prompt, ObjectClient(args.segment_port), client)
    print(json.dumps(dict(hint_only=True, candidates=items), ensure_ascii=False, indent=2))
