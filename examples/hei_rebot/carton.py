"""Class-agnostic carton evidence from a real HEI camera stream or a simulated RGB frame."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .resources import ASSETS

WEIGHTS = ASSETS / "models/FastSAM-x.pt"


def contours(frame, masks):
    """Keep packaging visible. Outlines are proposals, not one-to-one product IDs."""
    overlay = frame.copy()
    for mask in masks:
        paths, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, paths, -1, (0, 245, 255), 1)
    return overlay


class CartonSegmenter:
    def __init__(self, weights=WEIGHTS, device="cpu"):
        from ultralytics import FastSAM

        self.model = FastSAM(str(Path(weights).resolve(strict=True)))
        self.device = device

    def segment(self, frame, *, prompt=None):
        start = perf_counter()
        result = self.model.predict(
            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            texts=[prompt] if prompt else None,
            device=self.device,
            imgsz=1024,
            retina_masks=True,
            conf=0.4,
            iou=0.9,
            verbose=False,
            save=False,
        )[0]
        h, w = frame.shape[:2]
        masks = np.zeros((0, h, w), bool) if result.masks is None else result.masks.data.cpu().numpy().astype(bool)
        # Reject tiny fragments and large background regions at the inspection distance.
        areas = masks.sum(axis=(1, 2))
        selected = masks[(areas >= 90) & (areas <= h * w * 0.08)]
        overlay = contours(frame, selected)
        return (
            overlay,
            selected,
            dict(raw_masks=len(masks), proposals=len(selected), seconds=perf_counter() - start, speed_ms=result.speed),
        )


def load_carton(folder):
    with Image.open(folder / "carton.png", formats=["PNG"]) as image:
        if image.size != (640, 480):
            raise ValueError("Expected 640x480 carton evidence")
        return np.asarray(image.convert("RGB"))
