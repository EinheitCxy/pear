"""Single-frame SAM 3.1 carton evidence from an HEI camera or a simulated RGB frame."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from .resources import ASSETS

WEIGHTS = ASSETS / "models/sam3.1_multiplex.pt"


def add_sam31_arguments(parser):
    parser.add_argument("--sam31-weights", type=Path, default=WEIGHTS, help="SAM 3.1 multiplex checkpoint")
    parser.add_argument("--device", default="cuda:0")


def contours(frame, masks):
    """Keep packaging visible. Outlines are proposals, not one-to-one product IDs."""
    overlay = frame.copy()
    for mask in masks:
        paths, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, paths, -1, (0, 245, 255), 1)
    return overlay


class Sam31Segmenter:
    """Single-image detections only. No video tracks or past image features."""

    def __init__(self, weights, device):
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        self.device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
        if self.device.type != "cuda":
            raise ValueError("SAM 3.1 requires a CUDA device")
        with torch.cuda.device(self.device):
            predictor = build_sam3_multiplex_video_predictor(
                checkpoint_path=str(Path(weights).resolve(strict=True)),
                use_fa3=False,
                use_rope_real=False,
                compile=False,
            )
            self.model = predictor.model.detector.eval()
            self.processor = Sam3Processor(self.model, device=self.device, confidence_threshold=0.3)

    def _predict(self, frame, prompt):
        import torch

        start = perf_counter()
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, cache_enabled=False):
            state = self.processor.set_image(Image.fromarray(frame))
            result = self.processor.set_text_prompt(prompt or "bottle", state)
            masks = result["masks"].cpu().numpy().reshape(-1, *frame.shape[:2])
            scores = result["scores"].float().cpu().numpy().reshape(-1)
        if len(scores) != len(masks) or not np.isfinite(scores).all():
            raise RuntimeError("Invalid SAM 3.1 mask scores")
        order = np.argsort(-scores, kind="stable")
        return masks[order], {"inference": 1000 * (perf_counter() - start)}

    def warmup(self):
        self._predict(np.zeros((480, 640, 3), np.uint8), "bottle")

    def segment(self, frame, *, prompt=None):
        start = perf_counter()
        masks, speed = self._predict(frame, prompt)
        h, w = frame.shape[:2]
        # Reject tiny fragments and large background regions at the inspection distance.
        areas = masks.sum(axis=(1, 2))
        selected = masks[(areas >= 90) & (areas <= h * w * 0.08)]
        overlay = contours(frame, selected)
        return (
            overlay,
            selected,
            dict(raw_masks=len(masks), proposals=len(selected), seconds=perf_counter() - start, speed_ms=speed),
        )

    def objects(self, frame, prompt, *, limit=3):
        """Keep distinct masks in SAM score order for the requested product text."""
        masks, _ = self._predict(frame, prompt)
        boxes, outlines = [], []
        for mask in masks:
            paths, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not paths:
                continue
            path = max(paths, key=cv2.contourArea)
            if not 100 <= cv2.contourArea(path) <= 0.65 * mask.size:
                continue
            outline = cv2.approxPolyDP(path, 1.25, True)
            if cv2.contourArea(outline) == 0:
                continue
            x, y, w, h = cv2.boundingRect(path)
            box = (x, y, x + w, y + h)
            if any(_nested(box, other) for other in boxes):
                continue
            boxes.append(box)
            outlines.append(outline[:, 0].tolist())
            if len(outlines) == limit:
                break
        return outlines


def _nested(a, b):
    """Compare intersection to the smaller box so labels inside bottles are suppressed too."""
    x, y, r, d = a
    u, v, s, t = b
    area = max(0, min(r, s) - max(x, u)) * max(0, min(d, t) - max(y, v))
    return area >= 0.75 * min((r - x) * (d - y), (s - u) * (t - v))


def load_carton(folder):
    with Image.open(folder / "carton.png", formats=["PNG"]) as image:
        if image.size != (640, 480):
            raise ValueError("Expected 640x480 carton evidence")
        return np.asarray(image.convert("RGB"))
