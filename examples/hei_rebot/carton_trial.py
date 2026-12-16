"""Paired carton study. Privileged pixel labels stay in this evaluator."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .carton import WEIGHTS, CartonSegmenter
from .scenes.inspection import observe
from .scenes.scenarios import scenario


def mask_metrics(labels, masks, targets):
    """Match proposals to visible bodies one-to-one at IoU >= 0.5."""
    ids, areas = np.unique(labels[labels > 0], return_counts=True)
    matches = np.zeros((len(ids), len(masks)), bool)
    for j, mask in enumerate(masks):
        intersection = np.bincount(labels[mask], minlength=labels.max() + 1)[ids]
        matches[:, j] = 2 * intersection >= areas + mask.sum() - intersection
    i, j = linear_sum_assignment(matches.astype(int), maximize=True)
    matched = ids[i[matches[i, j]]]
    return dict(
        visible=len(ids),
        matched=len(matched),
        target_visible=len(set(ids).intersection(targets)),
        target_matched=len(set(matched).intersection(targets)),
    )


def carton_truth(station, sku):
    # Multisampling blends neighbouring ID colours at object edges, producing
    # nonexistent IDs. Keep the RGB camera untouched and render labels separately.
    quality = station.model.vis.quality
    samples = quality.offsamples
    try:
        quality.offsamples = 0
        with mj.Renderer(
            station.model, height=480, width=640, max_geom=max(10000, station.model.ngeom + 100)
        ) as renderer:
            renderer.update_scene(station.data, camera="front")
            renderer.enable_segmentation_rendering()
            geom, kind = renderer.render().transpose(2, 0, 1)
        bodies = np.zeros(geom.shape, int)
        visible = (kind == int(mj.mjtObj.mjOBJ_GEOM)) & (geom >= 0)
        bodies[visible] = station.model.geom_bodyid[geom[visible]]
    finally:
        quality.offsamples = samples
    items = {i: name for i, name in station.objects.items() if name.startswith("hei_object_stock_")}
    bodies[~np.isin(bodies, list(items))] = 0
    targets = [i for i, name in items.items() if name.startswith(f"hei_object_stock_{sku}_")]
    return dict(labels=bodies, targets=targets)


def prepare(root, segmenter, indices):
    for index in indices:
        truth = {}
        case, scene = scenario(index)
        body, frame = observe(case, scene, audit=lambda s, t=truth, sku=case["sku"]: t.update(carton_truth(s, sku)))
        if len(truth["targets"]) != len(case["slots"]["stock"]):
            raise ValueError("Logical stock does not match the physical carton")
        overlay, masks, stats = segmenter.segment(frame)
        stats.update(mask_metrics(masks=masks, **truth))
        for variant, photo in [("rgb", frame), ("fastsam", overlay)]:
            folder = root / variant / f"case-{index:04d}"
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "case.json").write_text(json.dumps(case))
            (folder / "request.json").write_text(json.dumps(body))
            Image.fromarray(photo).save(folder / "carton.png")
        (folder / "masks.json").write_text(json.dumps(stats, indent=2))
        print(index, case["sku"], len(truth["targets"]), stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    prepare(
        args.root,
        CartonSegmenter(args.weights, args.device),
        [i + offset for offset in (0, 10, 20, 30) for i in (1, 6, 41, 46)],
    )
