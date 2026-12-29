"""Public store records and visual SKU lookup. No current stock or simulator state."""

import json

import cv2
import numpy as np

from ..perception.client import ObjectClient, SegmentClient
from ..perception.sku import classified_box, package_binding
from ..resources import CONFIGS


class RetailServices:
    def __init__(self, segment=None):
        self.catalog = json.loads((CONFIGS / "catalog.json").read_text())
        self.segment = segment

    def product(self, sku):
        if sku not in self.catalog["products"]:
            raise ValueError("Unknown catalog SKU")
        return self.catalog["products"][sku]

    def planogram(self, plan_id):
        if plan_id not in self.catalog["plans"]:
            raise ValueError("Unknown planogram")
        plan = self.catalog["plans"][plan_id]
        for sku in plan["lanes"].values():
            self.product(sku)
        return plan

    def get_sku(self, image, sku, prompt=""):
        description = self.product(sku)
        query = f"{description} {prompt}".strip()
        if self.segment is None:
            raise ValueError("No segmentation service configured")
        response = self.segment(image, query)
        if response["prompt"] != query:
            raise ValueError("Mismatched product prompt")
        photo = image.copy()
        details = dict(prompt=query, hint=bool(response["outline"]))
        if response["outline"]:
            path = np.array(response["outline"], dtype=np.int32)
            cv2.drawContours(photo, [path], -1, (0, 245, 255), 2)
            if "classification" in response:
                details["classification"] = response["classification"]
                details["binding"] = package_binding(response["classification"])
        return photo, details

    def inventory_hints(self, image, sku):
        if not isinstance(self.segment, SegmentClient) or self.segment.classifier is None:
            return {}
        classifier = self.segment.classifier
        client = ObjectClient(self.segment.port, classifier=classifier)
        prompt = "snack package" if classifier.domain == "snack" else "bottle or can"
        if classifier.domain == "beverage" and sku is not None:
            prompt = "can" if sku == "lager" else "bottle"
        regions = client.regions(image, prompt)
        return dict(
            hint_only=True,
            candidates=[classified_box(r["box_xyxy"], r["classification"]) for r in regions],
        )
