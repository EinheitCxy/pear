"""Public retail information. Catalog order, carton layout and world poses stay private."""

import csv
import random
from functools import cache

from ..scenes.retail_mjcf import ROOT, envelope


@cache
def product_names():
    with (ROOT / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {row["SKU"]: row["name"] for row in csv.DictReader(stream)}


def work_order(sku):
    package = envelope(sku)
    return dict(
        task="restock",
        sku=sku,
        quantity=1,
        product=product_names()[sku],
        package_height_m=package.height,
        max_diameter_mm=round(2000 * package.radius, 1),
        source="floor carton",
    )


def planogram(sku, seed):
    # Independent of the station's hidden choice of bottle and diagnostic point.
    side = random.Random(f"planogram:{seed}").choice(("left", "right"))
    return dict(sku=sku, shelf="central", level="middle", depth="front half", side=side)
