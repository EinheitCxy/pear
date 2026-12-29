"""Public retail information. Catalog order, carton layout and world poses stay private."""

import random
from functools import cache

from ..robot.retail_cad import catalog, envelope


@cache
def product_names():
    return {sku: record[0] for sku, record in catalog().items()}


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
