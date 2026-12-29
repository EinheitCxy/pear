"""Read-only product retrieval on a detached, single-episode ShelfMap snapshot."""

from copy import deepcopy


def retrieve_memory(snapshot, *, sku=None, shelf=None):
    """Match a fitted CAD ID or the actual classifier ID, without alias expansion."""
    for name, value in (("sku", sku), ("shelf", shelf)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Invalid {name}")

    current, history = [], []
    for deck in snapshot["shelves"]:
        if shelf is not None and deck["name"] != shelf:
            continue
        groups = [(current, snapshot["view"], deck["products"])]
        groups.extend((history, patch["view"], patch["products"]) for patch in deck["history"])
        for rows, view, products in groups:
            if view is None:
                continue
            for product in products:
                label = product.get("classification")
                if sku is not None and product["sku"] != sku and (label is None or label["sku_id"] != sku):
                    continue
                item = dict(
                    sku=product["sku"],
                    shelf=deck["name"],
                    level=deck["level"],
                    bottom_xyz=list(product["bottom_xyz"]),
                    local_xyz=list(product["local_xyz"]),
                    observations=product["observations"],
                    fit_residual_mm=product["fit_residual_mm"],
                    uncertainty_mm=product["uncertainty_mm"],
                    view=dict(view),
                )
                if label:
                    item["classification"] = label.copy()
                    item["binding"] = product["binding"].copy()
                rows.append(item)
    for sighting in snapshot.get("sightings", ()):
        if shelf is not None and sighting["shelf"] != shelf:
            continue
        if sku is not None and sighting["classification"]["sku_id"] != sku:
            continue
        rows = current if sighting["view"] == snapshot["view"] else history
        rows.append(dict(deepcopy(sighting), sku=None, bottom_xyz=None))
    history.sort(key=lambda row: -row["view"]["stamp"])
    return dict(
        map=dict(name=snapshot["name"], revision=snapshot["revision"]), hint_only=True, current=current, history=history
    )
