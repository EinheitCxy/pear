"""Build the compact, reviewable HEI package table from the company workbook and supplier catalog."""

import argparse
import csv
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .resources import ASSETS

# Use the mainland classifier's single-PET labels only. A name match identifies
# the variant, not the bottle dimensions or an international barcode.
_PRODUCT = {
    "可口可乐": "Coca-Cola Regular Cola",
    "可口可乐零度": "Coca-Cola Zero Cola",
    "芬达橙味": "Fanta Orange",
    "芬达零卡橙味": "Fanta Zero Orange",
    "芬达橙味零卡": "Fanta Zero Orange",
}
_NAME = re.compile(r"(?:常规包装)?(.+?)(?:瓶装|塑料瓶)(\d+)(?:毫升|ml)(?:\(扭扭瓶\))?")
_FIELDS = ("sku_id", "sku_name", "type_name", "brand_name", "subbrand_name", "flavor_name", "shape_name", "capacity")


def _assets():
    root = ASSETS / "RetailMJCF 2"
    packages = {}
    with (root / "catalog.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sku = row["SKU"]
            product = json.loads((root / sku / "source.json").read_text())["data"]["product"]
            name = f"{product['sub_brand']} {product['flavour']}"
            ml = Decimal(row["nominal_L"]) * 1000
            size = product["single_unit_size"]
            if (
                product["single_unit_type"].lower() != "pet bottle"
                or product["multipack_type"]
                or row["name"] != f"{name} {size}"
                or size not in (f"{int(ml)}ml", f"{ml / 1000:g}L")
                or ml != int(ml)
            ):
                raise ValueError(f"Inconsistent supplier package {sku}")
            key = name, int(ml)
            if key in packages:
                raise ValueError(f"Ambiguous supplier package {key}")
            packages[key] = sku
    return packages


def _valid_variant(row, product):
    brand = row["brand_name"]
    if row["shape_name"] != "塑料瓶":
        return False
    if row["subbrand_name"] != brand and not ("Zero" in product and row["subbrand_name"] in ("零卡", "可口可乐零度")):
        return False
    if product.startswith("Coca-Cola"):
        return brand == "可口可乐" and (
            row["flavor_name"] in ("无", "可乐") or (row["flavor_name"] == "零度" and product == "Coca-Cola Zero Cola")
        )
    return brand == "芬达" and row["flavor_name"] in ("橙", "橙味")


def build(rows):
    packages = _assets()
    result = []
    seen = set()
    for row in rows:
        if row["type_name"] != "饮料酒水":
            continue
        key = str(row["sku_id"])
        if key in seen:
            raise ValueError(f"Duplicate master SKU {key}")
        seen.add(key)
        name = row["sku_name"]
        match = _NAME.fullmatch(name) if isinstance(name, str) else None
        if not match or match[1] not in _PRODUCT:
            continue
        variant, ml = _PRODUCT[match[1]], int(match[2])
        if not _valid_variant(row, variant):
            variant = ""
        # The name and capacity column sometimes disagree. Keep the variant only.
        asset = packages.get((variant, ml), "") if row["capacity"] == f"{ml}ml" else ""
        result.append(dict(sku_id=key, sku_name=name, variant=variant, asset_sku=asset))
    return sorted(result, key=lambda r: int(r["sku_id"]))


def main():
    from openpyxl import load_workbook

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    workbook = load_workbook(args.master, read_only=True, data_only=True)
    try:
        rows = workbook.active.iter_rows(values_only=True)
        columns = next(rows)
        indices = {key: columns.index(key) for key in _FIELDS}
        records = build({key: row[i] for key, i in indices.items()} for row in rows if any(row))
    finally:
        workbook.close()
    if not records:
        raise ValueError("No matching SKU records")
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(
        dict(
            Counter("spec_match" if r["asset_sku"] else "variant_only" if r["variant"] else "conflict" for r in records)
        )
    )


if __name__ == "__main__":
    main()
