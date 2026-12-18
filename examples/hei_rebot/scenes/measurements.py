"""Convert physical package measurements to SI geometry and surface-specific contact inputs."""

import argparse
import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from statistics import median

from .cola import PRODUCTS, Package


def positive(value):
    if type(value) not in (float, int) or not isfinite(value) or value <= 0:
        raise ValueError("Expected a positive finite measurement")
    return value


def repeated(rows):
    if not isinstance(rows, list) or len(rows) < 3:
        raise ValueError("Supply at least three independent readings")
    return rows


def sliding(pulls):
    return median(positive(force) / positive(normal) for force, normal in repeated(pulls))


def package(record):
    if not isinstance(record, dict) or set(record) != {"mass_g", "profile_mm", "shelf_pull_n", "pad_pull_n"}:
        raise ValueError("Expected mass_g, profile_mm, shelf_pull_n and pad_pull_n")
    profile = record["profile_mm"]
    if not isinstance(profile, list) or len(profile) < 2:
        raise ValueError("Supply the bottom, top and any intermediate diameter samples")
    height = positive(profile[-1][0])
    diameter = max(positive(d) for _, d in profile)
    if any(type(z) not in (int, float) or not isfinite(z) for z, _ in profile):
        raise ValueError("Expected finite height readings")
    return Package(
        height=height / 1000,
        radius=diameter / 2000,
        mass=median(positive(m) for m in repeated(record["mass_g"])) / 1000,
        profile=tuple((z / height, d / diameter) for z, d in profile),
        friction=sliding(record["shelf_pull_n"]),
        pad_friction=sliding(record["pad_pull_n"]),
    )


def load_products(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or not data or data.keys() - PRODUCTS.keys():
        raise ValueError("Supply measurements keyed by known SKU")
    result = {}
    for sku, record in data.items():
        try:
            result[sku] = package(record)
        except (IndexError, KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid measurements for {sku}: {exc}") from exc
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--step-dir", type=Path)
    args = parser.parse_args()
    products = load_products(args.measurements)
    if args.step_dir:
        from ..export_cola import export

        for sku, product in products.items():
            export(args.step_dir / f"{sku}_measured.step", product)
    print(json.dumps({key: asdict(value) for key, value in products.items()}, indent=2))
