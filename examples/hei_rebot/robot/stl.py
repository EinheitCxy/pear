"""Binary HEI link meshes in metres, before any hull or frame transforms."""

import numpy as np

TRIANGLE = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attr", "<u2")])
# The distal jaw starts at 6.1 mm. Use the same cut for the pad and carriage.
JAW_START_M = 0.006099
# The opposing HEI faces reach 19.827532 mm inward from racks at ±19.8 mm (URDF zero).
JAW_ZERO_OVERLAP_MM = 0.055


def nominal_clearance_mm(rack_gap_mm):
    """CAD separation from the two racks' total travel. This is not a contact measurement."""
    return None if rack_gap_mm is None else max(0.0, rack_gap_mm - JAW_ZERO_OVERLAP_MM)


def triangles(path, *, incomplete):
    with path.open("rb") as stream:
        stream.seek(80)
        count = int.from_bytes(stream.read(4), "little")
        records = np.fromfile(stream, dtype=TRIANGLE)
    if not count or len(records) != count:
        raise ValueError(incomplete)
    return records["points"]
