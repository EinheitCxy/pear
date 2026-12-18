"""Build one offline viewer for nominal CAD cola contact logs."""

import argparse
import csv
import json
from pathlib import Path

from ..scenes.cola import HEIGHT, PROFILE, RADIUS


def samples(path):
    frames = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            frame = frames.setdefault(float(r["s"]), [r["phase"], []])
            # Projection relative to body origin, axes parallel to world. Keep both horizontal axes.
            position = [1000 * (float(r[k]) - float(r["o" + k])) for k in "xyz"]
            values = position + [float(r[k]) for k in "nx ny nz tx ty tz vx vy vz".split()]
            frame[1].append([int(r["finger"]), *[round(x, 7) for x in values]])
    if not frames:
        raise ValueError(f"No contacts in {path}")
    result = []
    previous = -1
    peak = max(frames, key=lambda t: sum(max(0, -p[6]) for p in frames[t][1]))
    for t, (phase, contacts) in frames.items():
        if t - previous >= 0.01999 or t == peak or t == next(reversed(frames)):
            result.append([round(t, 6), phase, contacts])
            previous = t
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    data = {name: samples(args.directory / name / "contacts.csv") for name in args.cases}
    template = Path(__file__).with_name("templates") / "grasp.html"
    profile = [[r * RADIUS * 1000, (h - 0.5) * HEIGHT * 1000] for h, r in PROFILE]
    html = (
        template.read_text()
        .replace("__PROFILE__", json.dumps(profile))
        .replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c"))
    )
    (args.directory / "grasp.html").write_text(html)


if __name__ == "__main__":
    main()
