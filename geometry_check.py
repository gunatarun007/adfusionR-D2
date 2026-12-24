"""Run the geometric solver both with known depth and with inferred depth."""

import argparse
import json
from pathlib import Path

import numpy as np

from adfusion.geometry import estimate, infer
from test_geometry import BOX, measure, room

SCENES = [
    (0, False),
    (20, False),
    (30, False),
    (40, False),
    (32, True),
    (45, True),
    (57, True),
]


def evaluate(out):
    out.mkdir(parents=True, exist_ok=True)
    controls = [
        measure(angle, corner, f) for angle, corner in SCENES for f in (1.0, 0.8, 1.2)
    ]
    results = []
    for angle, corner in SCENES:
        frame, _, mask, normal = room(angle, corner)
        depth, runtime = infer(frame)
        _, N, _, _, record = estimate(frame, depth, mask, BOX)
        error = float(np.degrees(np.arccos(np.clip(normal @ N, -1, 1))))
        results.append(
            {
                "angle": angle,
                "corner": corner,
                "normal_error_deg": error,
                "method": record["method"],
                "confidence": record["confidence"],
                "runtime": runtime,
            }
        )
    for name, rows in [("controls", controls), ("learned", results)]:
        (out / (name + ".json")).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    evaluate(parser.parse_args().output)
