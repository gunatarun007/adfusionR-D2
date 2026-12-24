"""Sparse post-render audit only. Coordinates are doubled 128px crop offsets."""

import csv
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

# Selected by eye on original frames. No annotation is passed to inference.
SAMPLES = {
    "K03": [
        (485, [(97, 157), (104, 175), (93, 165)], [(120, 112), (140, 163), (104, 98)]),
        (
            530,
            [(164, 104), (154, 155), (139, 175)],
            [(108, 99), (115, 138), (130, 114)],
        ),
        (598, [(130, 94), (123, 111), (158, 132), (149, 166)], [(93, 94), (95, 141)]),
    ],
    "S01": [
        (198, [], [(98, 82), (160, 157), (140, 198)]),
        (
            199,
            [(175, 190), (160, 198), (182, 177), (144, 212)],
            [(77, 144), (155, 130), (112, 185)],
        ),
        (
            200,
            [(134, 190), (129, 205), (188, 154)],
            [(99, 180), (141, 158), (180, 110)],
        ),
    ],
}


def evaluate(root, edition="v03"):
    result = []
    for key, frames in SAMPLES.items():
        path = root / edition / key
        q = np.load(path / "motion.npz")["quads"]
        v = cv.VideoCapture(str(path / "motion_segmentation_preview.mp4"))
        for i, pos, neg in frames:
            v.set(1, i)
            ok, b = v.read()
            if not ok:
                raise ValueError(key)
            for truth, points in [(1, pos), (0, neg)]:
                for dx, dy in points:
                    x, y = np.int32(q[i].mean(0)) + [dx // 2 - 64, dy // 2 - 64]
                    inside = cv.pointPolygonTest(q[i], (int(x), int(y)), False) >= 0
                    if not inside:
                        continue
                    blue, green, red = map(int, b[y, x])
                    pred = int(red > 150 and red > green + 55 and red > blue + 55)
                    result.append([key, i, x, y, truth, pred])
        v.release()
    with (root / "occlusion_points.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "frame", "x", "y", "manual_foreground", "red_preview"])
        w.writerows(result)
    counts = {}
    for key in SAMPLES:
        subset = [r for r in result if r[0] == key]
        counts[key] = {
            "correct": sum(r[-1] == r[-2] for r in subset),
            "N": len(subset),
            "positive": sum(r[-2] for r in subset),
            "true_positive": sum(r[-2] * r[-1] for r in subset),
        }
    (root / "point_scores.json").write_text(json.dumps(counts, indent=2))
    print(counts)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), *sys.argv[2:])
