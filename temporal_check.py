"""Compare final decoded clips on common clear pairs and independently tracked adjacent wall features."""

import json
import shutil
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from adfusion.validate_motion import validate
from benchmark import probe


def adjacent(prev, cur, q, H):
    # Track new points on the surrounding physical background, one step only.
    roi = np.zeros_like(prev)
    cv.fillConvexPoly(roi, np.int32(q), 255)
    ring = cv.dilate(roi, None, iterations=65) - cv.dilate(roi, None, iterations=8)
    pts = cv.goodFeaturesToTrack(prev, 120, 0.007, 5, mask=ring)
    if pts is None:
        return None
    moved, ok, err = cv.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21))
    back, ok2, _ = cv.calcOpticalFlowPyrLK(cur, prev, moved, None, winSize=(21, 21))
    valid = (
        (ok[:, 0] > 0)
        & (ok2[:, 0] > 0)
        & (err[:, 0] < 10)
        & (np.linalg.norm(back - pts, axis=2)[:, 0] < 0.55)
    )
    delta = (moved - cv.perspectiveTransform(pts, H))[valid, 0]
    if len(delta) < 6:
        return None
    med = np.median(delta, axis=0)
    if np.mean(np.linalg.norm(delta - med, axis=1) < 0.8) < 0.65:
        return None
    return med


def assess(old, new):
    v = []
    for p in [
        old / "motion_original.mp4",
        *[
            r / f"motion_{n}.mp4"
            for r in [old, new]
            for n in ["adfusion_output", "segmentation_preview"]
        ],
    ]:
        v.append(cv.VideoCapture(str(p)))
    data = [np.load(p / "motion.npz") for p in [old, new]]
    raw = data[0]["quads"]
    assert np.allclose(data[0].get("raw_quads", raw), data[1]["raw_quads"], atol=0.001)
    w, h = np.rint(np.linalg.norm(raw[0, [1, 3]] - raw[0, 0], axis=1)).astype(int)
    rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    clear = np.maximum(*[d["coverage"] for d in data]) < 0.001
    common = clear[1:] & clear[:-1]
    images = [[], []]
    steps = [[], []]
    previous = None
    for i, q in enumerate(raw):
        frames = [a.read()[1] for a in v]
        gray = cv.cvtColor(frames[0], cv.COLOR_BGR2GRAY)
        if i:
            H = cv.getPerspectiveTransform(raw[i - 1], q)
            residual = adjacent(previous, gray, raw[i - 1], H)
            if residual is not None:
                for j, d in enumerate(data):
                    pred = (
                        cv.perspectiveTransform(d["quads"][i - 1][None], H)[0]
                        + residual
                    )
                    steps[j].append(
                        float(np.linalg.norm(pred - d["quads"][i], axis=1).mean())
                    )
        previous = gray
        for j, d in enumerate(data):
            a, b = frames[1 + 2 * j : 3 + 2 * j]

            def crop(img, corners):
                return cv.warpPerspective(
                    img,
                    cv.getPerspectiveTransform(corners, rect),
                    (w + 1, h + 1),
                    flags=cv.INTER_CUBIC,
                )[5:-5, 5:-5]

            out = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
            blue, green, red = cv.split(crop(b, q).astype("int16"))
            mask = (red > 150) & (red > green + 55) & (red > blue + 55)
            images[j].append(
                [crop(out, d["quads"][i]), crop(out, q), mask, crop(gray, q)]
            )
    for a in v:
        a.release()
    result = {
        "clear_pairs": int(common.sum()),
        "tracked_pairs": len(steps[0]),
        "frames": len(raw),
    }
    for j, r in enumerate([old, new]):
        m = json.loads((r / "metrics.json").read_text())
        A, B, mask, gray = np.float32(images[j]).transpose(1, 0, 2, 3)
        diff = np.diff(A, axis=0)[common]
        step = np.abs(diff.mean((1, 2)))
        mae = np.abs(diff).mean((1, 2))
        stable = np.abs(np.diff(gray, axis=0)) <= 3
        toggle = abs(np.diff(mask, axis=0))
        quality = data[j]["quality"][:, 2] * 960 / 944
        coverage = data[j]["coverage"]
        seconds = m.get("engine_seconds", m["total_s"])
        result[["before", "after"][j]] = {
            "temporal_mae": mae.mean(),
            "temporal_p95": np.percentile(mae, 95),
            "brightness_step": step.mean(),
            "brightness_p95": np.percentile(step, 95),
            "common_geometry_mae": abs(np.diff(B, axis=0)[common]).mean(),
            "edge_strength": np.mean(
                [
                    np.mean(np.hypot(cv.Sobel(x, -1, 1, 0), cv.Sobel(x, -1, 0, 1)))
                    for x in A[clear]
                ]
            ),
            "corner_step_median": np.median(steps[j]) if steps[j] else None,
            "corner_step_p95": np.percentile(steps[j], 95) if steps[j] else None,
            "peak_coverage": coverage.max(),
            "peak_frame": int(coverage.argmax()),
            "mask_toggle_pct": toggle.mean() * 100,
            "stable_pixel_toggle_pct": toggle[stable].mean() * 100,
            "reprojection_median": np.median(quality),
            "reprojection_p95": np.percentile(quality, 95),
            "seconds": seconds,
            "fps": len(raw) / seconds,
            "python_mb": m["peak_python_MB"],
            "protected_changes": m["opaque_changed_channels"],
        }
    return result


if __name__ == "__main__":
    cv.setNumThreads(3)
    base, root = map(Path, sys.argv[1:3])
    for key in sys.argv[3:]:
        old, new = base / key, root / key
        shutil.copyfile(old / "motion_adfusion_output.mp4", new / "before.mp4")
        if new.is_dir():
            result = assess(old, new)
            t = json.dumps(result, indent=2, default=float, allow_nan=False)
            print(key, t, flush=True)
            (new / "temporal.json").write_text(t)
        validate(new)
        assert probe(new / "before.mp4") == probe(new / "motion_adfusion_output.mp4")
