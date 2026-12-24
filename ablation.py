"""Replay the frozen V0.3 render in memory and change one component per arm."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from adfusion.motion import matte
from adfusion.refinement import blend, layers
from adfusion.wall import mosaic


def experiment(root):
    cv.setNumThreads(3)
    p = root / "S01"
    a = np.load(p / "motion.npz")
    Q = a["quads"]
    src = p / "motion_original.mp4"
    base = mosaic(src, a["matrices"])[0]
    art = cv.imread("alto.png")
    small = cv.resize(art, (100, 133), interpolation=cv.INTER_AREA)
    vs = [
        cv.VideoCapture(str(p / ("motion_" + n + ".mp4")))
        for n in ["original", "adfusion_output"]
    ]
    dst = np.float32([[0, 0], [67, 0], [67, 89], [0, 89]])
    drift = 0
    history = {}
    masks = []
    kernels = []
    for i, (q, M) in enumerate(zip(Q, a["matrices"], strict=True)):
        orig, encoded = [v.read()[1] for v in vs]
        x, y = np.int32(q.min(0)) - 12
        u, z = np.int32(q.max(0)) + 13
        patch = orig[y:z, x:u]
        warp = np.array([[960 / 944, 0, -x], [0, 960 / 944, -y], [0, 0, 1]]) @ M
        b = cv.warpPerspective(
            base, warp, (u - x, z - y), borderMode=cv.BORDER_REPLICATE
        )
        offset = np.median(
            patch[::4, ::4].astype("float32") - b[::4, ::4], axis=(0, 1)
        ).clip(-8, 8)
        drift = offset if i == 0 else 0.8 * drift + 0.2 * offset
        b = np.clip(b.astype("float32") + drift, 0, 255).astype("uint8")
        mask = matte(patch, b)
        paper = np.minimum(
            242.0,
            b.astype("float32")
            * float(np.interp(b.mean(), [70, 165, 230], [1.36, 1.13, 1.0])),
        )
        delta = (Q[min(i + 1, len(Q) - 1)] - Q[max(i - 1, 0)]).mean(0) / 2
        dx, dy = np.clip(np.rint(delta * 0.21).astype(int), -4, 4)
        kernels.append([int(dx), int(dy)])
        kernel = np.zeros((9, 9), np.float32)
        cv.line(kernel, (4 - dx, 4 - dy), (4 + dx, 4 + dy), 1, 1)
        local = q - np.float32([x, y])
        if i == 0:
            anchor = local.copy()
            light = paper.mean((0, 1))
        normal = layers(art, local, paper)
        masks.append(float((mask * normal[1]).sum() / normal[1].sum()))
        for mode in [
            "decoded",
            "legacy",
            "no_mask",
            "no_blur",
            "fixed_light",
            "no_residual",
            "prefilter",
            "fixed_local_geometry",
            "prefilter_no_blur",
        ]:
            coords = anchor if mode == "fixed_local_geometry" else local
            layer = normal
            if mode.startswith("prefilter"):
                layer = layers(small, coords, paper)
            if mode == "fixed_light":
                layer = layers(art, coords, np.full_like(paper, light))
            if mode == "fixed_local_geometry":
                layer = layers(art, coords, paper)
            if "no_blur" not in mode and kernel.sum() > 1:
                layer = tuple(
                    cv.filter2D(part, -1, kernel / kernel.sum()) for part in layer
                )
            out = blend(
                patch,
                b,
                layer,
                mask * 0 if mode == "no_mask" else mask,
                mode == "no_residual",
            )
            if mode == "decoded":
                out = encoded[y:z, x:u]
            gray = cv.cvtColor(out, cv.COLOR_BGR2GRAY)
            history.setdefault(mode, []).append(
                cv.warpPerspective(
                    gray,
                    cv.getPerspectiveTransform(coords, dst),
                    (68, 90),
                    flags=cv.INTER_CUBIC,
                )
            )
    for v in vs:
        v.release()
    clear = np.array(a["coverage"]) < 0.001
    good = clear[1:] & clear[:-1]
    switches = np.any(np.diff(kernels, axis=0), axis=1)
    result = {
        "clear_pairs": int(good.sum()),
        "kernel_changes": int(switches.sum()),
        "clear_kernel_changes": int((good & switches).sum()),
    }
    for mode, images in history.items():
        d = np.diff(np.float32(images)[:, 5:-5, 5:-5], axis=0)
        e = np.abs(d).mean((1, 2))
        result[mode] = {
            "clear_mae": float(e[good].mean()),
            "clear_p95": float(np.percentile(e[good], 95)),
            "kernel_change": float(e[good & switches].mean()),
            "peak_pair_end": int(np.argmax(e * good) + 1),
            "all_mae": float(e.mean()),
            "mean_luma_step": float(abs(d.mean((1, 2)))[good].mean()),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(experiment(Path(sys.argv[1])), indent=2))
