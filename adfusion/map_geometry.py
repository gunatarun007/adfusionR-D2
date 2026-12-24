"""Projection adapter only for independently verified experimental map tracks."""

import cv2 as cv
import numpy as np

from .geometry import diagnostics
from .surfaces import diagnostic, maps


def placement(out, info, grid, matrices, aspect, plane, safe, local):
    stable, _ = maps(info, matrices, grid)
    q = local["world_quads"][0].copy()
    quads = local["world_quads"].copy()
    W = local["world"]
    K = local["K"]
    normal = local["normal"]
    if (
        len(quads) != len(matrices)
        or not np.isfinite(quads).all()
        or abs(np.linalg.norm(W[1] - W[0]) / np.linalg.norm(W[3] - W[0]) - aspect)
        > 1e-4
    ):
        raise ValueError("Inconsistent mapped artwork geometry")
    for M, v in zip(matrices, quads, strict=True):
        if (
            not cv.isContourConvex(v)
            or np.linalg.norm(cv.perspectiveTransform(q[None], M)[0] - v, axis=1).max()
            > 0.1
        ):
            raise ValueError("Invalid map projection")
    if not safe.any() or stable[safe > 0].mean() < 0.992:
        raise ValueError("Insufficient repeated semantic wall evidence")
    region = stable & (plane > 0)
    frame = info[1][0]
    diagnostic(out, frame, region, [q], q, {}, 1)
    data = {
        "plane": 1,
        "normal": normal.tolist(),
        "method": "Multi-view world anchor",
        "confidence": "Verified multi-view",
        "adjusted": True,
        "focal_px": float(K[0, 0]),
        "regions": [{"id": 1, "normal": normal.tolist()}],
        "world": W.tolist(),
        "peak_external_p85": float(local["peak_hold"]),
    }
    y, x = np.indices(stable.shape)
    rays = np.stack([x, y, np.ones_like(x)], axis=2) @ np.linalg.inv(K).T
    inv_depth = np.maximum(0, -rays @ normal) * region
    diagnostics(
        out, frame, inv_depth, region.astype("uint8"), data, q, K, normal, None, aspect
    )
    return (
        q,
        quads,
        {"legacy": False, "source": "verified world projection"},
        region,
        data,
    )


def initial_exposure(patch, background, quad):
    # A neutral exposure prior from outside the artwork only. Retain the
    # renderer's chromatic, foreground and temporal checks.
    ring = cv.fillConvexPoly(
        np.ones(patch.shape[:2], np.uint8), np.rint(quad).astype(np.int32), 0
    )
    ring = cv.erode(ring, None, iterations=3) > 0
    diff = (patch.astype("float32") - background)[ring]
    if len(diff) < 80:
        return 0.0
    luminance = diff @ np.array([0.114, 0.587, 0.299])
    offset = float(np.median(luminance))
    if abs(offset) > 32 or (abs(luminance - offset) < 7).mean() < 0.7:
        return 0.0
    # Require both sides of the boundary to independently agree on brightness.
    _, x = np.where(ring)
    for half in [x < np.median(x), x >= np.median(x)]:
        if half.sum() < 40 or abs(np.median(luminance[half]) - offset) > 4:
            return 0.0
    return offset
