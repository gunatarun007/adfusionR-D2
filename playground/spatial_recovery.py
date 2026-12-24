"""Opt-in, full-camera only. Map proposals never authorize publication."""

import json
import subprocess as sp
import sys

import cv2 as cv
import numpy as np

from .agent_tools import ToolError
from .direction import SOURCE
from .media import HERE


def recover(root, notify):
    out = root / "spatial"
    out.mkdir(exist_ok=True)
    py = HERE.parent.parent / "work/spatial-env/Scripts/python.exe"
    if not py.exists():
        raise ToolError("Missing isolated PyCOLMAP runtime.")
    src = root / SOURCE
    with (out / "process.log").open("w") as f:
        for label, args in [
            ("Reconstructing camera path", [py, "spatial/map_scene.py", src, out]),
            ("Checking poses", [py, "spatial/poses.py", src, out]),
            ("Segmenting physical walls", [sys.executable, "-m", "spatial.masks", out]),
            (
                "Checking surrounding wall landmarks",
                [py, "spatial/evidence.py", out, out / "anchors.json"],
            ),
            ("Preparing experimental previews", [py, "spatial/render.py", out]),
        ]:
            notify(label)
            result = sp.run(
                args, check=False, cwd=HERE.parent, stdout=f, stderr=f, timeout=180
            )
            if result.returncode:
                raise ToolError(label + " failed. No validated 3D seed.")
    return inspect(out)


def inspect(out):
    with np.load(out / "poses.npz") as data:
        T, K, _D, stats, X = [data[k] for k in ("T", "K", "D", "stats", "X")]
    C = -np.einsum("nji,nj->ni", T[:, :, :3], T[:, :, 3])
    good = stats[:, 0] > 0
    if not good.any():
        raise ToolError("No verified 3D poses.")
    rows = json.loads((out / "anchors.json").read_text())[:3]
    cloud = np.vstack([X, C[good]])
    axes = np.linalg.svd(C[good] - C[good].mean(0), full_matrices=False)[2][:2]
    xy = cloud @ axes.T
    lo, hi = np.percentile(xy, [1, 99], axis=0)
    xy = np.int32(
        12 + np.clip((xy - lo) / np.maximum(hi - lo, 1e-6), 0, 1) * [680, 340]
    )
    graph = np.full((365, 705, 3), 245, "uint8")
    for a in xy[: len(X)]:
        cv.circle(graph, a, 1, (90, 90, 90), -1)
    for a in xy[len(X) :]:
        cv.circle(graph, a, 2, (30, 100, 230), -1)
    views = {"Map PCA · gray points, orange camera centers": graph}
    if rows:
        for i, s in enumerate(
            np.vsplit(
                cv.imread(str(out / "sheet.jpg")),
                len(json.loads((out / "anchors.json").read_text())),
            )[:3]
        ):
            views[f"S{i + 1} · provisional, no foreground validation"] = s
    return {
        "poses": int(good.sum()),
        "frames": len(T),
        "map_points": len(X),
        "median_hold85": float(np.median(stats[good, 1])),
        "focal": float(K[0, 0]),
        "anchors": [dict(id=f"S{i + 1}", **c) for i, c in enumerate(rows)],
        "note": "Inspect alternatives. Only try_spatial_anchor can submit one for independent validation.",
    }, views


def seed(out, c):
    from .map_support import mapped_seed

    rows = json.loads((out / "anchors.json").read_text())
    for index, row in enumerate(rows):
        if (
            row.get("evidence")
            and row["world"] == c["world"]
            and row["start"] == c["start"]
            and row["end"] == c["end"]
        ):
            return mapped_seed(out, row, index)
    raise ToolError("Missing matching verified 3D evidence.")
