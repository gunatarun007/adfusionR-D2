"""Check camera projections against external wall tracks, never arbitrary scene flow."""

import cv2 as cv
import numpy as np

from adfusion import anchors as A
from adfusion.human import Hybrid

from .agent_tools import ToolError
from .media import MODEL


def mapped_seed(out, c, index):
    with np.load(out / "poses.npz") as z:
        T, K, stats = z["T"], z["K"], z["stats"]
    with np.load(out / f"context{index}.npz") as z:
        checks = z["checks"]
        W, n, obs = z["world"], z["normal"], z["observations"]
        if not np.array_equal(W, c["world"]) or list(z["span"]) != [
            c["start"],
            c["end"],
        ]:
            raise ToolError("Map evidence mismatch.")
    scale = 944 / 960
    cap = cv.VideoCapture(str(out.parent / "motion_original.mp4"))
    cap.set(1, c["start"])
    net = Hybrid(MODEL)
    keys = []
    support = []
    quality = []
    residual = []
    seq = range(c["start"], c["end"])
    if not np.array_equal(checks[:, 0], list(seq)) or not np.isfinite(checks).all():
        raise ToolError("Missing external camera check.")
    try:
        for i, (_, delta, count, hold, rms, ratio) in zip(seq, checks, strict=True):
            if (
                not np.isfinite(T[i]).all()
                or stats[i, 0] < 20
                or stats[i, 1] > 1.25
                or stats[i, 2] > 1
                or delta > 2
                or hold > 1.25
                or rms > 1
                or ratio < 0.7
                or count < 20
            ):
                raise ToolError("Unverified camera pose.")

            def project(X, i=i):
                xy = (X @ T[i, :, :3].T + T[i, :, 3]) @ K.T
                return (xy[:, :2] / xy[:, 2, None]).astype("f")

            q = project(W)
            keys.append(q * scale)
            ok, im = cap.read()
            if not ok:
                raise ToolError("Incomplete camera sequence")
            im = cv.resize(im, (960, 540), interpolation=cv.INTER_AREA)
            local = obs[obs[:, 0] == i]
            if len(local):
                valid = A.unmasked(local[:, 4:].astype("f"), A.people(im, net))
                local = local[valid]
                err = np.linalg.norm(project(local[:, 1:4]) - local[:, 4:], axis=1)
                if len(err) < 6 or np.percentile(err, 85) > 1.25 or np.mean(err**2) > 1:
                    raise ToolError("Insufficient visible surrounding evidence.")
                residual.append(np.percentile(err, 85))
            j = min(np.unique(obs[:, 0]), key=lambda k: abs(i - k))
            if abs(i - j) > 6:
                raise ToolError("Gap in wall evidence")
            support.append(project(obs[obs[:, 0] == j, 1:4]) * scale)
            quality.append([count, ratio, rms * scale])
    finally:
        cap.release()
    q = keys[0]
    plane = cv.fillConvexPoly(
        np.zeros((531, 944), "uint8"),
        np.int32(cv.convexHull(np.vstack([support[0], q]))),
        1,
    )
    safe = cv.fillConvexPoly(np.zeros_like(plane), np.int32(np.rint(q)), 1)
    count = min(map(len, support))
    return {
        "matrices": np.stack([cv.getPerspectiveTransform(q, v) for v in keys]),
        "quality": np.array(quality),
        "support": np.stack([v[:count] for v in support]),
        "safe": safe,
        "plane": plane,
        "world_quads": np.stack(keys),
        "normal": T[c["start"], :, :3] @ n,
        "K": np.diag([scale, scale, 1]) @ K,
        "world": W,
        "peak_hold": max(residual),
    }
