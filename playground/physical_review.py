"""Per-draft measurements. The provider sees still images and scalar observations only."""

import cv2 as cv
import numpy as np
from .direction import SOURCE, RESULT, frames, read
from .agent_tools import ToolError


def rectify(im, q):
    H = cv.getPerspectiveTransform(
        np.float32(q), np.float32([[0, 0], [95, 0], [95, 127], [0, 127]])
    )
    return cv.warpPerspective(im, H, (96, 128), flags=cv.INTER_CUBIC)


def measure(folder):
    with np.load(folder / "motion.npz") as z:
        qs = z["quads"]
        cov = z["coverage"]
        quality = z["quality"]
    speed = np.linalg.norm(np.diff(qs, axis=0), axis=2).mean(1)
    bend = np.linalg.norm(np.diff(qs, axis=0, n=2), axis=2).mean(1)
    diff = []
    brightness = []
    old = None
    video = cv.VideoCapture(str(folder / RESULT))
    try:
        for i, q in enumerate(qs):
            ok, f = video.read()
            if not ok:
                raise ToolError("Incomplete temporal preview.")
            crop = cv.cvtColor(rectify(f, q), cv.COLOR_BGR2GRAY)[8:-8, 6:-6]
            brightness.append(float(crop.mean()))
            if old is not None:
                diff.append(float(cv.absdiff(crop, old).mean()))
            old = crop
    finally:
        video.release()
    clear = (cov[:-1] < 0.005) & (cov[1:] < 0.005)
    p95 = lambda a: round(float(np.percentile(a, 95)), 4) if len(a) else None
    peak = int(np.argmax(bend)) + 1
    diff = np.array(diff)
    trace = dict(
        corner_step_p95_px=p95(speed),
        corner_step_max_px=round(float(speed.max()), 4),
        corner_accel_p95_px=p95(bend),
        peak_accel_frame=peak,
        clear_pairs=int(clear.sum()),
        clear_warped_luma_mae_p95=p95(diff[clear]),
        clear_luma_jump_p95=p95(abs(np.diff(brightness))[clear]),
        coverage_change_p95=p95(abs(np.diff(cov))),
        reprojection_grid_p95_px=p95(quality[:, 2]),
        min_inliers=int(quality[:, 0].min()),
        peak_change_frame=int(np.argmax(np.where(clear, diff, -1))) + 1
        if clear.any()
        else peak,
    )
    path = folder / "stability.npz"
    if path.exists():
        with np.load(path) as z:
            trace.update(
                mask_delta_p95=p95(z["mask_delta"]),
                paper_gain_delta_p95=p95(abs(np.diff(z["gain"]))),
                opacity_delta_p95=p95(abs(np.diff(z["opacity"]))),
                local_anchor_frames=int(np.isfinite(z["residual"]).sum()),
                local_residual_p95_px=p95(z["residual"][np.isfinite(z["residual"])]),
            )
    return trace


def sheet(folder, focus):
    with np.load(folder / "motion.npz") as z:
        qs = z["quads"]
    n = len(qs)
    ids = list(
        range(max(0, min(focus - 3, n - 8)), min(n, max(0, min(focus - 3, n - 8)) + 8))
    )
    ims = frames(folder / RESULT, ids)
    original = frames(folder / SOURCE, ids)
    center = qs[ids].mean((0, 1))
    radius = max(24, int(1.05 * np.max(np.ptp(qs[ids], axis=1))))

    def fixed(f):
        return cv.resize(
            cv.getRectSubPix(f, (radius * 2, radius * 2), tuple(map(float, center))),
            (126, 126),
            interpolation=cv.INTER_AREA,
        )

    def tiles(crops):
        cells = []
        for i, im in zip(ids, crops, strict=True):
            cell = cv.copyMakeBorder(im, 18, 0, 0, 0, cv.BORDER_CONSTANT)
            cv.putText(cell, str(i), (3, 14), 0, 0.42, (255, 255, 255), 1, cv.LINE_AA)
            cells.append(cell)
        cells += [np.zeros_like(cells[0])] * (8 - len(cells))
        return np.vstack([np.hstack(cells[:4]), np.hstack(cells[4:])])

    return {
        "Fixed crop · original": tiles(map(fixed, original)),
        "Fixed crop · edit": tiles(map(fixed, ims)),
        "Rectified poster · edit": tiles(
            [rectify(f, qs[i]) for i, f in zip(ids, ims, strict=True)]
        ),
    }


def planes(folder):
    data = read(folder / "geometry.json")
    keys = (
        "normal",
        "initial_method",
        "method",
        "confidence",
        "adjusted",
        "intrinsics",
        "principal_point",
        "active_camera",
        "focal_px",
        "vp",
        "vertical_vp",
        "focal_sensitivity_px",
        "mirrored_estimates",
        "seam_support_rows",
        "assumption",
        "relative_gradient",
        "residual",
        "plane",
    )
    info = {k: data[k] for k in keys if k in data}
    info["alternatives"] = [
        {k: v for k, v in r.items() if k in ("id", "inverse_plane", "normal", "mad")}
        for r in data["regions"][:4]
    ]
    info["warning"] = (
        "Low confidence means orientation is unresolved. A default normal is not a measurement."
    )
    return info, {
        k: cv.imread(str(folder / (k + ".jpg")))
        for k in ("depth", "planes", "orientation", "grid", "quad")
    }
