"""Extra autonomous evidence only. All fitting is in the physical camera's local pixels."""

import numpy as np
import cv2 as cv
from .geometry import fit, corner_normals, unit, estimate, infer


def aperture(frames):
    # Ignore persistent blank borders, never a changing dark scene.
    h, w = frames[0].shape[:2]
    active = np.median([cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in frames], 0) > 12

    def interval(values):
        # Allow an isolated caption line outside a letterbox.
        runs = np.flatnonzero(
            np.convolve((values > 0.12).astype(int), np.ones(4), mode="valid") == 4
        )
        if len(runs) and runs[-1] - runs[0] > 0.7 * len(values):
            return int(runs[0]), int(runs[-1] + 4)
        return 0, len(values)

    x, r = interval(active.mean(0))
    y, t = interval(active.mean(1))
    return x, y, r, t


def crease(frame, depth, mask, q, focal):
    h, w = mask.shape
    L = max(w, h)
    ys, xs = np.where(cv.erode(mask.astype("uint8"), None, iterations=4))
    if len(xs) < 300:
        return None
    take = max(1, len(xs) // 3000)
    xs, ys = xs[::take], ys[::take]
    xy = (np.c_[xs, ys] - [w / 2, h / 2]) / L
    clouds = [
        np.c_[xy, d[ys, xs] / max(1e-6, np.ptp(np.percentile(d, [2, 98])))]
        for d in depth
    ]
    _, err = fit(clouds[0])
    if err < 0.008:
        return None
    best = None
    for split in np.linspace(0.15 * w, 0.85 * w, 29):
        side = xs < split
        if min(side.mean(), 1 - side.mean()) < 0.12:
            continue
        a, e = fit(clouds[0][side])
        b, f = fit(clouds[0][~side])
        if not a[0] < 0 < b[0]:
            continue
        x0 = w / 2 + L * (a[2] - b[2]) / (b[0] - a[0])
        cost = e * side.mean() + f * (1 - side.mean())
        if abs(split - x0) < 0.08 * w and (best is None or cost < best[0]):
            best = cost, x0
    if not best or best[0] > 0.47 * err:
        return None
    # Find a continuous signed intensity step near the depth crease. Score
    # independent scanlines, so a single high-contrast edge cannot dominate.
    gray = cv.GaussianBlur(
        cv.cvtColor(frame, cv.COLOR_BGR2GRAY).astype(float), (5, 5), 1
    )
    radius = max(2, round(0.006 * min(w, h)))
    rows = np.arange(h)
    winner = None
    for slope in np.linspace(-0.24, 0.24, 49):
        col = np.rint(best[1] + (rows - h / 2) * slope).astype(int)[
            :, None
        ] + np.arange(-round(0.055 * w), round(0.055 * w) + 1)
        ok = (col >= radius) & (col < w - radius)
        col = col.clip(radius, w - radius - 1)
        yy = rows[:, None]
        ok &= mask[yy, col - radius] & mask[yy, col + radius]
        diff = gray[yy, col + radius] - gray[yy, col - radius]
        for sign in (-1, 1):
            good = ok & (sign * diff > 2.5)
            scores = np.sum(np.where(good, np.minimum(sign * diff, 12), 0), axis=0)
            j = int(scores.argmax())
            if good[:, j].mean() < 0.16 or np.ptp(rows[good[:, j]]) < 0.32 * h:
                continue
            if winner is None or scores[j] > winner[0]:
                winner = scores[j], slope, float(col[h // 2, j]), int(good[:, j].sum())
    if not winner:
        return None
    _, slope, x0, support = winner
    side = xs < x0 + slope * (ys - h / 2)
    if min(side.mean(), 1 - side.mean()) < 0.12:
        return None
    alternatives = []
    for points in clouds:
        a, e = fit(points[side])
        b, f = fit(points[~side])
        full = fit(points)[1]
        if full < 0.008 or e * side.mean() + f * (1 - side.mean()) > 0.47 * full:
            return None
        if not a[0] < 0 < b[0] or max(abs(a[1] / a[0]), abs(b[1] / b[0])) > 0.48:
            return None
        predicted = w / 2 + L * (a[2] - b[2]) / (b[0] - a[0])
        lean = (a[1] - b[1]) / (b[0] - a[0])
        if abs(predicted - x0) > 0.055 * w or abs(lean - slope) > 0.12:
            return None
        normals = corner_normals(a, b, focal)
        if normals is None or normals[:, 2].min() < 0.37:
            return None
        alternatives.append(normals)
    if np.min(np.sum(alternatives[0] * alternatives[1], axis=1)) < np.cos(
        np.deg2rad(7)
    ):
        return None
    distances = q[:, 0] - x0 - slope * (q[:, 1] - h / 2)
    if distances.min() <= 0 <= distances.max():
        raise ValueError("Poster spans two supported wall planes.")
    k = int(distances.mean() > 0)
    normal = unit(np.mean(alternatives, axis=0)[k])
    vertical = unit(np.cross(*np.mean(alternatives, axis=0)))
    if vertical[1] < 0:
        vertical = -vertical
    yy, xx = np.indices((h, w))
    labels = np.where(mask, 1 + (xx >= x0 + slope * (yy - h / 2)), 0).astype(np.int32)
    return (
        normal,
        vertical,
        labels,
        dict(
            method="Two depth fits confirmed by a sloped wall seam",
            confidence="Moderate",
            assumption="Orthogonal walls, relative inverse depth and estimated focal length",
            seam_support_rows=support,
            seam_slope=float(slope),
            plane=k + 1,
            regions=[
                dict(id=i + 1, normal=unit(n).tolist())
                for i, n in enumerate(np.mean(alternatives, axis=0))
            ],
            normals=np.mean(alternatives, axis=0).tolist(),
            mirrored_estimates=np.array(alternatives)[:, k].tolist(),
        ),
    )


def directed(frame, mask, q, box):
    x, y, r, t = box
    image = frame[y:t, x:r]
    local = mask[y:t, x:r]
    prior = q - [x, y]
    if np.any(prior < 0) or np.any(prior >= [r - x, t - y]):
        raise ValueError("Placement outside active camera.")
    depth, runtime = infer(image)
    K, N, V, labels, data = estimate(image, depth, local, prior)
    data["initial_method"] = data["method"]
    if data["confidence"] == "Low":
        pair = crease(image, depth, local, prior, K[0, 0] / max(local.shape))
        if pair:
            N, V, labels, extra = pair
            data.update(extra)
    K[:2, 2] += [x, y]
    data.update(
        principal_point=K[:2, 2].tolist(), active_camera=box, vertical=V.tolist()
    )
    for key in ("vp", "vertical_vp"):
        if data[key] is not None:
            data[key] = (np.array(data[key]) + [x, y]).tolist()
    pad = ((y, frame.shape[0] - t), (x, frame.shape[1] - r))
    return (
        np.pad(depth, ((0, 0), *pad), mode="edge"),
        runtime,
        K,
        N,
        V,
        np.pad(labels, pad),
        data,
    )
