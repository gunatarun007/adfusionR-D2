"""Conservative second pass for smooth panels with surrounding structural detail."""

import cv2 as cv
import numpy as np

from .motion_tracking import project

MODELS = ("static", "translation", "similarity", "affine", "projective")


def fit_model(kind, a, b):
    H = np.eye(3)
    if kind == "static":
        return H
    if kind == "translation":
        H[:2, 2] = np.median(b - a, axis=0)
        return H
    if kind == "projective":
        H, _ = cv.findHomography(a, b, cv.RANSAC, 1.8)
    else:
        fit = (
            cv.estimateAffinePartial2D if kind == "similarity" else cv.estimateAffine2D
        )
        M, _ = fit(a, b, ransacReprojThreshold=1.8)
        if M is None:
            return None
        H[:2] = M
    return H if H is not None and np.isfinite(H).all() else None


def people(frame, hybrid):
    if hybrid is None:
        return np.zeros(frame.shape[:2], np.uint8)
    hybrid.net.setInput(
        cv.dnn.blobFromImage(frame, 1 / 127.5, (192, 192), (127.5,) * 3, swapRB=True)
    )
    hybrid.calls += 1
    prob = cv.resize(hybrid.net.forward()[0, 1], frame.shape[1::-1])
    return cv.dilate(np.uint8(prob > 0.35), None, iterations=12)


def unmasked(points, mask):
    h, w = mask.shape
    x, y = np.rint(points).astype(int).T
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    valid[valid] = mask[y[valid], x[valid]] == 0
    return valid


def features(gray, mask):
    # Limit the vote of each object, including densely patterned prints.
    h, w = gray.shape
    pts = []
    for row in np.array_split(np.arange(h), 6):
        for col in np.array_split(np.arange(w), 9):
            s = np.s_[row[0] : row[-1] + 1, col[0] : col[-1] + 1]
            p = cv.goodFeaturesToTrack(gray[s], 18, 0.025, 9, mask=1 - mask[s])
            if p is not None:
                pts.extend(p[:, 0] + [col[0], row[0]])
    if len(pts) < 24:
        raise ValueError("Too few background anchors")
    return np.float32(pts)


def flow(ref, gray, p):
    q, ok, err = cv.calcOpticalFlowPyrLK(ref, gray, p, None)
    back, good, _ = cv.calcOpticalFlowPyrLK(gray, ref, q, None)
    valid = (
        (ok.ravel() > 0)
        & (good.ravel() > 0)
        & (err.ravel() < 13)
        & (np.linalg.norm(back - p, axis=1) < 0.8)
    )
    return q, valid


def distributed(p, size):
    return (
        len(p) >= 20
        and np.all(np.ptp(p, axis=0) > np.multiply(size, [0.25, 0.22]))
        and cv.contourArea(cv.convexHull(p)) > 0.045 * np.prod(size)
    )


def norm(a, b):
    return np.linalg.norm(a - b, axis=1)


def select(samples, p, size):
    # One family for the entire shot avoids switching jitter. Interleave test
    # points across tiles. Prefer simpler transforms for comparable residuals.
    scores = {}
    for kind in MODELS:
        errors = []
        for q, ok in samples:
            train = ok & (np.arange(len(p)) % 4 != 0)
            test = ok & ~train
            if test.sum() < 5 or not distributed(p[train], size):
                break
            H = fit_model(kind, p[train], q[train])
            if H is None:
                break
            errors.extend(norm(project(p[test], H), q[test]))
        else:
            scores[kind] = float(np.percentile(errors, 85))
    if not scores or min(scores.values()) > 1.5:
        raise ValueError("Inconsistent background motion")
    return min(
        scores, key=lambda k: scores[k] + [0, 0.08, 0.15, 0.24, 0.38][MODELS.index(k)]
    ), scores


def refine_plane(p, q, H, size):
    # Continuous robust weights avoid single-frame RANSAC membership jumps.
    scale = max(size)
    x, y = (p.astype(float) / scale).T
    u, v = (q.astype(float) / scale).T
    z = np.zeros_like(x)
    a = np.c_[x, y, z + 1, z, z, z, -u * x, -u * y]
    b = np.c_[z, z, z, x, y, z + 1, -v * x, -v * y]
    for _ in range(5):
        weights = 1 / (1 + (norm(project(p, H), q) / 1.2) ** 2)
        lhs = np.vstack([a, b]) * np.tile(weights, 2)[:, None]
        result = np.linalg.lstsq(lhs, np.r_[u, v] * np.tile(weights, 2), rcond=None)[0]
        H = np.append(result, 1).reshape(3, 3)
        H[:2, 2] *= scale
        H[2, :2] /= scale
    return H


def supported_wall(wall, base, support, mask):
    hull = cv.fillConvexPoly(np.zeros_like(mask), np.int32(cv.convexHull(support)), 1)
    nearby = cv.distanceTransform(1 - hull, cv.DIST_L2, 3) < 0.12 * len(mask)
    neutral = cv.cvtColor(base, cv.COLOR_BGR2HSV)[:, :, 1] < 70
    return wall & neutral & (nearby & (mask == 0))[: len(wall)]


def recover(src, size, hybrid, progress, semantic=None, *, reference=None):
    cap = cv.VideoCapture(str(src))
    w, h = size
    n = int(cap.get(7))

    def read():
        ok, f = cap.read()
        if not ok:
            raise ValueError("Incomplete clip")
        frame = cv.resize(f, size, interpolation=cv.INTER_AREA)
        return frame, cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    try:
        ref_index = reference or 0
        if ref_index:
            cap.set(1, ref_index)
        frame, ref = read()
        mask = people(frame, hybrid)
        # Preliminary smooth neutral surface evidence, independent of registration.
        neutral = (
            (cv.cvtColor(frame, cv.COLOR_BGR2HSV)[:, :, 1] < 70)
            & (ref > 65)
            & (ref < 245)
            & (mask == 0)
        )
        if semantic is not None:
            neutral = semantic & (mask == 0)
        smooth = neutral & (cv.dilate(cv.Canny(ref, 18, 42), None, iterations=5) == 0)
        if semantic is not None:
            smooth = neutral
        if cv.distanceTransform(np.uint8(smooth), cv.DIST_L2, 3).max() < 35:
            raise ValueError("No broad background surface")
        p = features(ref, mask)
        samples = []
        sample_ids = np.unique(np.linspace(1, n - 1, 11, dtype=int))
        for i in sample_ids:
            if i == ref_index:
                i = 0
            cap.set(1, int(i))
            f, g = read()
            q, ok = flow(ref, g, p)
            if reference is None:
                x, y = np.clip(np.rint(q).astype(int), 0, [w - 1, h - 1]).T
                ok &= people(f, hybrid)[y, x] == 0
            else:
                ok &= unmasked(q, people(f, hybrid))
            if not distributed(p[ok], size):
                raise ValueError("Insufficient fixed structure")
            M, _ = cv.estimateAffinePartial2D(p[ok], q[ok], ransacReprojThreshold=3)
            if M is None:
                raise ValueError("No common background motion")
            ok &= norm(p @ M[:, :2].T + M[:, 2], q) < 4
            samples.append((q, ok))
        keep = np.mean([ok for _, ok in samples], axis=0) >= 0.85
        p = p[keep]
        if not distributed(p, size):
            raise ValueError("No persistent distributed anchors")
        kind, scores = select([(q[keep], ok[keep]) for q, ok in samples], p, size)
        matrices = []
        quality = []
        support = []
        cap.set(1, 0)
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        for i in range(n):
            if progress and i % 4 == 0:
                progress("Validating background anchors", i, n)
            frame, gray = read()
            q, ok = flow(ref, gray, p)
            if reference is not None:
                foreground = people(frame, hybrid)
                if i == 0:
                    mask = foreground
                ok &= unmasked(q, foreground)
            if not distributed(p[ok], size):
                raise ValueError("Lost background anchors")
            H = fit_model(kind, p[ok], q[ok])
            if H is None:
                raise ValueError("Degenerate anchor fit")
            if kind == "projective":
                H = refine_plane(p[ok], q[ok], H, size)
            residual = norm(project(p, H), q)
            valid = ok & (residual < 2)
            if valid.mean() < 0.7 or not distributed(p[valid], size):
                raise ValueError("Split or occluded background")
            rms = float(np.sqrt(np.mean(residual[valid] ** 2)))
            if rms > 1 or (
                kind == "static"
                and np.linalg.norm(np.median((q - p)[valid], axis=0)) > 0.24
            ):
                raise ValueError("Uncertain background alignment")
            if ref_index:
                # The mosaic and geometry still use frame zero as their coordinate system.
                if i == 0:
                    if abs(np.linalg.det(H)) < 1e-9:
                        raise ValueError("Singular reference transform")
                    origin = np.linalg.inv(H)
                H = H @ origin
                if not np.isfinite(H).all() or abs(H[2, 2]) < 1e-9:
                    raise ValueError("Invalid reference transform")
                H /= H[2, 2]
            box = project(corners, H)
            if (
                norm(box, corners).max() > 0.18 * max(size)
                or np.abs(H[2, :2]) @ size > 0.06
                or not cv.isContourConvex(box)
            ):
                raise ValueError("Unsafe background projection")
            matrices.append(H)
            quality.append([valid.sum(), valid.mean(), rms])
            support.append(q[valid])
        return (np.array(matrices), np.array(quality), support, []), kind, scores, mask
    finally:
        cap.release()
