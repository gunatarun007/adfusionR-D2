"""Autonomous wall seeds. A seed is verified before any release rendering work."""

import cv2 as cv
import numpy as np
from adfusion import anchors as A
from adfusion.surfaces import segment, split_planes
from adfusion.human import Hybrid
from .media import MODEL
from .direction import frames, SOURCE


def regions(frame, semantic, person):
    h, w = frame.shape[:2]
    wall = (
        cv.resize(semantic.astype("uint8"), (w, h), interpolation=cv.INTER_NEAREST) > 0
    )
    # Separate structural barriers on a coarse image, then track full-resolution
    # texture. The release placement mask is still checked independently.
    structural = cv.GaussianBlur(frame, (0, 0), max(2.5, min(w, h) / 160))
    clear, _ = split_planes(structural, wall & (person == 0))
    n, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(clear))
    for k in np.argsort(-stats[1:, 4])[:4] + 1:
        if stats[k, 4] < 0.012 * w * h:
            continue
        mask = cv.erode(np.uint8(labels == k), None, iterations=6)
        if cv.distanceTransform(mask, cv.DIST_L2, 3).max() < 26:
            continue
        yield mask


def checked(a, b, ids, shape):
    train = ids % 4 != 0
    if train.sum() < 20 or (~train).sum() < 6:
        raise ValueError("too few held-out landmarks")
    H, m = cv.findHomography(a[train], b[train], cv.RANSAC, 2.0)
    if H is None or not np.isfinite(H).all() or m.mean() < 0.7:
        raise ValueError("inconsistent plane")
    error = A.norm(A.project(a, H), b)
    hold = float(np.percentile(error[~train], 85))
    ok = error < 2
    if hold > 1.25 or ok.mean() < 0.7:
        raise ValueError("held-out reprojection")
    x, y, w, h = cv.boundingRect(a)
    if not A.distributed(a[ok], (w, h)) or min(w, h) < 0.1 * min(shape):
        raise ValueError("insufficient local spread")
    rms = float(np.sqrt(np.mean(error[ok] ** 2)))
    if rms > 1:
        raise ValueError("high residual")
    hull = cv.convexHull(a[ok])[:, 0]
    scale = hull @ H[2, :2] + H[2, 2]
    area = cv.contourArea(A.project(hull, H), oriented=True) / cv.contourArea(
        hull, oriented=True
    )
    if scale.min() <= 0 or np.ptp(scale) > 0.35 * scale.mean() or not 0.4 < area < 2.5:
        raise ValueError("unsafe local projection")
    return H, ok, [int(ok.sum()), float(ok.mean()), rms], hold


def follow(images, mask, blocked, log):
    gray = images[0]
    pts = cv.goodFeaturesToTrack(gray, 600, 0.001, 5, mask=mask, blockSize=5)
    p = pts[:, 0] if pts is not None else np.empty((0, 2), np.float32)
    log.update(
        features=len(p), verified=0, refresh=[0], heldout_max=0.0, closure_max=0.0
    )
    if len(p) < 26:
        raise ValueError("sparse plane")
    ids = np.arange(len(p))
    a = p.copy()
    hs = [np.eye(3)]
    quality = [[len(p), 1, 0]]
    supports = [p]
    safe = mask.copy()
    key = 0
    for i, g in enumerate(images[1:], 1):
        b, ok = A.flow(gray, g, a)
        ok &= A.unmasked(b, blocked(i))
        ids = ids[ok]
        b = b[ok]
        if i == 1:
            log["adjacent"] = len(ids)
        H, good, stats, hold = checked(p[ids], b, ids, g.shape)
        ids, b = ids[good], b[good]
        # A chained track is never the sole authority. Re-match to the
        # original texture using the predicted displacement as initialization.
        if i - key >= 6 or len(ids) < 0.8 * len(a) or i == len(images) - 1:
            pred = A.project(p, H)
            cur, valid, err = cv.calcOpticalFlowPyrLK(
                images[0], g, p, pred.copy(), flags=cv.OPTFLOW_USE_INITIAL_FLOW
            )
            back, rev, _ = cv.calcOpticalFlowPyrLK(
                g, images[0], cur, p.copy(), flags=cv.OPTFLOW_USE_INITIAL_FLOW
            )
            yes = (
                (valid.ravel() > 0)
                & (rev.ravel() > 0)
                & (err.ravel() < 13)
                & (A.norm(back, p) < 0.8)
                & A.unmasked(cur, blocked(i))
            )
            fresh = np.where(yes)[0]
            T, keep, stats, extra = checked(p[fresh], cur[fresh], fresh, g.shape)
            drift = float(A.norm(A.project(p, H), A.project(p, T)).max())
            if drift > 2:
                raise ValueError("keyframe drift")
            log["closure_max"] = max(log["closure_max"], drift)
            H = T
            ids = fresh[keep]
            b = cur[ids]
            key = i
            log["refresh"].append(i)
            hold = max(hold, extra)
        hull = cv.fillConvexPoly(
            np.zeros_like(safe), cv.convexHull(np.int32(p[ids])), 1
        )
        safe &= hull
        if not safe.any():
            raise ValueError("no common supported area")
        log.update(verified=i, heldout_max=max(log["heldout_max"], hold))
        hs.append(H)
        quality.append(stats)
        supports.append(b)
        a = b
        gray = g
    count = min(map(len, supports))
    return dict(
        matrices=np.array(hs),
        quality=np.array(quality),
        support=np.stack([s[:count] for s in supports]),
        plane=mask,
        safe=safe,
    )


def search(root, box, meta, notify):
    x, y, r, t = box
    w, h = r - x, t - y
    grid = (944, 531) if w * 9 == h * 16 and w >= 944 else (w, h)
    length = min(meta["frames"], max(7, round(meta["fps"])))
    starts = np.unique(np.linspace(0, meta["frames"] - length, 6, dtype=int)).tolist()
    src = root / SOURCE

    def crop(f):
        return cv.resize(f[y:t, x:r], grid, interpolation=cv.INTER_AREA)

    refs = list(map(crop, frames(src, starts)))
    preds = segment(refs)
    net = Hybrid(MODEL)
    logs = []
    best = None
    views = {}
    cap = cv.VideoCapture(str(src))
    try:
        for start, ref, pred in zip(starts, refs, preds, strict=True):
            notify(f"Testing wall planes from frame {start}")
            masks = list(regions(ref, pred[1] == 0, A.people(ref, net)))
            if not masks:
                logs.append(dict(start=start, error="no separated wall"))
                continue
            cap.set(1, start)
            images = []
            blocks = {}
            for i in range(length):
                ok, f = cap.read()
                if not ok:
                    raise ValueError("Incomplete plane window")
                images.append(crop(f))

            def blocked(i):
                if i not in blocks:
                    blocks[i] = A.people(images[i], net)
                return blocks[i]

            grays = [cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in images]
            overlay = ref.copy()
            for idx, mask in enumerate(masks):
                row = dict(start=start, plane=idx + 1)
                logs.append(row)
                overlay[mask > 0] = overlay[mask > 0] // 2 + np.uint8(
                    [(idx % 2) * 100, 100, 60]
                )
                try:
                    track = follow(grays, mask, blocked, row)
                    radius = float(
                        cv.distanceTransform(track["safe"], cv.DIST_L2, 3).max()
                    )
                    if radius < 26:
                        raise ValueError("too little verified area")
                    score = radius / (1 + row["heldout_max"])
                    if best is None or score > best[0]:
                        best = (score, (start, start + length), track, row)
                except ValueError as exc:
                    row["error"] = str(exc)
            views[f"Plane evidence {start}"] = overlay
    finally:
        cap.release()
    return best, logs, views
