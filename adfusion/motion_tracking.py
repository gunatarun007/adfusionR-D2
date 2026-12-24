"""Reference-based registration of camera pans across a distant wall."""

import cv2 as cv
import numpy as np


def project(points, H):
    return cv.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), H)[:, 0]


def fit(a, b, shape, model):
    if len(a) < 10:
        raise ValueError("few matches")
    if model == "projective":
        H, mask = cv.findHomography(a, b, cv.RANSAC, 2.0)
    else:
        M, mask = cv.estimateAffinePartial2D(a, b, ransacReprojThreshold=2.0)
        H = None if M is None else np.vstack([M, [0, 0, 1]])
    if H is None or not np.isfinite(H).all():
        raise ValueError("degenerate registration")
    ok = mask.ravel() > 0
    p = a[ok]
    h, w = shape
    if (
        len(p) < 10
        or ok.mean() < 0.32
        or np.ptp(p[:, 0]) < 0.22 * w
        or np.ptp(p[:, 1]) < 0.08 * h
    ):
        raise ValueError("insufficient consensus or spatial support")
    pred = project(p, H)
    residual = np.linalg.norm(pred - b[ok], axis=1)
    box = project([[0, 0], [w, 0], [w, h], [0, h]], H)
    ratio = np.linalg.norm(box - np.roll(box, 1, axis=0), axis=1) / [h, w, h, w]
    if not cv.isContourConvex(box) or ratio.min() < 0.65 or ratio.max() > 1.5:
        raise ValueError("unsafe geometry")
    if np.sqrt(np.mean(residual**2)) > 1.45:
        raise ValueError("Large fitting error")
    return (
        H,
        [int(ok.sum()), float(ok.mean()), float(np.sqrt(np.mean(residual**2)))],
        pred,
    )


def track(
    src, model="similarity", band=0.39, size=(944, 531), progress=None, foreground=None
):
    v = cv.VideoCapture(str(src))
    center = [[size[0] / 2, size[1] * 160 / 531]]
    ref = None
    transforms = []
    quality = []
    support = []
    recovered = []
    sift = cv.SIFT_create(1500, contrastThreshold=0.015)
    matcher = cv.BFMatcher()
    for i in range(int(v.get(7))):
        if progress and i % 5 == 0:
            progress("Tracking the camera", i, int(v.get(7)))
        ok, frame = v.read()
        if not ok:
            raise ValueError("truncated clip")
        if foreground:
            blocked = foreground(cv.resize(frame, size, interpolation=cv.INTER_AREA))
        gray = cv.cvtColor(
            cv.resize(frame, size, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
        )
        if ref is None:
            ref = gray
            mask = np.zeros_like(ref)
            mask[: int(band * len(mask))] = 255
            if foreground:
                mask[blocked > 0] = 0
            p = cv.goodFeaturesToTrack(ref, 550, 0.001, 6, mask=mask, blockSize=5)
            if p is None:
                raise ValueError("no background features")
            keys, desc = sift.detectAndCompute(ref, mask)
            H = np.eye(3)
        guess = project(p, H).reshape(-1, 1, 2)
        end, status, err = cv.calcOpticalFlowPyrLK(
            ref,
            gray,
            p,
            guess,
            flags=cv.OPTFLOW_USE_INITIAL_FLOW,
            winSize=(21, 21),
            maxLevel=3,
        )
        back, valid, _ = cv.calcOpticalFlowPyrLK(
            gray,
            ref,
            end,
            p.copy(),
            flags=cv.OPTFLOW_USE_INITIAL_FLOW,
            winSize=(21, 21),
            maxLevel=2,
        )
        selected = (
            (status[:, 0] > 0)
            & (valid[:, 0] > 0)
            & (err[:, 0] < 15)
            & (np.linalg.norm(back - p, axis=2)[:, 0] < 1.6)
        )
        if foreground:
            from .anchors import unmasked

            selected &= unmasked(end[:, 0], blocked)
        if hasattr(foreground, "observe"):
            foreground.observe(p[selected, 0], end[selected, 0], i)
        try:
            candidate, info, points = fit(
                p[selected, 0], end[selected, 0], gray.shape, model
            )
            if np.linalg.norm(project(center, candidate) - project(center, H)) > 85:
                raise ValueError("jump")
        except ValueError:
            kp, d = sift.detectAndCompute(gray, 1 - blocked if foreground else None)
            if desc is None or d is None or len(d) < 2:
                raise ValueError(f"Lost wall at {i}") from None
            good = [
                m
                for m, n in matcher.knnMatch(desc, d, k=2)
                if m.distance < 0.72 * n.distance
            ]
            candidate, info, points = fit(
                np.float32([keys[m.queryIdx].pt for m in good]),
                np.float32([kp[m.trainIdx].pt for m in good]),
                gray.shape,
                model,
            )
            recovered.append(i)
        H = candidate
        transforms.append(H)
        quality.append(info)
        support.append(points)
    v.release()
    return np.array(transforms), np.array(quality), support, recovered
