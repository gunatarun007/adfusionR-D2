"""Shot-local planar memory. No model-supplied points or unverified extrapolation."""

import json, hashlib
import cv2 as cv
import numpy as np
from adfusion.anchors import flow, people, unmasked, project
from adfusion.human import Hybrid
from adfusion.temporal import Print
from adfusion.motion import matte
from adfusion.render import encoder
from .media import MODEL, ALTO
from .agent_cv import SOURCE, RESULT, MOVIES, frames, read, crop_input, ToolError


def gray(f):
    return cv.cvtColor(f, cv.COLOR_BGR2GRAY)


def motion(src, box, n):
    x, y, r, t = box
    starts = np.unique(np.linspace(0, n - 2, 9, dtype=int))
    rows = []
    for i in starts:
        ids = [int(i), int(i + 1), min(n - 1, int(i) + max(2, n // 10))]
        g = [gray(f[y:t, x:r]) for f in frames(src, ids)]
        p = cv.goodFeaturesToTrack(g[0], 500, 0.01, 8)
        counts = []
        inliers = []
        for im in g[1:]:
            if p is None:
                counts.append(0)
                inliers.append(0)
                continue
            q, ok = flow(g[0], im, p[:, 0])
            counts.append(int(ok.sum()))
            mask = (
                cv.findHomography(p[ok, 0], q[ok], cv.RANSAC, 2)[1]
                if ok.sum() >= 12
                else None
            )
            inliers.append(int(mask.sum()) if mask is not None else 0)
        rows.append(
            [
                int(i),
                round(float(cv.Laplacian(g[0], cv.CV_32F).var()), 1),
                *counts,
                *inliers,
            ]
        )
    return dict(
        columns="frame, sharpness proxy, adjacent LK, distant LK, adjacent planar votes, distant planar votes",
        samples=rows,
        note="Unmasked motion probe only. Choose a stable seed interval then relocalize_wall. Low sharpness alone does not prove blur.",
    )


def readability(d):
    with np.load(d / "motion.npz") as z:
        i = int(np.argmin(z["coverage"]))
        q = z["quads"][i]
    im, edit = [frames(d / f, [i])[0] for f in (SOURCE, RESULT)]
    art = cv.imread(str(d / "art.png" if (d / "art.png").exists() else ALTO))
    w, h = np.maximum(2, np.rint(np.linalg.norm(q[[1, 3]] - q[0], axis=1)).astype(int))
    H = cv.getPerspectiveTransform(
        np.float32(q), np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    )
    raw = cv.resize(art, (w, h), interpolation=cv.INTER_AREA)
    wall, poster = [cv.warpPerspective(f, H, (w, h)) for f in (im, edit)]

    def stats(f):
        g = gray(f)
        a, b = np.percentile(g, [5, 95])
        return [round(float(g.mean()), 2), round(float(b - a), 2)]

    lab = lambda f: cv.cvtColor(f, cv.COLOR_BGR2LAB)[:, :, 1:].astype(float)
    return dict(
        frame=i,
        size_px=[int(w), int(h)],
        frame_percent=round(100 * cv.contourArea(q) / gray(im).size, 3),
        units="mean luma and P95-P5 contrast, 0-255. Visual proxy only, not OCR.",
        artwork=stats(raw),
        wall=stats(wall),
        poster=stats(poster),
        chroma_error=round(
            float(np.linalg.norm(lab(raw) - lab(poster), axis=2).mean()), 2
        ),
    ), {"Artwork / source / print": np.hstack([raw, wall, poster])}


def solve(a, b, q):
    if len(a) < 16 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return
    # Reject drift against points excluded from the fit before final refit.
    test = np.arange(len(a)) % 4 == 0
    T, _ = cv.findHomography(a[~test], b[~test], cv.RANSAC, 2)
    if (
        T is None
        or np.percentile(np.linalg.norm(project(a[test], T) - b[test], axis=1), 85)
        > 1.25
    ):
        return
    H, m = cv.findHomography(a, b, cv.RANSAC, 2)
    if H is None or not np.isfinite(H).all() or m.sum() < 14 or m.mean() < 0.65:
        return
    ok = m.ravel() > 0
    hull = cv.convexHull(a[ok])
    if any(cv.pointPolygonTest(hull, tuple(map(float, p)), False) < 0 for p in q):
        return
    err = float(np.percentile(np.linalg.norm(project(a[ok], H) - b[ok], axis=1), 85))
    depth = q @ H[2, :2] + H[2, 2]
    if np.min(depth) * np.max(depth) <= 0 or np.ptp(depth) > 0.35 * np.mean(abs(depth)):
        return
    out = project(q, H)
    if (
        err > 1.25
        or not cv.isContourConvex(out)
        or np.sign(cv.contourArea(out, True)) != np.sign(cv.contourArea(q, True))
    ):
        return
    if not 0.4 < cv.contourArea(out) / cv.contourArea(q) < 2.5:
        return
    return H, out, err, float(m.mean()), a[ok], b[ok]


def features(im, mask):
    keys, d = cv.SIFT_create(1800).detectAndCompute(gray(im), mask)
    return np.float32([k.pt for k in keys]).reshape(-1, 2), d


def match(ref, cur, q):
    p, d = ref
    b, e = cur
    if d is None or e is None or min(len(d), len(e)) < 16:
        return
    bf = cv.BFMatcher()
    back = {
        u.queryIdx: u.trainIdx
        for u, v in bf.knnMatch(e, d, k=2)
        if u.distance < 0.74 * v.distance
    }
    good = [
        u
        for u, v in bf.knnMatch(d, e, k=2)
        if u.distance < 0.74 * v.distance and back.get(u.trainIdx) == u.queryIdx
    ]
    if len(good) < 16:
        return
    return solve(p[[u.queryIdx for u in good]], b[[u.trainIdx for u in good]], q)


def seed(d, start):
    ref = frames(d / SOURCE, [0])[0]
    with np.load(d / "motion.npz") as z:
        q = z["quads"][0].copy()
    area = cv.resize(
        cv.imread(str(d / "anchor-wall.png"), 0),
        ref.shape[1::-1],
        interpolation=cv.INTER_NEAREST,
    )
    area[people(ref, Hybrid(MODEL)) > 0] = 0
    # Limit descriptors to the local plane, avoiding distant room features.
    area[
        np.linalg.norm(
            np.indices(area.shape)[::-1].transpose(1, 2, 0) - q.mean(0), axis=2
        )
        > 3 * np.ptp(q, axis=0).max()
    ] = 0
    p, desc = features(ref, cv.erode(area, None, iterations=3))
    if desc is None:
        desc = np.empty((0, 128), np.float32)
    np.savez_compressed(d / "landmarks.npz", points=p, descriptors=desc)
    g = read(d / "geometry.json")
    with np.load(d / "motion.npz") as z:
        states = ["OCCLUDED" if x > 0.05 else "TRACKED" for x in z["coverage"]]
        confidence = float(np.median(z["quality"][:, 1]))
    info = dict(
        id=hashlib.sha256(ref.tobytes() + area.tobytes()).hexdigest()[:12],
        plane=g["plane"],
        normal=g["normal"],
        reference=start,
        quad=q.tolist(),
        descriptors=len(p),
        keyframes=[start],
        attempts=0,
        recovered=[],
        confidence=confidence,
        states=states,
    )
    (d / "anchor.json").write_text(json.dumps(info))
    return summary(info)


def summary(info):
    return {
        **{
            k: info[k]
            for k in (
                "id",
                "plane",
                "reference",
                "descriptors",
                "confidence",
                "attempts",
            )
        },
        "keyframes": info["keyframes"][:12],
        "timeline": [
            [i, s]
            for i, s in enumerate(info["states"])
            if i == 0 or info["states"][i - 1] != s
        ][:24],
        "recovered": info["recovered"][:8],
        "states": {s: info["states"].count(s) for s in set(info["states"])},
    }


def extend(root, d, box, span, meta, notify):
    info = read(d / "anchor.json")
    q = np.float32(info["quad"])
    with np.load(d / "landmarks.npz") as z:
        ref = (z["points"], z["descriptors"])
    if not info["plane"] or solve(ref[0], ref[0], q) is None:
        raise ToolError(
            "Insufficient surrounding wall descriptors. Keep the verified seed only."
        )
    dst = d / "world"
    dst.mkdir()
    n = meta["frames"]
    crop_input(root, dst, box, (0, n), meta)
    src = dst / SOURCE
    first = frames(d / SOURCE, [0])[0]
    h, w = first.shape[:2]
    art = cv.imread(str(d / "art.png" if (d / "art.png").exists() else ALTO))
    hy = Hybrid(MODEL)

    def printer():
        return Print(
            art,
            np.array([q]),
            directed=True,
            lift=read(d / "direction.json").get("lift", False),
        )

    cap = cv.VideoCapture(str(src))
    clips = [cv.VideoCapture(str(d / f)) for f in MOVIES]
    writers = [encoder(dst / f, (w, h), meta["rate"], src, crf=9) for f in MOVIES]
    last_key = -1
    prev_quad = q
    last = None
    pending = False
    states = []
    history = []
    ink = None
    try:
        for i in range(n):
            if i % 10 == 0:
                notify(f"Checking physical anchor {i + 1}/{n}")
            ok, f = cap.read()
            if not ok:
                raise ToolError("Short camera stream")
            if span[0] <= i < span[1]:
                states.append(info["states"][i - span[0]])
                for c, wr in zip(clips, writers):
                    wr.stdin.write(c.read()[1].tobytes())
                last = None
                pending = False
                continue
            g = gray(f)
            blocked = people(f, hy)
            res = None
            if last is not None and not pending and i - last_key < 8:
                prev, a, b = last
                cur, valid = flow(prev, g, b)
                valid &= unmasked(cur, blocked)
                res = solve(a[valid], cur[valid], q)
            if res is None:
                info["attempts"] += 1
                res = match(ref, features(f, 1 - blocked), q)
                if res is not None:
                    last_key = i
                    info["keyframes"].append(i)
            if res is not None and last is not None:
                # Direct loop closure must agree with adjacent flow before redisplay.
                if last_key == i:
                    prev, a, b = last
                    cur, valid = flow(prev, g, b)
                    valid &= unmasked(cur, blocked)
                    bridge = solve(a[valid], cur[valid], q)
                    if (
                        bridge is None
                        or np.linalg.norm(res[1] - bridge[1], axis=1).max() > 2
                    ):
                        last = None
                        hy.previous = None
            out = f.copy()
            viz = f.copy()
            seg = f.copy()
            if res is None or (res[1] < 12).any() or (res[1] > [w - 13, h - 13]).any():
                state = "OUT_OF_VIEW"
                last = None
                pending = False
                ink = None
                hy.previous = None
            else:
                H, quad, error, confidence, a, b = res
                history.append([i, error, confidence, quad.tolist()])
                if last is None:
                    state = "RELOCALIZING"
                    pending = True
                else:
                    if pending:
                        info["recovered"].append(
                            dict(frame=i, error_px=round(error, 3))
                        )
                        pending = False
                        ink = printer()
                    x, y = np.int32(quad.min(0)) - 12
                    r, t = np.int32(quad.max(0)) + 13
                    patch = f[y:t, x:r]
                    base = cv.warpPerspective(
                        first,
                        np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]]) @ H,
                        (r - x, t - y),
                    )
                    velocity = (quad - prev_quad).mean(0)
                    composed, m, alpha = ink.render(
                        patch,
                        base,
                        quad - [np.float32(x), np.float32(y)],
                        velocity,
                        matte,
                        lambda wall, m: hy.apply(f, (x, y), quad, wall, m),
                    )
                    out[y:t, x:r] = composed
                    seg[y:t, x:r][m > 0.5] = (0, 0, 255)
                    state = (
                        "OCCLUDED"
                        if (alpha * m).sum() > 0.05 * alpha.sum()
                        else "TRACKED"
                    )
                last = (g, a, b)
                prev_quad = quad
                cv.polylines(viz, [np.int32(quad)], True, (0, 240, 180), 2)
            states.append(state)
            cv.putText(viz, state, (10, 32), 0, 0.7, (255, 255, 255), 2)
            for wr, img in zip(writers, [out, viz, seg]):
                wr.stdin.write(img.tobytes())
    finally:
        cap.release()
        for c in clips:
            c.release()
        for wr in writers:
            wr.stdin.close()
        codes = [wr.wait() for wr in writers]
    if any(codes):
        raise ToolError("Anchor export failed.")
    info.update(states=states, history=history)
    (dst / "anchor.json").write_text(json.dumps(info))
    return summary(info)
