"""Local decoded-video inspection. No provider access."""

import json, subprocess as sp
from fractions import Fraction
import cv2 as cv
import numpy as np
from .agent_cv import RESULT, MOVIES, FF, metadata, ToolError
from .physical_review import rectify


def timeline(d):
    a, b = d.span
    q = np.full((d.n, 4, 2), np.nan, np.float32)
    cov = np.zeros(d.n)
    with np.load(d.dest / "motion.npz") as z:
        q[a:b] = z["quads"]
        cov[a:b] = z["coverage"]
    folder = d.dest
    if d.extended == d.current:
        folder = folder / "world"
        info = json.loads((folder / "anchor.json").read_text())
        for i, _, _, quad in info["history"]:
            if info["states"][i] in ("TRACKED", "OCCLUDED"):
                q[i] = quad
                cov[i] = float(info["states"][i] == "OCCLUDED")
        a, b = 0, d.n
    q += np.float32(d.box[:2])
    return folder, a, b, q, cov


def interval(q, cov, rate):
    length = min(len(q), round(10 * Fraction(rate)))
    visible = np.isfinite(q[:, 0, 0])
    speed = np.nan_to_num(
        np.linalg.norm(np.diff(q, axis=0, prepend=q[:1]), axis=2).mean(1)
    )
    score = visible * (1 + np.minimum(speed / 12, 1) + np.minimum(cov * 3, 0.5))
    sums = np.r_[0.0, score.cumsum()]
    i = int(np.argmax(sums[length:] - sums[:-length]))
    return i, i + length


def wall_error(prev, cur, q, r):
    # Independently resample exterior pixels. Require distributed forward/backward support.
    mask = np.zeros_like(prev)
    cv.fillConvexPoly(mask, np.int32(q), 255)
    ring = cv.subtract(
        cv.dilate(mask, np.ones((101, 101), np.uint8)),
        cv.dilate(mask, np.ones((17, 17), np.uint8)),
    )
    pts = cv.goodFeaturesToTrack(prev, 64, 0.015, 7, mask=ring)
    if pts is None or len(pts) < 10:
        return None
    a, s, _ = cv.calcOpticalFlowPyrLK(prev, cur, pts, None)
    b, t, _ = cv.calcOpticalFlowPyrLK(cur, prev, a, None)
    ok = (s * t).ravel().astype(bool) & (np.linalg.norm(b - pts, axis=2).ravel() < 0.7)
    p = pts[ok]
    if len(p) < 10:
        return None
    # Reserve one in four correspondences for checking the local fit.
    if len(p) >= 16:
        test = np.arange(len(p)) % 4 == 0
        fit, _ = cv.findHomography(p[~test], a[ok][~test], cv.RANSAC, 1.5)
        if (
            fit is None
            or np.percentile(
                np.linalg.norm(
                    cv.perspectiveTransform(p[test], fit) - a[ok][test], axis=2
                ),
                85,
            )
            > 1.5
        ):
            return None
    H, m = cv.findHomography(p, a[ok], cv.RANSAC, 1.5)
    if H is None or m.sum() < max(9, 0.75 * len(p)):
        return None
    hull = cv.convexHull(p[m.ravel() > 0])
    if cv.pointPolygonTest(hull, tuple(map(float, q.mean(0))), False) < 0:
        return None
    predicted = cv.perspectiveTransform(q[None], H)[0]
    if not np.isfinite(predicted).all():
        return None
    return float(np.linalg.norm(predicted - r, axis=1).mean())


def projection_error(data):
    """Internal consistency only. Cannot establish real wall orientation by itself."""
    keys = (
        "focal_px",
        "principal_point",
        "vertical",
        "normal",
        "prior_quad",
        "aspect",
        "quad",
    )
    if not data.get("adjusted") or not all(k in data for k in keys):
        return None
    from adfusion.geometry import project_print

    f = data["focal_px"]
    cx, cy = data["principal_point"]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    expected = project_print(
        np.float32(data["prior_quad"]),
        data["aspect"],
        np.array(data["normal"]),
        np.array(data["vertical"]),
        K,
    )
    return round(float(np.linalg.norm(expected - data["quad"], axis=1).max()), 3)


def scan(d, path, start, end):
    folder, a, b, q, cov = timeline(d)
    x, y, r, t = d.box
    caps = [cv.VideoCapture(str(p)) for p in (d.src, path, folder / RESULT)]
    errors = []
    light = []
    events = []
    bad = []
    scores = {}
    drift = []
    ref = None
    geometry = d.dest / "geometry.json"
    consistency = (
        projection_error(json.loads(geometry.read_text()))
        if geometry.exists()
        else None
    )
    if consistency is not None and consistency > 1:
        bad.append(start)
    last = None
    try:
        caps[0].set(1, start)
        caps[2].set(1, max(0, start - a))
        for i in range(start, end):
            src, out = [c.read()[1] for c in caps[:2]]
            if src is None or out is None or out.shape != src.shape:
                raise ToolError("Incomplete proof or export.")
            if a <= i < b:
                patch = caps[2].read()[1]
                if patch is None:
                    raise ToolError("Draft frame missing.")
            active = np.isfinite(q[i]).all()
            if active != (last is not None):
                events.append(i)
            if not active:
                last = None
                if cv.absdiff(src, out).mean() > 6:
                    bad.append(i)
                continue
            if not cv.isContourConvex(q[i]) or cv.contourArea(q[i], oriented=True) <= 0:
                raise ToolError("Invalid projected winding.")
            crop = rectify(out, q[i])[10:-10, 8:-8]
            expected = rectify(patch, q[i] - np.float32([x, y]))[10:-10, 8:-8]
            if cv.absdiff(expected, crop).mean() > 7:
                bad.append(i)
            gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
            scores[i] = 0.0
            if cov[i] >= 0.005 or last is None:
                ref = None
            if last is not None and max(cov[i - 1 : i + 1]) < 0.005:
                e = wall_error(last[0], gray, q[i - 1], q[i])
                if e is not None:
                    errors.append(e)
                    scores[i] = e
                    if e > 4:
                        bad.append(i)
                if ref is None:
                    ref = (i - 1, last[0], q[i - 1])
                if i - ref[0] >= 12:
                    gap = wall_error(ref[1], gray, ref[2], q[i])
                    if gap is not None:
                        drift.append(gap)
                        scores[i] = max(scores[i], gap)
                        if gap > 4:
                            bad.append(i)
                    ref = (i, gray, q[i])
                change = float(cv.absdiff(last[1], crop).mean())
                light.append(change)
                scores[i] = max(scores[i], change / 6)
                if change > 25:
                    bad.append(i)
            last = gray, crop
    finally:
        for c in caps:
            c.release()
    if not scores:
        raise ToolError("No visible projected frames.")
    p = lambda v: round(float(np.percentile(v, 95)), 3) if v else None
    if (errors and p(errors) > 2) or (light and p(light) > 12):
        bad.append(max(scores, key=scores.get))
    return dict(
        interval=[start, end],
        projected_frames=len(scores),
        wall_pairs=len(errors),
        drift_12f_p95_px=p(drift),
        drift_samples=len(drift),
        solver_consistency_px=consistency,
        occluded_frames=int((cov[start:end] > 0.05).sum()),
        wall_error_p95_px=p(errors),
        clear_rgb_mae_p95=p(light),
        events=events[:10],
        peak_mask_frame=start + int(cov[start:end].argmax()),
        worst=max(scores, key=scores.get),
        failed_frames=sorted(set(bad))[:10],
        passed=not bad,
        orientation=d.stats.get("geometry", "unknown"),
        warning="Exterior flow is a local proxy. Missing support and fallback normals are unknown. Check grid, edges and returns.",
    )


def movie(d, path):
    folder, a, b, q, cov = timeline(d)
    start, end = interval(q, cov, d.meta["rate"])
    x, y = d.box[:2]
    graph = f"[1:v]tpad=start={a}:start_mode=clone[p];[0:v][p]overlay={x}:{y}:enable='between(n,{a},{b - 1})':repeatlast=0:eof_action=pass,trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS"
    sp.run(
        [
            FF,
            "-v",
            "error",
            "-y",
            "-i",
            d.src,
            "-i",
            folder / RESULT,
            "-filter_complex",
            graph,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "9",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            path,
        ],
        check=True,
        timeout=120,
    )
    m = metadata(path)
    if m["frames"] != end - start or any(
        m[k] != d.meta[k] for k in ("width", "height", "rate")
    ):
        raise ToolError("Proof timing mismatch.")
    return scan(d, path, start, end)


def sheets(d, path, m):
    folder, a, b, q, cov = timeline(d)
    s, e = m["interval"]
    boundaries = {j for i in m["events"][:3] for j in (i - 1, i) if s <= j < e}
    ids = sorted(
        set(map(int, np.linspace(s, e - 1, 5)))
        | {m["worst"], m["peak_mask_frame"]}
        | boundaries
    )
    seq = range(max(s, m["worst"] - 3), min(e, m["worst"] + 5))
    caps = [cv.VideoCapture(str(p)) for p in (d.src, path, folder / MOVIES[2])]
    pairs = []
    crops = []
    masks = []

    def tile(f, i):
        ratio = min(240 / f.shape[1], 144 / f.shape[0])
        img = np.zeros((144, 240, 3), np.uint8)
        v = cv.resize(f, None, fx=ratio, fy=ratio)
        img[: len(v), : v.shape[1]] = v
        return cv.putText(img, str(i), (4, 16), 0, 0.45, (0, 255, 255), 1)

    try:
        for i in sorted(set(ids) | set(seq)):
            for c, j in zip(caps, [i, i - s, max(0, i - a)]):
                c.set(1, j)
            src, out = [c.read()[1] for c in caps[:2]]
            if i in ids:
                pairs.append(np.hstack([tile(src, i), tile(out, i)]))
            if not np.isfinite(q[i]).all():
                continue
            if i in seq:
                crops.append(rectify(out, q[i]))
            if i in ids:
                masks.append(rectify(caps[2].read()[1], q[i] - np.float32(d.box[:2])))
    finally:
        for c in caps:
            c.release()
    pics = {"Original left / proof right, source indices": np.vstack(pairs[:6])}
    if pairs[6:]:
        pics["Additional samples"] = np.vstack(pairs[6:])
    if crops:
        pics["Consecutive projected crops"] = np.hstack(crops)
    if masks:
        pics["Foreground overlays"] = np.hstack(masks)
    for key in ["grid", "planes"]:
        if (d.dest / (key + ".jpg")).exists():
            pics[key] = cv.imread(str(d.dest / (key + ".jpg")))
    return pics


def comparison(d):
    sp.run(
        [
            FF,
            "-v",
            "error",
            "-y",
            "-i",
            d.src,
            "-i",
            d.root / RESULT,
            "-filter_complex",
            "[0:v][1:v]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-map",
            "0:a?",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "4",
            "-crf",
            "16",
            d.root / "comparison.mp4",
        ],
        check=True,
        timeout=150,
    )
