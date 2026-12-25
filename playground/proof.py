"""Local decoded-video inspection. No provider access."""

import json, subprocess as sp
from fractions import Fraction
import cv2 as cv
import numpy as np
from .agent_cv import RESULT, MOVIES, FF, metadata, ToolError
from .physical_review import rectify
from .surface_evidence import Baselines
from .quality import Critic, sequence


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


def interval(q, cov, rate, extra=0):
    length = min(len(q), round(10 * Fraction(rate)))
    visible = np.isfinite(q[:, 0, 0])
    speed = np.nan_to_num(
        np.linalg.norm(np.diff(q, axis=0, prepend=q[:1]), axis=2).mean(1)
    )
    score = visible * (1 + np.minimum(speed / 12, 1) + np.minimum(cov * 3, 0.5))
    width = np.linalg.norm(q[:, 1] - q[:, 0], axis=1)
    perspective = np.nan_to_num(abs(np.diff(width, prepend=width[0])))
    score += (
        np.minimum(perspective / 4, 1)
        + abs(np.diff(cov, prepend=cov[0])) * 3
        + np.diff(visible, prepend=visible[0]) * 2
        + extra * visible
    )
    sums = np.r_[0.0, score.cumsum()]
    i = int(np.argmax(sums[length:] - sums[:-length]))
    return i, i + length


def wall_error(prev, cur, q, r, support=None):
    # Independently resample exterior pixels. Require distributed forward/backward support.
    mask = np.zeros_like(prev)
    cv.fillConvexPoly(mask, np.int32(q), 255)
    ring = cv.subtract(
        cv.dilate(mask, np.ones((101, 101), np.uint8)),
        cv.dilate(mask, np.ones((17, 17), np.uint8)),
    )
    if support is not None:
        ring[support == 0] = 0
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


def stationary_error(prev, cur, q, r, box, support=None):
    # Only stationary evidence may use the wider camera instead of a local plane.
    x, y, u, v = box
    mask = np.zeros_like(prev)
    mask[y:v, x:u] = 255
    cv.fillConvexPoly(mask, np.int32(q), 0)
    if support is not None:
        mask[support == 0] = 0
    pts = cv.goodFeaturesToTrack(prev, 150, 0.015, 12, mask=mask)
    if pts is None or len(pts) < 24:
        return None
    moved, ok, _ = cv.calcOpticalFlowPyrLK(prev, cur, pts, None)
    delta = (moved - pts).reshape(-1, 2)
    stable = (np.linalg.norm(delta, axis=1) < 0.45) & ok.ravel().astype(bool)
    if stable.sum() < max(20, 0.7 * len(pts)) or cv.contourArea(
        cv.convexHull(pts[stable])
    ) < 0.18 * (u - x) * (v - y):
        return None
    return float(
        np.linalg.norm(r - q - np.median(delta[stable], axis=0), axis=1).mean()
    )


def scan(d, path, start, end):
    critic = Critic(d, start, end, path)
    stationary = 0
    folder, a, b, q, cov = timeline(d)
    x, y, r, t = d.box
    caps = [cv.VideoCapture(str(p)) for p in (d.src, path, folder / RESULT)]
    errors = []
    light = []
    events = []
    bad = []
    scores = {}
    drift = []
    baselines = Baselines(d)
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
            critic.frame(i, src, out, q[i], cov[i])
            active = np.isfinite(q[i]).all()
            gaps = baselines.update(
                i,
                src,
                cv.cvtColor(src, cv.COLOR_BGR2GRAY),
                q[i],
                active and cov[i] < 0.005,
                wall_error,
            )
            if gaps:
                drift.append(max(gaps))
                critic.rows[-1]["direct_drift"] = gaps
                if max(gaps) > 4:
                    critic.event("wall slip")
                    bad.append(i)
            if active != (last is not None):
                events.append(i)
            if not active:
                last = None
                if cv.absdiff(src, out).mean() > 6:
                    bad.append(i)
                    critic.event("export mismatch")
                continue
            if not cv.isContourConvex(q[i]) or cv.contourArea(q[i], oriented=True) <= 0:
                raise ToolError("Invalid projected winding.")
            crop = rectify(out, q[i])[10:-10, 8:-8]
            expected = rectify(patch, q[i] - np.float32([x, y]))[10:-10, 8:-8]
            if cv.absdiff(expected, crop).mean() > 7:
                bad.append(i)
                critic.event("export mismatch")
            gray = cv.cvtColor(src, cv.COLOR_BGR2GRAY)
            scores[i] = 0.0
            support = baselines.mask
            if last is not None and max(cov[i - 1 : i + 1]) < 0.005:
                e = wall_error(last[0], gray, q[i - 1], q[i], support)
                if e is None:
                    e = stationary_error(last[0], gray, q[i - 1], q[i], d.box, support)
                    stationary += int(e is not None)
                critic.rows[-1]["wall_error"] = e
                if e is not None:
                    errors.append(e)
                    scores[i] = e
                    if e > 2:
                        critic.event("wall slip")
                    if e > 4:
                        bad.append(i)
                change = float(cv.absdiff(last[1], crop).mean())
                if critic.rows[-1].get("source_change", 0) > 0:
                    change = min(change, critic.rows[-1]["tile"])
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
    return critic.finish(
        dict(
            stationary_pairs=stationary,
            interval=[start, end],
            projected_frames=len(scores),
            wall_pairs=len(errors),
            drift_p95_px=p(drift),
            baselines=baselines.summary(),
            baseline_rows=baselines.rows,
            drift_samples=len(drift),
            solver_consistency_px=consistency,
            front_support=d.stats.get("front_support", {}),
            occluded_frames=int((cov[start:end] > 0.05).sum()),
            wall_error_p95_px=p(errors),
            clear_rgb_mae_p95=p(light),
            events=events[:10],
            peak_mask_frame=start + int(cov[start:end].argmax()),
            worst=max(scores, key=scores.get),
            failed_frames=sorted(set(bad))[:10],
            orientation=d.stats.get("geometry", "unknown"),
            warning="Exterior flow is a local proxy. Missing support and fallback normals are unknown. Check grid, edges and returns.",
        ),
        q,
        folder,
        a,
    )


def movie(d, path):
    folder, a, b, q, cov = timeline(d)
    extra = np.zeros(d.n)
    with np.load(d.dest / "motion.npz") as z:
        extra[slice(*d.span)] = np.clip(np.nan_to_num(z["quality"][:, 2]), 0, 3)
    if (d.dest / "stability.npz").exists():
        with np.load(d.dest / "stability.npz") as z:
            extra[slice(*d.span)] += np.minimum(
                3, abs(np.diff(z["gain"], prepend=z["gain"][0])) * 30
            )
    start, end = interval(q, cov, d.meta["rate"], extra)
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
    m = scan(d, path, start, end)
    risk = (
        extra
        + np.abs(np.diff(cov, prepend=cov[0])) * 4
        + np.nan_to_num(
            np.linalg.norm(np.diff(q, axis=0, prepend=q[:1]), axis=2).mean(1)
        )
        / 8
    )
    risk += np.diff(np.isfinite(q[:, 0, 0]), prepend=False) * 2
    risk[start:end] = 0
    risk[~np.isfinite(q[:, 0, 0])] = 0
    if risk.max() > 0.5:
        i = int(risk.argmax())
        # Render a short diagnostic from the existing draft, never the full export.
        name = d.current + "-risk.jpg"
        sequence(d, folder / RESULT, folder, a, a, b, q, i, d.root / name)
        m["outside_risk"] = dict(frame=i, sheet=name)
    return m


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
    for ev in [*m.get("anomalies", [])[:2], m.get("outside_risk")]:
        if ev:
            if len(pics) >= 6:
                pics.pop("planes" if "planes" in pics else "Additional samples", None)
            if len(pics) < 6:
                pics["Source/edit/rectified/tracking/mask " + str(ev["frame"])] = (
                    cv.imread(str(d.root / ev["sheet"]))
                )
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
