"""Autonomous-only evidence. No coordinates from the director enter projection."""

from collections import Counter
import cv2 as cv
import numpy as np
from adfusion.geometry import fit, infer, lines_in
from adfusion.anchors import people
from adfusion.human import Hybrid
from .media import MODEL


def candidates(masks):
    # Spatial hints, not across-frame registration. Never use these boxes as poster corners.
    out = []
    for i, wall in enumerate(masks):
        h, w = wall.shape
        _, _, stats, _ = cv.connectedComponentsWithStats(wall.astype("uint8"))
        for x, y, r, t, area in sorted(stats[1:], key=lambda v: -v[-1])[:3]:
            if area < 0.03 * h * w:
                continue
            out.append(
                dict(
                    sample=i,
                    box=(np.array([x, y, x + r, y + t]) / [w, h, w, h])
                    .round(4)
                    .tolist(),
                    fraction=round(float(area / (w * h)), 4),
                )
            )
    return out


def context(frame, wall):
    depth, _ = infer(frame)
    h, w = wall.shape
    y, x = np.where(cv.erode(wall.astype("uint8"), None, iterations=5))
    if len(x) < 100:
        return dict(status="insufficient interior"), frame
    step = max(1, len(x) // 3000)
    x = x[::step]
    y = y[::step]
    fits = []
    for z in depth:
        scale = float(np.ptp(np.percentile(z, [2, 98])))
        if scale < 1e-6:
            continue
        coeff, mad = fit(
            np.c_[(x - w / 2) / max(h, w), (y - h / 2) / max(h, w), z[y, x] / scale]
        )
        fits.append(dict(slope=coeff[:2].round(4).tolist(), mad=round(mad, 5)))
    marked = frame.copy()
    canvas = cv.applyColorMap(
        cv.normalize(depth.mean(0), None, 0, 255, cv.NORM_MINMAX, cv.CV_8U).astype(
            "uint8"
        ),
        cv.COLORMAP_VIRIDIS,
    )
    cv.drawContours(
        canvas,
        cv.findContours(wall.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[
            0
        ],
        -1,
        (0, 230, 255),
        2,
    )
    count = [0, 0]
    near = cv.dilate(wall.astype("uint8"), None, iterations=6)
    for l in lines_in(frame):
        a, b = np.rint(l.reshape(2, 2)).astype(int)
        xx, yy = np.int32(np.linspace(a, b, 20)).T
        if near[yy.clip(0, h - 1), xx.clip(0, w - 1)].mean() < 0.75:
            continue
        angle = abs(np.degrees(np.arctan2(*(b - a)[::-1]))) % 90
        if min(angle, 90 - angle) > 2:
            continue
        count[int(abs(b[1] - a[1]) > abs(b[0] - a[0]))] += 1
        cv.line(marked, tuple(a), tuple(b), (0, 245, 255), 2)
    return dict(
        relative_depth=fits,
        nearby_horizontal_vertical=count,
        warning="Surface hypothesis only. Relative depth and apparent lines cannot prove physical identity.",
    ), np.hstack([marked, canvas])


def stationary_pair(prev, cur, q, r, mask, box):
    x, y, u, v = box
    pts = cv.goodFeaturesToTrack(prev, 150, 0.015, 12, mask=mask)
    row = dict(points=0 if pts is None else len(pts))
    if pts is None or len(pts) < 24:
        return None, dict(row, reason="fewer than 24 background features")
    moved, s, _ = cv.calcOpticalFlowPyrLK(prev, cur, pts, None)
    back, t, _ = cv.calcOpticalFlowPyrLK(cur, prev, moved, None)
    delta = (moved - pts).reshape(-1, 2)
    valid = (s * t).ravel().astype(bool) & (
        np.linalg.norm(back - pts, axis=2).ravel() < 0.7
    )
    stable = valid & (np.linalg.norm(delta, axis=1) < 0.45)
    row.update(stable=int(stable.sum()), roundtrip=int(valid.sum()))
    if stable.sum() < max(20, 0.7 * len(pts)):
        return None, dict(row, reason="insufficient stationary consensus")
    spread = cv.contourArea(cv.convexHull(pts[stable])) / ((u - x) * (v - y))
    row.update(spread=round(spread, 4))
    if spread < 0.18:
        return None, dict(row, reason="clustered background support")
    displacement = np.median(delta[stable], axis=0)
    row["source_px"] = round(float(np.linalg.norm(displacement)), 4)
    return float(np.linalg.norm(r - q - displacement, axis=1).mean()), row


class Baselines:
    """Direct source comparisons to rolling and persistent keyframes, never a chain."""

    def __init__(self, d):
        self.d = d
        self.step = max(2, round(0.25 * d.meta["fps"]))
        self.net = None
        self.refs = []
        self.mask = None
        self.next = 0
        self.rows = []
        self.skips = Counter()

    def update(self, i, src, gray, q, visible, local):
        if not visible:
            self.skips["occluded or outside view"] += 1
            return []
        if i < self.next:
            return []
        self.next = i + self.step
        x, y, u, v = self.d.box
        if self.net is None:
            self.net = Hybrid(MODEL)
        mask = np.zeros_like(gray)
        mask[y:v, x:u] = 1 - people(src[y:v, x:u], self.net)
        for l, t, r, b in getattr(self.d, "holes", []):
            mask[t:b, l:r] = 0
        cv.fillConvexPoly(mask, np.int32(q), 0)
        self.mask = mask
        key = (i, gray, q, mask)
        if not self.refs:
            self.refs = [key]
            return []
        accepted = []
        for idx, (j, g, p, prior) in enumerate(self.refs):
            # Full-baseline check once per second, rolling check every quarter second.
            if idx == 0 and len(self.refs) > 1 and (i - j) // self.step % 4:
                continue
            if i - j < self.step:
                continue
            support = mask & prior
            value, row = stationary_pair(g, gray, p, q, support, self.d.box)
            row.update(start=j, end=i, method="masked background")
            if value is None:
                self.skips[row["reason"]] += 1
                value = local(g, gray, p, q, support)
                if value is not None:
                    row.update(method="local homography")
                else:
                    self.skips["no distributed local plane"] += 1
            row["error_px"] = value
            self.rows.append(row)
            if value is not None:
                accepted.append(value)
        if accepted:
            self.refs = [self.refs[0], key]
        else:
            # Preserve first and last supported frames. Probe alternate starts separately.
            self.refs = [
                *self.refs[:2],
                *[k for k in self.refs[2:] if i - k[0] < self.step],
                key,
            ]
            self.next = i + max(1, self.step // 2)
        return accepted

    def summary(self):
        good = [r for r in self.rows if r["error_px"] is not None]
        return dict(
            interval_frames=self.step,
            attempted=len(self.rows),
            accepted=len(good),
            stationary=sum(r["method"] == "masked background" for r in good),
            longest_frames=max((r["end"] - r["start"] for r in good), default=0),
            max_error_px=max((r["error_px"] for r in good), default=None),
            missing=dict(self.skips),
        )


def plane_path(m, tracking):
    info = m.get("baselines", {})
    orientation = m["orientation"]
    if orientation == "Verified multi-view":
        return (
            "independently reconstructed 3D plane"
            if tracking
            else "3D plane, motion unverified"
        )
    if (
        orientation == "Low"
        and m.get("front_support", {}).get("supported")
        and tracking
        and info.get("stationary", 0) >= 3
        and info["longest_frames"] >= 3 * info["interval_frames"]
    ):
        return "stationary, independently bracketed frontal panel and paired depth"
    if orientation in ("Low", "unknown") or m["solver_consistency_px"] is None:
        return None
    if (
        info.get("stationary", 0) >= 3
        and info.get("longest_frames", 0) >= 3 * info["interval_frames"]
    ):
        return "stationary camera with solver-supported plane"
    if tracking and m["wall_pairs"] - m["stationary_pairs"] >= 3:
        return "moving view with local plane support"
    return None


def front_support(lines, q, mask):
    """Require parallel boundaries bracketing the proposed print on both axes."""
    h, w = mask.shape
    result = []
    near = cv.dilate(mask.astype("uint8"), None, iterations=5)
    for axis in [0, 1]:
        coords = []
        for l in lines:
            a, b = l.reshape(2, 2)
            delta = abs(b - a)
            if (
                delta[axis] < np.ptp(q[:, axis])
                or delta[1 - axis] > 0.017 * delta[axis]
            ):
                continue
            if not min(a[axis], b[axis]) <= q[:, axis].mean() <= max(a[axis], b[axis]):
                continue
            xx, yy = np.int32(np.linspace(a, b, 25)).T
            if near[yy.clip(0, h - 1), xx.clip(0, w - 1)].mean() < 0.85:
                continue
            coords.append((a[1 - axis] + b[1 - axis]) / 2)
        result.append(
            bool(
                coords
                and min(coords) < q[:, 1 - axis].min()
                and max(coords) > q[:, 1 - axis].max()
            )
        )
    return all(result)


def investigate_front(d):
    from .direction import frames, SOURCE
    from adfusion.surfaces import segment

    with np.load(d.dest / "motion.npz") as z:
        qs = z["quads"]
    ids = sorted({0, len(qs) // 2, len(qs) - 1})
    ims = frames(d.dest / SOURCE, ids)
    results = []
    for i, f, pred in zip(ids, ims, segment(ims)):
        wall = cv.resize(pred[1], f.shape[1::-1], interpolation=cv.INTER_NEAREST) == 0
        q = qs[i]
        roi = cv.fillConvexPoly(np.zeros_like(wall, np.uint8), np.int32(q), 1).astype(
            bool
        )
        supported = bool(
            roi.any()
            and wall[roi].mean() > 0.98
            and front_support(lines_in(f), q, wall)
        )
        row = dict(frame=i + d.span[0], bracketed=supported)
        if supported:
            # Only consider a connected segment containing the proposed print.
            _, labels = cv.connectedComponents(wall.astype("uint8"))
            x, y = np.int32(q.mean(0))
            if 0 <= x < f.shape[1] and 0 <= y < f.shape[0] and labels[y, x]:
                info, _ = context(f, labels == labels[y, x])
                fits = info.get("relative_depth", [])
                row.update(
                    fits=fits,
                    flat=len(fits) == 2
                    and all(
                        v["mad"] < 0.01 and np.linalg.norm(v["slope"]) < 0.04
                        for v in fits
                    ),
                )
        results.append(row)
    return dict(
        samples=results,
        supported=len(results) >= 3 and all(r.get("flat") for r in results),
    )
