"""Registered semantic wall evidence and geometry for the local playground."""

import json
import subprocess as sp
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sample(src, size, n):
    cap = cv.VideoCapture(str(src))
    ids = np.unique(np.linspace(0, n - 1, 7, dtype=int))
    frames = []
    try:
        for i in ids:
            cap.set(cv.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if not ok:
                raise ValueError("Cannot decode surface samples")
            frames.append(cv.resize(f, size, interpolation=cv.INTER_AREA))
    finally:
        cap.release()
    return ids, frames


def segment(frames):
    exe = ROOT / "models/runtime/Scripts/python.exe"
    if not exe.exists() or not (ROOT / "models/wall.onnx").exists():
        raise ValueError(
            "Install the local SegFormer wall model and CPU runtime first."
        )
    rgb = np.stack([cv.resize(f, (512, 512))[:, :, ::-1] for f in frames])
    raw = sp.check_output(
        [str(exe), str(Path(__file__).with_name("wall_inference.py"))],
        input=rgb.tobytes(),
        timeout=75,
    )
    return np.frombuffer(raw, np.float32).reshape(len(frames), 2, 128, 128)


def diagnostic(out, frame, mask, proposals, chosen, reasons, planes=0):
    overlay = np.where(
        mask[:, :, None], np.array([69, 196, 44]), np.array([47, 47, 227])
    ).astype("uint8")
    preview = cv.addWeighted(frame, 0.68, overlay, 0.32, 0)
    for q in proposals:
        cv.polylines(preview, [np.int32(q)], True, (0, 230, 255), 2, cv.LINE_AA)
    if chosen is not None:
        cv.polylines(preview, [np.int32(chosen)], True, (255, 93, 12), 4, cv.LINE_AA)
    cv.imwrite(str(out / "surface.png"), preview)
    record = {
        "planes": planes,
        "reasons": dict(reasons),
        "candidates": [q.tolist() for q in proposals],
        "selected": None if chosen is None else chosen.tolist(),
    }
    (out / "surface.json").write_text(json.dumps(record, indent=2))


def maps(info, matrices, size):
    ids, _frames, pred = info
    valid = []
    votes = []
    confidence = []
    for i, (prob, label) in zip(ids, pred, strict=True):

        def align(a, mode, i=i):
            return cv.warpPerspective(
                cv.resize(a, size, interpolation=mode),
                matrices[i],
                size,
                flags=mode | cv.WARP_INVERSE_MAP,
            )

        # Person (ADE20K class 12) is transient evidence, not a wall vote.
        valid.append(align(np.float32(label != 12), cv.INTER_NEAREST))
        votes.append(align(np.float32(label == 0), cv.INTER_NEAREST))
        confidence.append(align(prob * (label != 12), cv.INTER_LINEAR))
    seen = np.sum(valid, 0)
    conf = np.sum(confidence, 0) / np.maximum(seen, 1)
    # Require repeated wall evidence. Brief incursions do not erase a panel.
    stable = (
        (seen >= 0.57 * len(ids)) & (np.sum(votes, 0) >= 0.65 * seen) & (conf > 0.54)
    )
    return stable, conf


def split_planes(base, stable):
    h, w = stable.shape
    gray = cv.cvtColor(base, cv.COLOR_BGR2GRAY)
    # Preserve mild texture. Treat structural seams and high contrast objects as barriers.
    soft = cv.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv.Canny(soft, 22, 54)
    lines = cv.HoughLinesP(
        cv.Canny(soft, 9, 23),
        1,
        np.pi / 360,
        40,
        minLineLength=max(36, min(h, w) * 0.16),
        maxLineGap=9,
    )
    clear = np.uint8(stable)
    # A bright, enclosed light can otherwise be mistaken for painted plaster.
    local = cv.blur(gray, (max(15, w // 5), max(15, h // 4)))
    clear[gray.astype(float) - local > 82] = 0
    slopes = []
    for x, y, u, v in [] if lines is None else lines[:, 0]:
        if abs(u - x) > 0.12 * w or abs(v - y) > 0.2 * h:
            cv.line(clear, (x, y), (u, v), 0, 5)
            if abs(u - x) > 0 and abs(v - y) < abs(u - x) * 0.45:
                slopes.append(((x + u) / 2, (y + v) / 2, (v - y) / (u - x), abs(u - x)))
    clear[cv.dilate(edges, None, iterations=2) > 0] = 0
    clear = cv.morphologyEx(clear, cv.MORPH_OPEN, np.ones((7, 7), np.uint8))
    _, labels, stats, _ = cv.connectedComponentsWithStats(clear)
    return (clear > 0) & (stats[labels, 4] > max(1600, w * h * 0.005)), slopes


def oblique(q, lines, stable):
    """Fit a shared vanishing point from a long pair of wall trim edges.

    Keep the quad inside its validated rectangle. Reject ambiguous line pairs,
    including same-edge duplicates and lines far from the projected panel.
    """
    h, w = stable.shape
    cx, cy = q.mean(0)
    pairs = []
    for x, y, m, length in lines:
        if length < 0.23 * w or not 0.11 < abs(m) < 0.45 or abs(x - cx) > 0.6 * length:
            continue
        intercept = y + (cx - x) * m
        if not cy < intercept < cy + 0.62 * h:
            continue
        if not stable[int(np.clip(intercept - 0.1 * h, 0, h - 1)), int(cx)]:
            continue
        pairs.append((intercept, m))
    for y, m in sorted(pairs):
        for y2, m2 in sorted(pairs):
            if not 0.015 * h < y2 - y < 0.12 * h or not 0.008 < abs(m2 - m) < 0.07:
                continue
            dx = (y2 - y) / (m - m2)
            if dx * m >= 0 or not 0.65 * w < abs(dx) < 4 * w:
                continue
            vy = y + dx * m
            slope = (vy - cy) / dx
            if abs(slope) > 0.46:
                continue
            _width, height = np.ptp(q, axis=0)
            # Fit inside the validated hull, including the far and near edges.
            offsets = (q - q.mean(0)) * [0.84, 1]
            offsets[:, 1] = (
                offsets[:, 1] * (1 - offsets[:, 0] / dx) + slope * offsets[:, 0]
            )
            scale = min(1, height / (2 * np.max(np.abs(offsets[:, 1]))))
            return np.float32(offsets * scale + [cx, cy])
    return q


def visible(track, size):
    # Convex intersection gives actual visible area, including oblique clipping.
    w, h = size
    bounds = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    result = np.ones(len(track))
    for i in np.where(((track < 0) | (track > [w, h])).any((1, 2)))[0]:
        result[i] = cv.intersectConvexConvex(track[i], bounds)[0] / max(
            cv.contourArea(track[i]), 1
        )
    return np.clip(result, 0, 1)


def trajectory(q, matrices):
    pts = np.c_[q, np.ones(4)] @ matrices.transpose(0, 2, 1)
    return np.float32(pts[:, :, :2] / pts[:, :, 2:])


def discover(
    out,
    info,
    base,
    loss,
    matrices,
    quality,
    aspect,
    legacy=None,
    anchor_zone=None,
    *,
    window=None,
    compact=False,
):
    h, w = base.shape[:2]
    stable, conf = maps(info, matrices, (w, h))
    clear, lines = split_planes(base, stable)
    moving = not np.allclose(matrices, np.eye(3))
    if moving and anchor_zone is not None:
        clear &= anchor_zone
    clear &= loss < 0.4
    count, labels, stats, _ = cv.connectedComponentsWithStats(clear.astype("uint8"))
    reasons = Counter()
    candidates = []
    planes = 0
    reliability = float(np.median(quality[:, 1] / (1 + quality[:, 2])))
    brightness = cv.cvtColor(base, cv.COLOR_BGR2GRAY)
    for idx in range(1, count):
        x, y, width, height, area = map(int, stats[idx])
        if area < max(1500, 0.005 * w * h):
            continue
        planes += 1
        crop = np.s_[y : y + height, x : x + width]
        region = labels[crop] == idx
        dist = cv.distanceTransform(np.pad(np.uint8(region), 1), cv.DIST_L2, 3)[
            1:-1, 1:-1
        ]
        # Narrow vertical gaps between hanging fabrics need independent
        # architectural evidence. A broad clear plane can support itself.
        if dist.max() < 0.14 * min(w, h) and not lines:
            reasons["Narrow region without structural support"] += 1
            clear[crop][region] = False
            continue
        min_h = max(44, round(min(w, h) * 0.1), round(32 / aspect))
        max_h = min(height - 8, int((width - 8) / aspect), int(min(w, h) * 0.38))
        if max_h < min_h:
            reasons["Wall region too narrow for readable artwork"] += 1
            continue
        # Only infer slant from nearby, mutually consistent structural edges.
        slopes = [
            m
            for a, b, m, _ in lines
            if x - 0.1 * w < a < x + width + 0.1 * w
            and y - 0.12 * h < b < y + height + 0.12 * h
        ]
        slope = (
            float(np.median(slopes))
            if len(slopes) >= 2 and np.std(slopes) < 0.07
            else 0.0
        )

        def integral(a):
            return cv.integral(np.float32(a), sdepth=cv.CV_64F)

        valid, uncertain, occ, light = map(
            integral, (region, conf[crop], loss[crop], brightness[crop])
        )
        for ph in np.unique(np.linspace(min_h, max_h, 8, dtype=int)):
            pw = round(ph * aspect)
            dy = round(pw * slope)
            pwbox, phbox = pw + 8, ph + abs(dy) + 8
            if phbox > height or pwbox > width:
                reasons["Tilted print exceeds available wall area"] += 1
                continue
            step = max(4, ph // 9)
            yy, xx = np.mgrid[
                0 : height - phbox + 1 : step, 0 : width - pwbox + 1 : step
            ]
            if not xx.size:
                continue

            def mean(a, xx=xx, yy=yy, pwbox=pwbox, phbox=phbox):
                return (
                    a[yy + phbox, xx + pwbox]
                    - a[yy, xx + pwbox]
                    - a[yy + phbox, xx]
                    + a[yy, xx]
                ) / (pwbox * phbox)

            # No overlap with persistent obstacles, even for a large poster.
            valid_area = mean(valid) == 1
            reasons["Intersects an object, seam or uncertain wall boundary"] += int(
                (~valid_area).sum()
            )
            risk = mean(occ)
            sure = mean(uncertain)
            border = np.minimum.reduce(
                [xx + x + 4, yy + y + 4, w - xx - x - pwbox + 4, h - yy - y - phbox + 4]
            )
            framed = border >= min(w, h) * 0.04
            reasons["Too close to reference frame edge"] += int(
                (valid_area & ~framed).sum()
            )
            valid_area &= framed
            good = valid_area & (risk < 0.22) & (sure > 0.67)
            reasons["Insufficient wall confidence or prolonged obstruction"] += int(
                (valid_area & ~good).sum()
            )
            if window is not None:
                l, u, r, b = window
                inside = (
                    (xx + x >= l)
                    & (yy + y >= u)
                    & (xx + x + pwbox <= r)
                    & (yy + y + phbox <= b)
                )
                if compact and ph > max(min_h, round(0.22 * min(w, h))):
                    inside = np.zeros_like(good)
                reasons["Outside requested placement bounds or size"] += int(
                    (good & ~inside).sum()
                )
                good &= inside
            if not good.any():
                continue
            margin = dist[yy + phbox // 2, xx + pwbox // 2] / max(ph, pw)
            readability = np.minimum(mean(light) / 55, 1) * ph / min(w, h)
            score = (
                0.16 * np.minimum(border / (0.12 * min(w, h)), 1)
                + 1.7 * readability
                + 0.55 * sure
                + 0.18 * np.minimum(margin, 1)
                - 1.7 * risk
                + 0.15 * reliability * sure
            )
            for k in np.argsort(np.where(good, score, -1), axis=None)[-8:]:
                r, c = np.unravel_index(k, xx.shape)
                if not good[r, c]:
                    continue
                left = x + xx[r, c] + 4
                top = y + yy[r, c] + 4 - min(dy, 0)
                q = np.float32(
                    [
                        [left, top],
                        [left + pw, top + dy],
                        [left + pw, top + ph + dy],
                        [left, top + ph],
                    ]
                )
                candidates.append((float(score[r, c]), q, idx))
    # A previously valid placement stays preferred when the semantic check confirms it.
    if legacy is not None and window is None:
        q = legacy[0]
        inside = cv.fillConvexPoly(np.zeros_like(labels, np.uint8), np.int32(q), 1) > 0
        if (
            stable[inside].mean() > 0.97
            and clear[inside].mean() > 0.90
            and conf[inside].mean() > 0.64
            and (loss[inside] > 0.4).mean() < 0.01
        ):
            candidates.append((3.0, q, 0))
        else:
            reasons["Previous placement lacks repeated wall evidence"] += 1
    candidates.sort(key=lambda t: -t[0])
    best = None
    shown = []
    for score, q, idx in candidates:
        center = q.mean(0)
        if len(shown) < 7 and all(
            np.linalg.norm(center - a.mean(0)) > min(w, h) * 0.105 for a in shown
        ):
            shown.append(q)
        if best is not None and score < best[2]["score"] and len(shown) >= 5:
            break
        track = trajectory(q, matrices) if idx else legacy[1]
        views = visible(track, (w, h))
        if views.min() < 0.12 or views.mean() < 0.78:
            reasons["Too little of the print remains in frame"] += 1
            continue
        area = np.array([cv.contourArea(t) for t in track[:: max(1, len(track) // 25)]])
        if area.min() < 900 or area.max() > 2.5 * area.min():
            reasons["Unstable perspective or unreadable projected size"] += 1
            continue
        rank = (
            score
            - 1.5 * (1 - float(views.mean()))
            - (0.25 + 1 - reliability) * float(np.std(area) / area.mean())
        )
        if best is None or rank > best[2]["score"]:
            best = (
                q,
                track,
                {
                    "score": rank,
                    "count": len(candidates),
                    "plane": int(idx),
                    "tracking": reliability,
                    "visible": float(views.mean()),
                    "legacy": not idx,
                },
            )
    if not planes:
        reasons["No persistent wall plane with adequate area"] += 1
    if not best and not reasons.total():
        reasons["No readable rectangle within wall boundaries"] += 1
    diagnostic(
        out, info[1][0], clear, shown, best[0] if best else None, +reasons, planes
    )
    if best is None:
        raise ValueError("No safe placement. " + reasons.most_common(1)[0][0] + ".")
    return best, clear
