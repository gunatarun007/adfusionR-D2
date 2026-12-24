"""Estimate wall directions in the reference image. All distances are relative."""

import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from .surfaces import ROOT, trajectory, visible


def infer(frame):
    h, w = frame.shape[:2]
    shape = np.maximum(8, np.rint(np.array([w, h]) * 37 / max(h, w))).astype(int) * 14
    im = cv.resize(frame, tuple(shape), interpolation=cv.INTER_AREA)[:, :, ::-1]
    args = [
        str(ROOT / "models/runtime/Scripts/python.exe"),
        str(Path(__file__).with_name("depth_inference.py")),
        *map(str, shape[::-1]),
    ]
    batch = np.stack([im, im[:, ::-1]]).tobytes()
    for option in ([], ["--cpu"]):
        try:
            out = sp.run(
                args + option, input=batch, capture_output=True, timeout=45, check=True
            )
            maps = np.frombuffer(out.stdout, np.float32).reshape(2, *shape[::-1])
            if not np.isfinite(maps).all():
                continue
            paired = np.stack(
                [cv.resize(x, (w, h)) for x in (maps[0], maps[1, :, ::-1])]
            )
            return paired, json.loads(out.stderr.splitlines()[-1])
        except (OSError, sp.SubprocessError, ValueError, IndexError):
            continue
    raise ValueError(
        "Local depth inference unavailable. Check the depth model and runtime."
    )


def unit(v):
    return v / max(1e-10, np.linalg.norm(v))


def fit(xyz):
    """IRLS fit of affine inverse depth in centred, image-width units."""
    A = np.c_[xyz[:, :2], np.ones(len(xyz))]
    z = xyz[:, 2]
    beta = np.linalg.lstsq(A, z, rcond=None)[0]
    for _ in range(6):
        error = z - A @ beta
        mad = max(1.4826 * np.median(abs(error)), 1e-5)
        weight = 1 / (1 + (error / (2.5 * mad)) ** 2)
        beta = np.linalg.lstsq(A * weight[:, None], z * weight, rcond=None)[0]
    return beta, float(np.median(abs(z - A @ beta)))


def corner_normals(left, right, focal):
    # A common unknown inverse-depth offset cancels via the orthogonal-room prior.
    # Multiplicative scale drops out when we normalize the plane normals.
    a, b = left[2], right[2]
    disc = (a - b) ** 2 - 4 * focal * focal * np.dot(left[:2], right[:2])
    if disc <= 0:
        return None
    offset = (np.sqrt(disc) - a - b) / 2
    if min(a, b) + offset <= 0:
        return None
    return np.array([unit(np.r_[focal * v[:2], v[2] + offset]) for v in (left, right)])


def lines_in(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    raw = cv.createLineSegmentDetector().detect(gray)[0]
    if raw is None:
        return np.empty((0, 4))
    edges = raw[:, 0].astype(float)
    return edges[
        np.linalg.norm(edges[:, 2:] - edges[:, :2], axis=1) > min(gray.shape) * 0.1
    ]


def vanishing(lines):
    if len(lines) < 2:
        return None
    a, b = lines[:, :2], lines[:, 2:]
    ab = b - a
    length = np.linalg.norm(ab, axis=1)
    normals = ab[:, ::-1] * [-1, 1] / length[:, None]
    c = (normals * a).sum(1)
    best = None
    for i, j in zip(*np.triu_indices(len(lines), 1), strict=True):
        m = normals[[i, j]]
        if abs(np.linalg.det(m)) < 0.008:
            continue
        p = np.linalg.solve(m, c[[i, j]])
        if np.linalg.norm(p) > 12:
            continue
        rays = p - (a + b) / 2
        dist = np.linalg.norm(rays, axis=1)
        err = abs(normals @ p - c) / np.maximum(0.001, dist)
        ok = (err < 0.009) & (dist > 0.25)
        if ok.sum() < 2:
            continue
        score = length[ok].sum()
        if best is None or score > best[0]:
            best = score, ok
    if best is None:
        return None
    ok = best[1]
    return np.linalg.lstsq(normals[ok], c[ok], rcond=None)[0]


def intrinsics(horizontal, vertical):
    # Centred principal point, zero skew, square pixels. Reject poorly
    # constrained / implausible estimates from nearly parallel image lines.
    if horizontal is not None and vertical is not None:
        f2 = -np.dot(horizontal, vertical)
        if 0.32 < f2 < 2.56:
            return float(np.sqrt(f2)), "orthogonal vanishing points"
    return 1.0, "uncalibrated focal prior"


def solve_corner(xyz, other, frame, mask, focal):
    h, w = mask.shape
    if len(xyz) < 100:
        return None
    # Compare a single plane with two sides of a crease. Confirm the crease
    # independently in the image and in a horizontally mirrored prediction.
    _one, err = fit(xyz)
    if err < 0.008:
        return None
    best = None
    for split in np.linspace(-0.34, 0.34, 35):
        side = xyz[:, 0] < split
        if min(side.mean(), 1 - side.mean()) < 0.12:
            continue
        a, e1 = fit(xyz[side])
        b, e2 = fit(xyz[~side])
        if not a[0] < 0 < b[0]:
            continue
        cross = (a[2] - b[2]) / (b[0] - a[0])
        if abs(cross - split) > 0.055:
            continue
        score = e1 * side.mean() + e2 * (1 - side.mean())
        if best is None or score < best[0]:
            best = score, a, b, cross, side
    if best is None or best[0] > 0.47 * err:
        return None
    score, a, b, cross, side = best
    mirrored = np.stack([fit(other[ix])[0] for ix in (side, ~side)])
    if not mirrored[0, 0] < 0 < mirrored[1, 0]:
        return None
    ratio = np.abs(mirrored[:, 0] / [a[0], b[0]])
    if max(ratio) / min(ratio) > 1.65:
        return None
    if max(abs(a[1] / a[0]), abs(b[1] / b[0])) > 0.48:
        return None
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY).astype(float)
    radius = max(2, round(0.005 * w))
    seam = []
    for x in range(round((0.5 + cross - 0.045) * w), round((0.5 + cross + 0.045) * w)):
        ok = mask[:, x - radius] & mask[:, x + radius]
        if ok.sum() < 0.085 * h:
            continue
        diff = np.median(gray[ok, x + radius] - gray[ok, x - radius])
        seam.append((abs(diff), x))
    if not seam or max(seam)[0] < 2.5:
        return None
    x0 = max(seam)[1]
    # Measure the crease independently of predicted vertical depth drift.
    rows = np.where(mask[:, x0 - radius] & mask[:, x0 + radius])[0]
    slab = gray[rows, x0 - radius : x0 + radius + 1]
    ridge = abs(np.diff(slab, axis=1))
    strong = ridge.max(1) > 1.5
    if strong.sum() < 0.06 * h:
        return None
    slope = cv.fitLine(
        np.float32(np.c_[ridge.argmax(1)[strong], rows[strong]]),
        cv.DIST_HUBER,
        0,
        0.01,
        0.01,
    ).ravel()
    lean = float(slope[0] / slope[1]) if abs(slope[1]) > 0.9 else 1.0
    if abs(lean) > 0.12:
        return None
    # Level-camera prior when a vertical VP is weak. Constrain both wall
    # normals to share the measured vertical rather than trusting scale drift.
    for v in (a, b):
        v[1] = -lean * v[0]
    normals = corner_normals(a, b, focal)
    if normals is None:
        return None
    if normals[:, 2].min() < 0.37:
        return None
    return x0, normals, float(1 - score / err)


def project_print(q, aspect, normal, vertical, K):
    """An actual rectangle in a plane through a unit-depth reference ray."""
    center = q.mean(0)
    origin = np.linalg.solve(K, np.r_[center, 1.0])
    right = unit(np.cross(vertical, normal))
    down = unit(np.cross(normal, right))
    if right[0] < 0:
        right = -right
        down = -down
    size = np.ptp(q, axis=0)
    lo, hi = 0.0, 2.0
    for _ in range(24):
        height = (lo + hi) / 2
        pts = origin + height * 0.5 * np.array(
            [
                -aspect * right - down,
                aspect * right - down,
                aspect * right + down,
                -aspect * right + down,
            ]
        )
        corners = pts @ K.T
        uv = corners[:, :2] / np.maximum(1e-6, corners[:, 2:])
        if corners[:, 2].min() > 0.15 and (np.abs(uv - center) <= size / 2).all():
            lo = height
            best = uv
        else:
            hi = height
    return np.float32(best)


def estimate(frame, depth, mask, q):
    h, w = mask.shape
    length = max(h, w)
    center = np.array([w / 2, h / 2])
    scale = np.ptp(np.percentile(depth, [2, 98], axis=(1, 2)), axis=0)
    norm = depth / np.maximum(scale[:, None, None], 1e-6)
    ys, xs = np.where(cv.erode(mask.astype("uint8"), None, iterations=4))
    step = max(1, len(xs) // 2400)
    xy = np.c_[xs[::step], ys[::step]]
    coords = (xy - center) / length
    cloud = [np.c_[coords, d[ys[::step], xs[::step]]] for d in norm]
    raw = lines_in(frame)
    lines = (raw - np.tile(center, 2)) / length
    delta = lines[:, 2:] - lines[:, :2]
    verticals = lines[np.abs(delta[:, 0]) < 0.16 * np.abs(delta[:, 1])]
    vp_v = vanishing(verticals) if len(verticals) >= 3 else None
    c = (q.mean(0) - center) / length
    horizontal = lines[
        (np.abs(delta[:, 0]) > 0.19)
        & (np.abs(delta[:, 1]) < 0.55 * np.abs(delta[:, 0]))
        & (np.abs(lines[:, 0] + delta[:, 0] / 2 - c[0]) < 0.65 * np.abs(delta[:, 0]))
    ]
    # Screen captions and floor edges can intersect each other inside the
    # visible scene. Favor long trim on the wall side of the boundary.
    vp = vanishing(horizontal)
    if len(horizontal) >= 2:
        mids = np.int32(
            np.rint((horizontal[:, :2] + horizontal[:, 2:]) * length / 2 + center)
        )
        distance = cv.distanceTransform(np.uint8(~mask), cv.DIST_L2, 3)
        nearby = (
            distance[np.clip(mids[:, 1], 0, h - 1), np.clip(mids[:, 0], 0, w - 1)]
            < 0.095 * h
        )
        wall_vp = vanishing(horizontal[nearby])
        if wall_vp is not None and 0.45 < abs(wall_vp[0]) < 5:
            vp = wall_vp
    focal, source = intrinsics(vp, vp_v)
    K = np.array([[focal * length, 0, w / 2], [0, focal * length, h / 2], [0, 0, 1.0]])
    data = {
        "focal_px": float(K[0, 0]),
        "intrinsics": source,
        "principal_point": center.tolist(),
        "vp": None if vp is None else (vp * length + center).tolist(),
        "vertical_vp": None if vp_v is None else (vp_v * length + center).tolist(),
    }
    # Fit connected wall patches for inspection. Tiny fragments cannot
    # independently constrain a normal.
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    selected = int(labels[tuple(np.int32(q.mean(0))[::-1])])
    pair = solve_corner(*cloud, frame, mask, focal) if w >= h else None
    data["regions"] = []
    for i in np.argsort(-stats[1:, 4])[:12] + 1:
        ix = labels[xy[:, 1], xy[:, 0]] == i
        if ix.sum() < 35:
            continue
        plane, residual = fit(cloud[0][ix])
        data["regions"].append(
            {
                "id": int(i),
                "support": int(ix.sum()),
                "inverse_plane": plane.tolist(),
                "mad": residual,
            }
        )
    if pair is not None:
        split, normals, gain = pair
        labels = np.where(mask, 1 + (np.arange(w) >= split), 0).astype("int32")
        data["regions"] = []
        for side, ix in enumerate((xy[:, 0] < split, xy[:, 0] >= split)):
            plane, residual = fit(cloud[0][ix])
            data["regions"].append(
                {
                    "id": side + 1,
                    "support": int(ix.sum()),
                    "inverse_plane": plane.tolist(),
                    "mad": residual,
                    "normal": normals[side].tolist(),
                }
            )
        selected = int(q[:, 0].mean() >= split)
        normal = normals[selected]
        vertical = unit(np.cross(normals[0], normals[1]))
        if vertical[1] < 0:
            vertical = -vertical
        if q[:, 0].min() < split < q[:, 0].max():
            raise ValueError("The print would cross a detected corner.")
        data.update(
            method="Corner supported by depth and a vertical seam",
            confidence="Moderate",
            seam_x=int(split),
            fit_gain=gain,
            normals=normals.tolist(),
            plane=selected + 1,
        )
        return K, normal, vertical, labels, data
    normal = np.array([0.0, 0.0, 1.0])
    vertical = np.array([0.0, 1.0, 0.0])
    data.update(
        method="Insufficient evidence for a tilt", confidence="Low", plane=selected
    )
    if len(xy) >= 60:
        inside = labels[xy[:, 1], xy[:, 0]] == selected
        if inside.sum() >= 50 and selected:
            fits = [fit(points[inside]) for points in cloud]
            beta, err = fits[0]
            data.update(relative_gradient=beta[:2].tolist(), residual=err)
            if (
                vp is not None
                and abs(vp[0]) > 0.45
                and abs(vp[0]) < 5
                and np.sign(beta[0]) == np.sign(fits[1][0][0]) == -np.sign(vp[0])
                and abs(beta[0]) > max(0.17, 5 * err)
            ):
                tangent = unit(np.r_[vp, focal])
                if vp_v is not None and source.startswith("orthogonal"):
                    vertical = unit(np.r_[vp_v, focal])
                    if vertical[1] < 0:
                        vertical = -vertical
                else:
                    vertical = unit(np.array([0.0, 1.0, -vp[1] / focal]))
                normal = unit(np.cross(tangent, vertical))
                if normal[2] < 0:
                    normal = -normal
                data.update(
                    method="Vanishing lines corroborated by depth",
                    confidence="Moderate"
                    if source.startswith("uncalibrated")
                    else "High",
                )
    data.update(normals=[normal.tolist()])
    for region in data["regions"]:
        if region["id"] == selected:
            region["normal"] = normal.tolist()
    return K, normal, vertical, labels, data


def diagnostics(folder, frame, depth, labels, data, q, K, N, V, aspect):
    h, w = frame.shape[:2]
    lo, hi = np.percentile(depth, [2, 98])
    depth_image = cv.applyColorMap(
        np.uint8(np.clip((depth - lo) * 255 / max(hi - lo, 0.0001), 0, 255)),
        cv.COLORMAP_TURBO,
    )
    planes = (frame * 0.55).astype("uint8")
    orientation = planes.copy()
    colors = [(79, 190, 245), (180, 200, 50), (206, 126, 220), (205, 135, 70)]
    for i, region in enumerate(data["regions"]):
        mask = labels == region["id"]
        planes[mask] = 0.45 * frame[mask] + 0.55 * np.array(colors[i % 4])
        y, x = np.where(mask)
        if not len(y):
            continue
        j = np.argmin((y - y.mean()) ** 2 + (x - x.mean()) ** 2)
        start = (int(x[j]), int(y[j]))
        cv.putText(
            planes,
            "P" + str(region["id"]),
            start,
            0,
            0.66,
            (250, 250, 250),
            2,
            cv.LINE_AA,
        )
        if "normal" in region:
            normal = np.array(region["normal"])
            end = tuple(np.int32(start - normal[:2] * min(w, h) * 0.19))
            cv.circle(orientation, start, 6, (255, 230, 100), -1)
            cv.arrowedLine(
                orientation, start, end, (80, 235, 255), 3, cv.LINE_AA, tipLength=0.25
            )
    grid = frame.copy()
    warp = cv.getPerspectiveTransform(
        np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(q)
    )
    plane = labels == data["plane"]
    for i in range(-24, 30):
        t = i / 5
        for p in ([[t, -3], [t, 4]], [[-3, t], [4, t]]):
            pts = cv.perspectiveTransform(np.float32([p]), warp)[0]
            cv.line(
                grid,
                *np.int32(np.clip(pts, -50000, 50000)),
                (30, 215, 255),
                1,
                cv.LINE_AA,
            )
    grid[~plane] = frame[~plane]
    quad = frame.copy()
    for im in (quad, grid):
        cv.polylines(im, [np.int32(q)], True, (255, 154, 35), 2, cv.LINE_AA)
    for i, corner in enumerate(q):
        cv.circle(quad, tuple(np.int32(corner)), 5, (30, 230, 255), -1)
        cv.putText(
            quad,
            str(i + 1),
            tuple(np.int32(corner + [6, -5])),
            0,
            0.55,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )
    for name, im in [
        ("depth", depth_image),
        ("planes", planes),
        ("orientation", orientation),
        ("grid", grid),
        ("quad", quad),
    ]:
        cv.imwrite(str(folder / (name + ".jpg")), im, [cv.IMWRITE_JPEG_QUALITY, 94])
    data["quad"] = q.tolist()
    data["aspect"] = aspect
    (folder / "geometry.json").write_text(json.dumps(data, indent=2))


def apply_geometry(out, frame, mask, q, track, aspect, matrices, *, active=None):
    if active is None:
        depth, runtime = infer(frame)
        K, N, V, labels, data = estimate(frame, depth, mask, q)
    else:
        from .directed_plane import directed

        depth, runtime, K, N, V, labels, data = directed(frame, mask, q, active)
    if active is not None:
        cv.imwrite(
            str(out / "anchor-wall.png"), np.uint8(labels == data["plane"]) * 255
        )
    data.update(runtime=runtime, normal=N.tolist(), prior_quad=q.tolist())
    h, w = mask.shape
    proposal = project_print(q, aspect, N, V, K)
    spread = []
    for factor in (0.78, 1.28):
        alt = K.copy()
        alt[0, 0] *= factor
        alt[1, 1] *= factor
        spread.append(
            float(
                np.max(
                    np.linalg.norm(
                        project_print(q, aspect, N, V, alt) - proposal, axis=1
                    )
                )
            )
        )
    data["focal_sensitivity_px"] = max(spread)
    accepted = data["confidence"] != "Low"
    if accepted:
        new = trajectory(proposal, matrices)
        views = visible(new, (w, h))
        if (
            max(spread) > 0.16 * np.ptp(q[:, 1])
            or views.min() < 0.12
            or views.mean() < 0.78
            or cv.contourArea(proposal) < 0.46 * cv.contourArea(q)
        ):
            accepted = False
            data.update(
                confidence="Low",
                method="Projection too sensitive or excessively foreshortened",
            )
        else:
            q, track = proposal, new
    data["adjusted"] = accepted
    diagnostics(out, frame, depth[0], labels, data, q, K, N, V, aspect)
    return q, track, data
