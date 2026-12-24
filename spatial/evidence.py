"""Validate wall space with actual map observations outside the prospective print."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pycolmap as pc
from poses import pose, project
from walls import fit, runs


def enclosure(P, W, n):
    # Dimensionless local coordinates, measured in print heights.
    o = W.mean(0)
    h = np.linalg.norm(W[3] - W[0])
    B = np.stack([W[1] - W[0], W[3] - W[0]])
    B /= np.linalg.norm(B, axis=1)[:, None]
    corners = (W - o) @ B.T / h
    xy = (P - o) @ B.T / h
    outer = (abs(xy) > abs(corners).max(0)).any(1)
    ids = np.flatnonzero(outer & (np.linalg.norm(xy, axis=1) < 3))
    if len(ids) < 20:
        return None
    hull = cv.convexHull(xy[ids].astype("f"))
    if min(cv.pointPolygonTest(hull, tuple(x), True) for x in corners) < 0:
        return None
    local = P[ids]
    # Reject extrapolation, line-like support and disagreement with the global plane.
    center = local.mean(0)
    _, s, V = np.linalg.svd(local - center, full_matrices=False)
    if s[1] < h or abs(V[-1] @ n) < np.cos(np.deg2rad(5)):
        return None
    if max(abs((W - center) @ V[-1])) > 0.06 * h:
        return None
    return ids


def projection(W, T, K):
    Y = W @ T[:, :, :3].transpose(0, 2, 1) + T[:, None, :, 3]
    z = Y[:, :, 2]
    xy = Y @ K.T
    return xy[:, :, :2] / z[:, :, None], z


class Scene:
    def __init__(self, root):
        self.root = root
        d = np.load(root / "poses.npz")
        self.T, self.K, self.D, self.X, self.stats = [
            d[k] for k in ["T", "K", "D", "X", "stats"]
        ]
        assert np.all(self.D == 0), "Only calibrated pinhole maps supported"
        T = self.T
        self.C = -np.einsum("nji,nj->ni", T[:, :, :3], T[:, :, 3])
        self.valid = (
            np.isfinite(T).all((1, 2))
            & (self.stats[:, 0] >= 20)
            & (self.stats[:, 1] <= 1.25)
            & (self.stats[:, 2] <= 1)
        )
        self.up = T[self.valid, 1, :3].mean(0)
        self.up /= np.linalg.norm(self.up)
        self.scale = np.median(
            [np.min(np.linalg.norm(self.C[self.valid] - x, axis=1)) for x in self.X]
        )
        m = max(
            (pc.Reconstruction(d) for d in (root / "maps").iterdir() if d.is_dir()),
            key=lambda m: m.num_reg_images(),
        )
        self.frames = {}
        self.obs = {}
        self.labels = {}
        self.ba = {}
        cloud = {
            i: v.xyz
            for i, v in m.points3D.items()
            if v.track.length() >= 4 and v.error < 1
        }
        for im in m.images.values():
            i = int(Path(im.name).stem)
            if not self.valid[i]:
                continue
            self.ba[i] = im.cam_from_world().matrix()
            pts = [a for a in im.points2D if a.point3D_id in cloud]
            if not pts:
                continue
            a = np.array([p.xy for p in pts], dtype="f") - 0.5
            X = np.array([cloud[p.point3D_id] for p in pts])
            self.obs[i] = X, a
            g = cv.imread(str(root / "frames" / im.name), 0)
            self.frames[i] = cv.Canny(cv.GaussianBlur(g, (7, 7), 1.6), 35, 80)
            mask = root / "frames" / im.name.replace(".png", ".mask.jpg")
            if mask.exists():
                self.labels[i] = cv.resize(cv.imread(str(mask), 0), (960, 540)) > 200
        self.art = cv.imread(
            str(
                root.parent / "art.png"
                if (root.parent / "art.png").exists()
                else "alto.png"
            )
        )
        self.ratio = self.art.shape[1] / self.art.shape[0]
        self.minimum = round(
            cv.VideoCapture(str(root.parent / "motion_original.mp4")).get(5)
        )
        self.independent = {}

    def planes(self):
        X = self.X
        votes = np.zeros((2, len(X)))
        for i, mask in self.labels.items():
            x, y = np.rint(project(X, self.T[i], self.K, self.D)).astype(int).T
            ok = (
                ((X - self.C[i]) @ self.T[i, 2, :3] > 0)
                & (x >= 0)
                & (x < 960)
                & (y >= 0)
                & (y < 540)
            )
            votes[0, ok] += 1
            votes[1, ok] += mask[y[ok], x[ok]]
        keep = (votes[0] >= 2) & (votes[1] >= votes[0] * 0.6)
        for idx, (o, n, P) in enumerate(fit(X[keep], self.up, self.scale * 0.035)):
            if np.median((self.C[self.valid] - o) @ n) < 0:
                n = -n
            yield idx, o, n, P

    def spans(self, W, n):
        Q, z = projection(W, self.T, self.K)
        size = np.ptp(Q, axis=1)
        good = (
            self.valid & (z.min(1) > self.scale * 0.15) & ((self.C - W.mean(0)) @ n > 0)
        )
        readable = (size[:, 0] >= 30) & (size[:, 1] >= 60)
        full = (Q.min((1, 2)) >= 0) & (Q.max(1) <= [959, 539]).all(1)
        for seq in runs(good & full & readable):
            if len(seq) >= self.minimum:
                yield seq, Q

    def verify(self, idx, W, n, P, seq, Q):
        ids = enclosure(P, W, n)
        if ids is None:
            return "no surrounding local hull"
        labels = 0
        err = []
        observed = set()
        views = 0
        tests = []
        for i in seq:
            if i not in self.obs:
                continue
            q = Q[i].astype("f")
            x, y, w, h = cv.boundingRect(q)
            mask = cv.fillConvexPoly(np.zeros((h, w), "uint8"), np.int32(q - [x, y]), 1)
            if i in self.labels:
                labels += 1
                if self.labels[i][y : y + h, x : x + w][mask > 0].mean() < 0.992:
                    return "semantic boundary"
            edge = self.frames[i][y : y + h, x : x + w] & mask
            if cv.connectedComponentsWithStats(edge)[2][1:, 4].max(
                initial=0
            ) > 0.2 * min(w, h):
                return "structural boundary"
            X, a = self.obs[i]
            # The alternative camera solution uses no points in the target plane slab.
            delta = abs((X - W.mean(0)) @ n)
            on = delta < self.scale * 0.035
            near = on & (
                np.linalg.norm(X - W.mean(0), axis=1) < 3 * np.linalg.norm(W[3] - W[0])
            )
            outside = np.array([cv.pointPolygonTest(q, tuple(v), False) < 0 for v in a])
            if np.any((~outside) & (delta > self.scale * 0.035)):
                return "inconsistent wall depth"
            support = near & outside
            if support.any():
                e = np.linalg.norm(
                    project(X[support], self.T[i], self.K, self.D) - a[support], axis=1
                )
                err.extend(e.tolist())
                views += 1
                observed.update(map(tuple, X[support]))
            key = idx, i
            if key not in self.independent:
                self.independent[key] = pose(X[~on], a[~on], self.K, self.D)
            independent = self.independent[key]
            if independent:
                tests.append(
                    float(
                        np.linalg.norm(
                            project(W, independent[0], self.K, self.D) - q, axis=1
                        ).max()
                    )
                )
            if (
                np.linalg.norm(project(W, self.ba[i], self.K, self.D) - q, axis=1).max()
                > 2
            ):
                return "bundle disagreement"
        if labels < 2:
            return "insufficient semantic views"
        if len(tests) < 2 or max(tests) > 2:
            return "independent camera disagreement"
        if views < 3 or len(observed) < 6:
            return "sparse surrounding observations"
        if np.percentile(err, 85) > 1.25 or np.mean(np.square(err)) > 1:
            return "exterior reprojection"
        # Only count real map observations in the same local plane, never inferred projections.
        observed_xyz = np.array(sorted(observed))
        if enclosure(observed_xyz, W, n) is None:
            return "unobserved perimeter"
        return {
            "local": len(ids),
            "views": views,
            "observed": len(observed),
            "p85": float(np.percentile(err, 85)),
            "pose_checks": len(tests),
            "pose_delta": max(tests),
        }

    def search(self):
        from collections import Counter

        output = []
        counts = Counter()
        for idx, o, n, P in self.planes():
            u = np.cross(n, self.up)
            u /= np.linalg.norm(u)
            v = np.cross(u, n)
            B = np.stack([u, v])
            xy = (P - o) @ B.T
            proposals = []
            if len(P) < 20:
                continue
            # Sample the plane rather than forcing poster centers onto texture.
            for h in self.scale * np.array([0.6, 0.4, 0.28]):
                corners = (
                    np.array(
                        [
                            [-self.ratio, -1],
                            [self.ratio, -1],
                            [self.ratio, 1],
                            [-self.ratio, 1],
                        ]
                    )
                    * h
                    / 2
                )
                centers = np.unique(np.round(xy / (h * 0.5)), axis=0)
                cells = np.unique(
                    (centers[:, None] + np.mgrid[-2:3, -2:3].reshape(2, -1).T).reshape(
                        -1, 2
                    ),
                    axis=0,
                )
                for cell in cells:
                    W = o + (cell * h * 0.5 + corners) @ B
                    if enclosure(P, W, n) is None:
                        continue
                    for seq, Q in self.spans(W, n):
                        result = self.verify(idx, W, n, P, seq, Q)
                        if isinstance(result, str):
                            counts[result] += 1
                            continue
                        score = len(seq)
                        if score >= self.minimum:
                            best = (
                                score,
                                {
                                    "plane": idx,
                                    "world": W.tolist(),
                                    "normal": n.tolist(),
                                    "start": seq[0],
                                    "end": seq[-1] + 1,
                                    "support": len(P),
                                    "evidence": result,
                                },
                            )
                            proposals.append(best)
            # Retain alternatives until per-frame validation has run.
            output.extend(
                candidate
                for _, candidate in sorted(proposals, key=lambda item: -item[0])[:5]
            )
        print(counts)
        return sorted(output, key=lambda c: c["start"] - c["end"])

    def crosscheck(self, W, n, seq, Q):
        cap = cv.VideoCapture(str(self.root.parent / "motion_original.mp4"))
        cap.set(1, seq[0])
        checks = []
        cache = {}
        try:
            for i in seq:
                ok, im = cap.read()
                if not ok:
                    raise ValueError("Incomplete clip")
                g = cv.cvtColor(
                    cv.resize(im, (960, 540), interpolation=cv.INTER_AREA),
                    cv.COLOR_BGR2GRAY,
                )
                pooled = {}

                def record(sol):
                    delta = np.linalg.norm(
                        project(W, sol[0], self.K, self.D) - Q[i], axis=1
                    ).max()
                    checks.append(
                        [
                            i,
                            delta,
                            *sol[1],
                            sol[1][0] / np.count_nonzero(np.arange(len(Xfit)) % 4 != 0),
                        ]
                    )

                for j in sorted(self.obs, key=lambda j: (abs(i - j), j))[:5]:
                    if abs(j - i) > 12:
                        break
                    X, a = self.obs[j]
                    outside = abs((X - W.mean(0)) @ n) > self.scale * 0.035
                    a = a[outside]
                    X = X[outside]
                    if len(a) < 32:
                        continue
                    if j not in cache:
                        cache[j] = cv.imread(
                            str(self.root / "frames" / f"{j:06d}.png"), 0
                        )
                    b, ok, e = cv.calcOpticalFlowPyrLK(cache[j], g, a, None)
                    back, rev, _ = cv.calcOpticalFlowPyrLK(g, cache[j], b, None)
                    keep = (
                        (ok[:, 0] > 0)
                        & (rev[:, 0] > 0)
                        & (e[:, 0] < 13)
                        & (np.linalg.norm(a - back, axis=1) < 0.8)
                    )
                    Xfit = X[keep]
                    for x, y in zip(Xfit, b[keep], strict=True):
                        pooled.setdefault(tuple(x), []).append(y)
                    sol = pose(Xfit, b[keep], self.K, self.D)
                    if sol:
                        record(sol)
                        break
                if not checks or checks[-1][0] != i:
                    # If no individual reference solves, require independent agreement
                    # between observations from multiple keyframes for each landmark.
                    agreed = []
                    for point, views in sorted(pooled.items()):
                        if len(views) < 2:
                            continue
                        center = np.median(views, axis=0)
                        if np.linalg.norm(views - center, axis=1).max() < 0.8:
                            agreed.append((point, center))
                    if len(agreed) >= 32:
                        Xfit, pixels = map(np.asarray, zip(*agreed))
                        sol = pose(Xfit, pixels, self.K, self.D)
                        if sol:
                            record(sol)
        finally:
            cap.release()
        return np.array(checks)

    def export(self, c, path):
        idx, _o, n, P = next(p for p in self.planes() if p[0] == c["plane"])
        W = np.array(c["world"])
        seq = list(range(c["start"], c["end"]))
        Q, _ = projection(W, self.T, self.K)
        checks = self.crosscheck(W, n, seq, Q)
        if not len(checks):
            return False
        usable = set(checks[checks[:, 1] <= 2, 0])
        indexes = max(runs([i in usable for i in seq]), key=len, default=[])
        if len(indexes) < self.minimum:
            print(
                "No continuous verified pose interval",
                len(indexes),
                "required",
                self.minimum,
            )
            return False
        seq = [seq[k] for k in indexes]
        checks = checks[np.isin(checks[:, 0], seq)]
        evidence = self.verify(idx, W, n, P, seq, Q)
        if isinstance(evidence, str):
            return False
        evidence.update(
            verified_poses=len(seq), max_corner_disagreement=float(checks[:, 1].max())
        )
        c.update(start=seq[0], end=seq[-1] + 1, evidence=evidence)
        points = P[enclosure(P, W, n)]
        obs = []
        for i in seq:
            if i not in self.obs:
                continue
            X, a = self.obs[i]
            for x, p in zip(X, a):
                if (
                    np.linalg.norm(points - x, axis=1).min() < 1e-7
                    and cv.pointPolygonTest(Q[i].astype("f"), tuple(p), False) < 0
                ):
                    obs.append([i, *x, *p])
        obs = np.array(obs)
        for i in np.unique(obs[:, 0]).astype(int):
            local = obs[obs[:, 0] == i]
            err = np.linalg.norm(
                project(local[:, 1:4].copy(), self.T[i], self.K, self.D) - local[:, 4:],
                axis=1,
            )
            if len(err) < 6 or np.percentile(err, 85) > 1.25 or np.mean(err**2) > 1:
                return False
        np.savez_compressed(
            path,
            checks=checks,
            points=points,
            world=W,
            normal=n,
            span=[seq[0], seq[-1] + 1],
            observations=obs,
        )
        return True


if __name__ == "__main__":
    scene = Scene(Path(sys.argv[1]))
    rows = scene.search()
    print([(c["start"], c["end"], c["evidence"]) for c in rows])
    accepted = []
    for c in rows:
        if len(accepted) >= 3:
            break
        if any(r["plane"] == c["plane"] for r in accepted):
            continue
        if scene.export(c, Path(sys.argv[2]).parent / f"context{len(accepted)}.npz"):
            accepted.append(c)
    rows = accepted
    Path(sys.argv[2]).write_text(json.dumps(rows, indent=2))
