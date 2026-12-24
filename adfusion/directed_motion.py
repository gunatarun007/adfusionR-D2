"""Autonomous-only model comparison using the release tracker's real correspondences."""

import cv2 as cv
import numpy as np
from .anchors import norm, project, distributed


class Evidence:
    def __init__(self, mask, box):
        self.mask = mask
        self.box = box
        self.rows = []

    def __call__(self, frame):
        return self.mask(frame)

    def observe(self, p, q, i):
        if not i:
            self.rows.clear()
        x, y, r, t = self.box
        # Discard boundary features whose optical-flow windows touch the layout.
        lo = np.array([x, y]) + 10
        hi = np.array([r, t]) - 10
        ok = ((p >= lo) & (q >= lo) & (p < hi) & (q < hi)).all(1)
        self.rows.append((p[ok], q[ok]))

    def choose(self, result, size):
        matrices, quality, support, recovered = result
        if len(self.rows) != len(matrices) or recovered:
            return None
        w, h = size
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        stable = True
        candidate = []
        for (p, q), H in zip(self.rows, matrices, strict=True):
            if len(p) < 20:
                return None
            M, mask = cv.estimateAffinePartial2D(p, q, ransacReprojThreshold=1.0)
            if M is None:
                return None
            S = np.vstack([M, [0, 0, 1]])
            if not np.isfinite(S).all():
                return None
            scale = np.linalg.norm(S[0, :2])
            if not 0.65 <= scale <= 1.5:
                return None
            err = norm(project(p, S), q)
            keep = (mask.ravel() > 0) & (err < 1)
            if (
                keep.sum() < 20
                or keep.mean() < 0.7
                or np.any(np.ptp(p[keep], axis=0) < [0.22 * w, 0.08 * h])
            ):
                return None
            # No temporal filtering of camera motion. Use a single model family
            # only if it explains the measurements across the entire shot.
            p80 = float(np.percentile(err, 80))
            if p80 > 0.6 or p80 > np.percentile(norm(project(p, H), q), 80) + 0.10:
                return None
            if (
                not distributed(p[keep], size)
                or norm(project(corners, S), corners).max() > 0.24
            ):
                stable = False
            candidate.append((S, keep))
        out = []
        stats = []
        anchors = []
        for (p, q), (S, keep) in zip(self.rows, candidate, strict=True):
            H = np.eye(3) if stable else S
            err = norm(project(p[keep], H), q[keep])
            out.append(H)
            stats.append([keep.sum(), keep.mean(), np.sqrt(np.mean(err**2))])
            anchors.append(q[keep])
        return (np.array(out), np.array(stats), anchors, []), (
            "verified stationary" if stable else "validated similarity"
        )


class Measurements:
    def __init__(self, rows, scale):
        self.rows, self.scale = rows, scale
        self.gain = []
        self.residual = []
        self.mask_delta = []
        self.opacity = []
        self.last = None

    def record(self, i, H, q, mask, ink, origin, gain):
        self.gain.append(gain)
        dst = np.float32([[0, 0], [63, 0], [63, 63], [0, 63]])
        warp = cv.getPerspectiveTransform(np.float32(q - origin), dst)
        rect = cv.warpPerspective(mask, warp, (64, 64))
        self.mask_delta.append(
            0 if self.last is None else float(abs(rect - self.last).mean())
        )
        self.opacity.append(
            float(cv.warpPerspective(ink, warp, (64, 64))[4:-4, 4:-4].mean())
        )
        self.last = rect
        error = np.nan
        if i < len(self.rows):
            a, b = self.rows[i]
            nearby = (
                np.linalg.norm(b * self.scale - q.mean(0), axis=1)
                < 2 * np.ptp(q, axis=0).max()
            )
            if nearby.sum() >= 5:
                error = float(
                    np.median(norm(project(a[nearby], H), b[nearby])) * self.scale
                )
        self.residual.append(error)

    def save(self, out):
        np.savez_compressed(
            out / "stability.npz",
            mask_delta=self.mask_delta,
            gain=self.gain,
            residual=self.residual,
            opacity=self.opacity,
        )
