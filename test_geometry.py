"""Analytic camera and room controls, independent of neural model availability."""

import unittest

import cv2 as cv
import numpy as np

from adfusion.geometry import estimate, fit, intrinsics, project_print, unit, vanishing

SIZE = (640, 360)
BOX = np.float32([[420, 55], [525, 55], [525, 195], [420, 195]])


def room(angle, corner, ratio=1.0, seed=13):
    w, h = SIZE
    y, x = np.indices((h, w))
    t = np.deg2rad(angle)
    normal = np.array([np.sin(t), 0.0, np.cos(t)])
    focal = w * ratio
    X = (x - w / 2) / focal
    inv = 1 + np.tan(t) * X
    if corner:
        inv = np.maximum(inv, 1 - X / np.tan(t))
    gray = np.where((x < w / 2) & corner, 142, 183).astype("uint8")
    # Wall trim: horizontal edges are constant physical Y on each plane.
    for frac in (0.12, 0.175):
        gray[abs(y - (h / 2 + frac * w * inv)) < 2] = 65
    frame = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    mask = np.ones_like(gray, bool)
    rng = np.random.default_rng(seed)
    depth = np.stack([inv * 1.4 + 2.3, inv * 0.7 + 1.2]) + rng.normal(
        0, 0.002, (2, h, w)
    )
    return frame, depth, mask, normal


def measure(angle, corner, ratio=1.0):
    frame, depth, mask, normal = room(angle, corner, ratio)
    K, N, V, _, data = estimate(frame, depth, mask, BOX)
    q = project_print(BOX, 0.75, N, V, K)
    trueK = np.array([[640 * ratio, 0, 320], [0, 640 * ratio, 180], [0, 0, 1.0]])

    # Deproject predicted corners onto the actual wall, measure dimensions and orthogonality.
    def metric(quad):
        rays = np.c_[quad, np.ones(4)] @ np.linalg.inv(trueK).T
        world = rays / (rays @ normal)[:, None]
        right, down = world[1] - world[0], world[3] - world[0]
        aspect = np.linalg.norm(right) / np.linalg.norm(down)
        return {
            "aspect_error_pct": float(abs(aspect / 0.75 - 1) * 100),
            "skew_deg": float(np.degrees(np.arcsin(abs(unit(right) @ unit(down))))),
        }

    return {
        "angle": angle,
        "corner": corner,
        "focal_over_width": ratio,
        "normal_error_deg": float(np.degrees(np.arccos(np.clip(N @ normal, -1, 1)))),
        "method": data["method"],
        "before": metric(BOX),
        "after": metric(q),
    }


class Geometry(unittest.TestCase):
    def test_front(self):
        r = measure(0, False)
        self.assertLess(r["normal_error_deg"], 0.001)

    def test_corners(self):
        for angle in (32, 45, 57):
            r = measure(angle, True)
            self.assertLess(r["normal_error_deg"], 1.0)
            self.assertLess(r["after"]["aspect_error_pct"], 1.0)

    def test_outliers(self):
        rng = np.random.default_rng(5)
        xy = rng.uniform(-0.4, 0.4, (1500, 2))
        z = xy @ [0.2, -0.3] + 1.4
        z[:300] += rng.normal(0, 4, 300)
        beta, _ = fit(np.c_[xy, z])
        np.testing.assert_allclose(beta, [0.2, -0.3, 1.4], atol=0.002)

    def test_calibration(self):
        a, b = np.array([-2.0, -0.5]), np.array([0.0, 2.0])
        self.assertAlmostEqual(intrinsics(a, b)[0], 1.0)
        self.assertIn("prior", intrinsics(None, b)[1])
        self.assertIsNone(
            vanishing(np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 1.0]]))
        )

    def test_no_seam(self):
        frame, depth, mask, _ = room(45, True)
        frame[:] = 185
        _, N, _, _, _ = estimate(frame, depth, mask, BOX)
        np.testing.assert_array_equal(N, [0, 0, 1])

    def test_foreshortening(self):
        for aspect in (0.4, 0.75, 1.5):
            N = unit(np.array([0.65, -0.22, 0.7]))
            K = np.array([[520, 0, 320], [0, 520, 180], [0, 0, 1.0]])
            q = project_print(BOX, aspect, N, [0, 1, 0], K)
            rays = np.c_[q, np.ones(4)] @ np.linalg.inv(K).T
            world = rays / (rays @ N)[:, None]
            self.assertAlmostEqual(
                np.linalg.norm(world[1] - world[0])
                / np.linalg.norm(world[3] - world[0]),
                aspect,
                places=5,
            )
            self.assertTrue(cv.isContourConvex(q))
