"""Local analytic controls for the autonomous-only geometry and temporal hooks."""

import unittest
from unittest.mock import patch
import numpy as np
from adfusion.directed_plane import crease, directed, aperture
from adfusion.directed_motion import Evidence
from adfusion.temporal import Print
from adfusion.motion import matte
from adfusion.motion_tracking import project
from playground.agent import Director
from test_geometry import room, BOX


class Physics(unittest.TestCase):
    def test_angled_portrait(self):
        h, w = 640, 360
        y, x = np.indices((h, w))
        theta = np.deg2rad(40)
        X = (x - w / 2) / h
        inv = np.maximum(1 + np.tan(theta) * X, 1 - X / np.tan(theta))
        depth = np.stack([inv + 1, inv * 3 + 2])
        im = np.repeat(np.uint8(100 + 50 * (x > w / 2))[:, :, None], 3, axis=2)
        mask = np.ones_like(x, bool)
        q = np.float32([[230, 220], [300, 220], [300, 310], [230, 310]])
        N, _, _, data = crease(im, depth, mask, q, 1)
        self.assertEqual(data["plane"], 2)
        np.testing.assert_allclose(N, [np.sin(theta), 0, np.cos(theta)], atol=0.01)
        self.assertIsNone(
            crease(im, depth * np.array([1, -1])[:, None, None], mask, q, 1)
        )
        self.assertIsNone(crease(im * 0, depth, mask, q, 1))
        with self.assertRaises(ValueError):
            crease(im, depth, mask, q - [90, 0], 1)

    def test_active_camera_offset(self):
        im, d, m, N = room(0, False)
        f = np.pad(im, ((20, 40), (12, 18), (0, 0)))
        b = aperture([f] * 3)
        self.assertEqual(b, (12, 20, 652, 380))
        with patch("adfusion.directed_plane.infer", return_value=(d, {})):
            _, _, K, n, _, labels, _ = directed(
                f, np.pad(m, ((20, 40), (12, 18))), BOX + [12, 20], b
            )
        np.testing.assert_allclose(K[:2, 2], [332, 200])
        np.testing.assert_allclose(n, N)
        self.assertEqual(labels.shape, f.shape[:2])

    def test_stationary_pan_and_projective(self):
        p = np.float32([(x, y) for x in range(40, 600, 40) for y in range(40, 350, 40)])
        for kind in ("static", "pan", "perspective"):
            ev = Evidence(None, (0, 0, 640, 360))
            hs = []
            for i in range(9):
                H = np.eye(3)
                if kind == "pan":
                    H[0, 2] = i * 2
                if kind == "perspective":
                    H[2, 0] = i * 0.00002
                hs.append(H)
                ev.observe(p, project(p, H), i)
            result = ev.choose((hs, None, None, []), (640, 360))
            if kind == "perspective":
                self.assertIsNone(result)
            else:
                np.testing.assert_allclose(result[0][0], hs, atol=0.001)

    def test_exposure_does_not_erase_occluder(self):
        box = np.float32([[14, 14], [90, 14], [90, 100], [14, 100]])
        base = np.full((114, 104, 3), 200, np.uint8)
        printer = Print(base, np.stack([box] * 24), directed=True)
        for i in range(24):
            frame = base - i
            frame[30:85, 30:70] = [35, 92, 146]
            wall, m = printer.foreground(frame, base, box, matte)
            self.assertEqual(m[56, 52], 1)
            self.assertEqual(m[21, 21], 0)
        self.assertLess(abs(wall.mean() - 177), 4)
        _, m = printer.foreground(base - 23, base, box, matte)
        self.assertEqual(m[56, 52], 0)

    def test_low_geometry_requires_inspection(self):
        d = Director.__new__(Director)
        d.region = (0, 0, 640, 360)
        d.attempts = set()
        d.error = None
        d.extended=None
        d.current = "C1"
        d.plane_review = None
        d.reviewed = False
        d.stats = {"geometry": "Low"}
        self.assertIn("inspect_planes", d.options())
        self.assertNotIn("render_preview", d.options())
        d.plane_review = "C1"
        self.assertIn("render_preview", d.options())
        d.current = "C2"
        self.assertNotIn("render_preview", d.options())
