import unittest

import cv2 as cv
import numpy as np

from adfusion.motion import matte
from adfusion.temporal import Print, shutter


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.q = np.float32([[16, 16], [64, 16], [64, 80], [16, 80]])
        self.wall = np.full((96, 80, 3), 120, np.uint8)
        a = np.indices((1024, 768)).sum(0) % 2
        self.art = np.uint8(np.repeat(a[:, :, None], 3, axis=2) * 255)
        self.printer = Print(self.art, self.q[None])

    def draw(self, b, q):
        return self.printer.render(b, self.wall, q, np.zeros(2), matte)

    def test_shutter_continuous_and_centered(self):
        for v in (0, 2, 2.38, 4, 9, 35):
            k = shutter(np.array([float(v), -0.6]))
            self.assertAlmostEqual(float(k.sum()), 1, places=5)
            self.assertTrue(np.allclose(k, k[::-1, ::-1], atol=1e-6))
            self.assertLess(
                np.abs(k - shutter(np.array([v + 0.0001, -0.6]))).sum(), 0.001
            )

    def test_cover_then_clear(self):
        a = self.draw(self.wall, self.q)[0]
        occluder = self.wall.copy()
        occluder[:, 26:50] = 220
        b, m, _ = self.draw(occluder, self.q)
        np.testing.assert_array_equal(b[:, 34:44], occluder[:, 34:44])
        self.assertEqual(m[48, 40], 1)
        c = self.draw(self.wall, self.q)[0]
        np.testing.assert_array_equal(a, c)

    def test_minification_and_motion(self):
        for delta in [0, 0.5, 4.25, -2.2, 1.5]:
            q = self.q + np.float32([delta, 0])
            b, _, alpha = self.draw(self.wall, q)
            self.assertLess(b[28:66, 28:54].std(), 1)
            moments = cv.moments(alpha)
            self.assertAlmostEqual(
                moments["m10"] / moments["m00"], 40 + delta, delta=0.05
            )
