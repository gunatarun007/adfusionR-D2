import unittest

import numpy as np

from adfusion.motion import matte
from adfusion.motion_tracking import fit, project
from adfusion.wall import choose


class Motion(unittest.TestCase):
    def test_perspective_and_outliers(self):
        points = np.float32(
            [(x, y) for x in range(40, 800, 70) for y in range(40, 240, 30)]
        )
        target = np.array(
            [[0.95, 0.03, 42], [-0.025, 1.01, 7], [0.00006, -0.000025, 1]]
        )
        end = project(points, target)
        end[::5] += 90
        H, info, _ = fit(points, end, (531, 944), "projective")
        self.assertGreater(info[1], 0.7)
        np.testing.assert_allclose(
            project(points, H), project(points, target), atol=0.02
        )

    def test_localized_matches_rejected(self):
        p = np.float32([(x, y) for x in range(10) for y in range(10)])
        with self.assertRaises(ValueError):
            fit(p, p + 5, (531, 944), "projective")

    def test_lost_wall(self):
        wall = np.ones((300, 944), "uint8")
        moves = np.array([np.eye(3), [[1, 0, 1000], [0, 1, 0], [0, 0, 1]]])
        with self.assertRaises(ValueError):
            choose(wall, wall * 0, wall * 0, 0.75, moves)

    def test_motion_mask(self):
        b = np.full((120, 120, 3), 120, "uint8")
        f = b.copy()
        f[25:65, 25:65] = 40
        m = matte(f, b)
        self.assertEqual(m[45, 45], 1)
        self.assertEqual(m[5, 5], 0)
