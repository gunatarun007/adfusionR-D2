"""Run in the isolated mapping interpreter."""

import unittest
import numpy as np
from evidence import enclosure, Scene


class Geometry(unittest.TestCase):
    def setUp(self):
        theta = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        self.P = np.stack([np.sin(theta), np.cos(theta), np.ones(36) * 4], axis=1)
        self.W = np.array(
            [[-0.4, -0.5, 4], [0.4, -0.5, 4], [0.4, 0.5, 4], [-0.4, 0.5, 4]]
        )
        self.n = np.array([0.0, 0.0, 1.0])

    def test_blank_supported(self):
        self.assertEqual(len(enclosure(self.P, self.W, self.n)), 36)

    def test_wrong_depth(self):
        self.assertIsNone(enclosure(self.P + [0, 0, 0.3], self.W, self.n))

    def test_one_sided(self):
        self.assertIsNone(enclosure(self.P + [1, 0, 0], self.W, self.n))

    def test_wrong_angle(self):
        self.P[:, 2] += self.P[:, 0] * 0.25
        self.assertIsNone(enclosure(self.P, self.W, self.n))

    def test_pose_gap(self):
        s = Scene.__new__(Scene)
        s.minimum = 30
        s.valid = np.ones(80, bool)
        s.valid[36] = False
        s.T = np.tile(np.eye(3, 4), (80, 1, 1))
        s.C = np.zeros((80, 3))
        s.K = np.array([[600.0, 0, 480], [0, 600, 270], [0, 0, 1]])
        s.scale = 1
        self.assertEqual([len(seq) for seq, _ in s.spans(self.W, -self.n)], [36, 43])


if __name__ == "__main__":
    unittest.main()
