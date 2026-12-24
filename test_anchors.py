"""Registration must have independent spatial evidence and preserve camera motion."""

import unittest

import numpy as np

from adfusion.anchors import distributed, features, refine_plane, select
from adfusion.motion_tracking import project


class Anchors(unittest.TestCase):
    def setUp(self):
        self.size = (960, 540)
        self.points = (
            np.random.default_rng(44)
            .uniform([50, 30], [900, 500], (120, 2))
            .astype("float32")
        )

    def test_model_selection(self):
        transforms = {
            "static": np.eye(3),
            "translation": np.array([[1.0, 0, 17], [0, 1, -10], [0, 0, 1]]),
            "similarity": np.array([[1.0, -0.02, 3], [0.02, 1, 2], [0, 0, 1]]),
            "affine": np.array([[1.0, 0.013, 1], [0, 1, 3], [0, 0, 1]]),
            "projective": np.array([[1.0, 0.02, 8], [0, 1, 5], [0.00003, 0, 1]]),
        }
        for name, H in transforms.items():
            with self.subTest(name=name):
                b = project(self.points, H)
                result, _ = select([(b, np.ones(len(b), bool))], self.points, self.size)
                self.assertEqual(result, name)

    def test_no_texture(self):
        gray = np.full((540, 960), 185, np.uint8)
        with self.assertRaisesRegex(ValueError, "Too few"):
            features(gray, np.zeros_like(gray))

    def test_single_print(self):
        self.assertFalse(distributed(self.points * 0.15, self.size))

    def test_split_motion(self):
        b = self.points.copy()
        b[::2, 0] += 12
        with self.assertRaises(ValueError):
            select([(b, np.ones(len(b), bool))], self.points, self.size)

    def test_movable_object(self):
        b = self.points.copy()
        b[0:20, 1] += 20
        H = refine_plane(self.points, b, np.eye(3), self.size)
        np.testing.assert_allclose(project(self.points, H), self.points, atol=0.01)
