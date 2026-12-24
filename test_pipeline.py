import tempfile
import unittest
from pathlib import Path

import numpy as np

from adfusion.meta import estimate, hosted
from adfusion.occlusion import foreground
from adfusion.placement import rank
from adfusion.refinement import blend, layers
from adfusion.tracking import tracking


class Pipeline(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(estimate(360), 0.36)
        with tempfile.TemporaryDirectory() as t:
            for b in (0, float("nan"), 0.01):
                with self.assertRaises(PermissionError):
                    hosted(Path("test.mp4"), 360, Path(t), b)

    def test_rejection(self):
        a = np.zeros((360, 640), "uint8")
        with self.assertRaises(ValueError):
            rank(None, a, a, a, 0.75)
        with self.assertRaises(ValueError):
            tracking(
                np.array(
                    [
                        np.zeros((360, 640, 3), "uint8"),
                        np.full((360, 640, 3), 255, "uint8"),
                    ]
                )
            )

    def test_foreground(self):
        base = np.full((100, 100, 3), 200, "uint8")
        src = base.copy()
        src[30:55, 40:65] = 33
        m = foreground(src, base)
        l = layers(
            np.zeros_like(src),
            np.float32([[15, 15], [85, 15], [85, 85], [15, 85]]),
            base,
        )
        out = blend(src, base, l, m, False)
        self.assertTrue(np.array_equal(out[40, 50], src[40, 50]))
        self.assertLess(out[70, 50, 1], 150)
        self.assertTrue(np.array_equal(out[0, 0], src[0, 0]))


if __name__ == "__main__":
    unittest.main()
