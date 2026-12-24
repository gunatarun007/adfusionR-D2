import unittest
from unittest.mock import Mock

import numpy as np

from adfusion.human import Hybrid, fuse, propagate


class MaskTests(unittest.TestCase):
    def test_shadow_and_foreground(self):
        p = np.zeros((64, 64), np.float32)
        p[:, 20:40] = 1
        diff = np.full((64, 64, 3), -17, np.float32)
        diff[:, :10] = 70
        m = fuse(p, np.ones_like(p), diff)
        self.assertTrue(np.allclose(m[:, 50], 0))
        self.assertTrue(np.allclose(m[:, 30], 1))
        self.assertTrue(np.allclose(m[:, 4], 1))

    def test_no_history_in_clear_or_opaque(self):
        gray = np.zeros((64, 64), np.uint8)
        m = np.zeros_like(gray, np.float32)
        m[:, 32:] = 1
        np.testing.assert_array_equal(propagate(gray, gray, m, 1 - m), m)

    def test_small_object_and_empty_reset(self):
        hybrid = Hybrid.__new__(Hybrid)
        hybrid.detect = Mock(
            side_effect=AssertionError("Small object should retain its matte")
        )
        q = np.float32([[0, 0], [63, 0], [63, 63], [0, 63]])
        m = np.zeros((64, 64), np.float32)
        m[:4] = 1
        hybrid.previous = (None, None)
        self.assertIs(hybrid.apply(None, (0, 0), q, None, m), m)
        self.assertIsNone(hybrid.previous)

    def test_confident_complete_cover_and_release(self):
        h = Hybrid.__new__(Hybrid)
        h.previous = None
        h.active = 0
        m = np.ones((64, 64), np.float32)
        h.detect = Mock(return_value=((0, 0), m))
        q = np.float32([[0, 0], [63, 0], [63, 63], [0, 63]])
        b = np.zeros((64, 64, 3), np.uint8)
        for mask in [m, m, 1 - m]:
            a = h.apply(b, (0, 0), q, b.astype("float32"), mask)
            np.testing.assert_allclose(a, mask, atol=1e-6)
        self.assertIsNone(h.previous)
