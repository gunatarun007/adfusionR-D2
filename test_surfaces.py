"""Analytic geometry and semantic voting controls for surface discovery."""

import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from adfusion.surfaces import discover, maps, split_planes, trajectory, visible


class Surfaces(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((360, 640, 3), 48, np.uint8)
        self.pred = np.zeros((7, 2, 128, 128), np.float32)
        self.pred[:, 0] = 0.98
        self.motion = np.tile(np.eye(3), (7, 1, 1))
        self.info = np.arange(7), [self.frame] * 7, self.pred
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def search(self):
        return discover(
            Path(self.tmp.name),
            self.info,
            self.frame,
            np.zeros((360, 640)),
            self.motion,
            np.ones((7, 3)),
            0.75,
        )[0]

    def test_partial(self):
        q = np.float32([[20, 10], [120, 10], [120, 110], [20, 110]])
        self.motion[:, 0, 2] = [0, 0, 0, 0, 0, -45, -70]
        track = trajectory(q, self.motion)
        np.testing.assert_allclose(visible(track, (640, 360)), [1] * 5 + [0.75, 0.5])
        np.testing.assert_allclose(track[-1, :, 0], q[:, 0] - 70)

    def test_lower_wall(self):
        self.pred[:, :, 0:78, :] = 0
        self.pred[:, 1, :78, :] = 5
        q, _, _ = self.search()
        self.assertGreater(q[:, 1].min(), 218)

    def test_human_crossing_and_furniture(self):
        self.pred[:2, 1] = 12
        self.pred[:, 1, :, 64:] = 15
        self.pred[:, 0, :, 64:] = 0
        mask, _ = maps(self.info, self.motion, (640, 360))
        self.assertTrue(mask[180, 80])
        self.assertFalse(mask[180, 550])
        self.assertLess(self.search()[0][:, 0].max(), 320)

    def test_persistent_person_and_ceiling(self):
        for label in (12, 5, 17, 7):
            self.pred[:, 1] = label
            self.pred[:, 0] = 0
            with self.assertRaisesRegex(ValueError, "No safe placement"):
                self.search()

    def test_brightness_color_texture(self):
        for color in ([38, 39, 40], [252, 252, 252], [180, 66, 32]):
            self.frame[:] = color
            self.frame[::4] -= 5
            self.assertTrue(self.search()[0].shape == (4, 2))

    def test_split(self):
        self.frame[:, 320:] = 155
        clear, _ = split_planes(self.frame, np.ones((360, 640), bool))
        self.assertEqual(cv.connectedComponents(np.uint8(clear))[0], 3)
        q = self.search()[0]
        self.assertFalse(q[:, 0].min() < 320 < q[:, 0].max())

    def test_tilt(self):
        for y in [20, 265]:
            cv.line(self.frame, (0, y), (639, y + 70), (130, 130, 130), 3)
        q = self.search()[0]
        self.assertGreater(q[1, 1] - q[0, 1], 4)

    def test_oblique_intersection(self):
        from adfusion.surfaces import oblique

        q = np.float32([[390, 65], [470, 65], [470, 180], [390, 180]])
        lines = [(430, 280, 0.32, 230), (430, 300, 0.36, 250)]
        corrected = oblique(q, lines, np.ones((360, 640), bool))
        self.assertLess(corrected[1, 1], corrected[0, 1])
        self.assertGreater(
            corrected[2, 1] - corrected[1, 1], corrected[3, 1] - corrected[0, 1]
        )
        self.assertTrue((corrected >= q.min(0)).all() and (corrected <= q.max(0)).all())

    def test_clipped_print_pixels(self):
        from adfusion.motion import matte
        from adfusion.temporal import Print

        # Render a partially offscreen poster and compare with an uncropped view.
        art = np.full((100, 80, 3), 205, np.uint8)
        art[:, 40:] = [25, 40, 100]
        q = np.float32([[20, 20], [100, 20], [100, 120], [20, 120]])
        frame = np.full((150, 130, 3), 110, np.uint8)

        def render(b, quad):
            return Print(art, quad[None]).render(b, b, quad, np.zeros(2), matte)[0]

        full = render(frame, q)
        cropped = render(frame[:, 60:], q - np.float32([60.0, 0.0]))
        np.testing.assert_allclose(full[12:128, 66:110], cropped[12:128, 6:50], atol=1)
