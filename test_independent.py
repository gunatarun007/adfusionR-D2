import unittest
import numpy as np
import cv2 as cv
from playground.local_planes import follow, regions, checked


class Independent(unittest.TestCase):
    def test_forward_two_planes(self):
        rng = np.random.default_rng(37)
        img = cv.GaussianBlur(
            rng.integers(70, 145, (320, 640), dtype=np.uint8), (5, 5), 1
        )
        wall = np.ones(img.shape, bool)
        wall[:, 300:340] = False
        masks = sorted(
            regions(cv.cvtColor(img, cv.COLOR_GRAY2BGR), wall, np.zeros_like(img)),
            key=lambda m: np.where(m)[1].mean(),
        )
        self.assertEqual(len(masks), 2)
        seq = []
        expected = [[], []]
        for i in range(25):
            ims = []
            for side, k in enumerate([0.004, 0.001]):
                H = cv.getRotationMatrix2D((320, 160), i * 0.03, 1 / (1 - k * i))
                expected[side].append(H)
                ims.append(cv.warpAffine(img, H, (640, 320)))
            seq.append(np.hstack([ims[0][:, :320], ims[1][:, 320:]]))
        for j, m in enumerate(masks):
            log = {}
            track = follow(seq, m, lambda i: np.zeros_like(img), log)
            center = np.float32([[[160 + 320 * j, 160]]])
            errors = [
                np.linalg.norm(
                    cv.perspectiveTransform(center, H) - cv.transform(center, T)
                )
                for H, T in zip(track["matrices"], expected[j])
            ]
            print(
                "Parallax",
                j,
                "peak",
                max(errors),
                "end",
                errors[-1],
                "closure",
                log["closure_max"],
            )
            self.assertLess(max(errors), 0.4)
            self.assertGreater(len(log["refresh"]), 1)

    def test_disagreeing_validation(self):
        p = np.float32([(x, y) for x in range(0, 300, 20) for y in range(0, 200, 20)])
        b = p.copy()
        b[::4] += 6
        with self.assertRaisesRegex(ValueError, "held-out"):
            checked(p, b, np.arange(len(p)), (200, 300))

    def test_lost_texture(self):
        im = np.random.default_rng(20).integers(0, 255, (200, 360), dtype=np.uint8)
        with self.assertRaises(ValueError):
            follow(
                [im, im, np.zeros_like(im)],
                np.ones_like(im),
                lambda i: np.zeros_like(im),
                {},
            )
