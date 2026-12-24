import subprocess as sp
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from adfusion.motion import matte, process
from adfusion.motion_tracking import project, track
from adfusion.refinement import blend, layers
from adfusion.render import encoder
from benchmark import FF, probe


class Stress(unittest.TestCase):
    def setUp(self):
        ctx = tempfile.TemporaryDirectory()
        self.addCleanup(ctx.cleanup)
        self.temp = Path(ctx.name)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            process(self.temp / "missing.mp4", Path("alto.png"), self.temp)

    def test_recovery_when_flow_fails(self):
        src = self.temp / "test.avi"
        writer = cv.VideoWriter(
            str(src), cv.VideoWriter_fourcc(*"MJPG"), 25, (960, 540)
        )
        rng = np.random.default_rng(19)
        image = cv.GaussianBlur(
            rng.integers(0, 256, (540, 960, 3), dtype="uint8"), (5, 5), 1
        )
        for i in range(3):
            writer.write(
                cv.warpAffine(image, np.float32([[1, 0, 5 * i], [0, 1, 0]]), (960, 540))
            )
        writer.release()
        real = cv.calcOpticalFlowPyrLK

        def fail(*args, **kwargs):
            p, status, e = real(*args, **kwargs)
            return p, status * 0, e

        with patch.object(cv, "calcOpticalFlowPyrLK", side_effect=fail):
            transforms, _, _, recovered = track(src, "projective")
        self.assertIn(1, recovered)
        final = project([[472, 180]], transforms[-1])[0]
        np.testing.assert_allclose(final, [472 + 10 * 944 / 960, 180], atol=0.7)

    def test_full_cover_and_return(self):
        scene = np.full((160, 160, 3), 160, "uint8")
        poster = layers(
            np.full_like(scene, 40),
            np.float32([[35, 20], [125, 20], [125, 140], [35, 140]]),
            scene,
        )
        outputs = []
        for source in [scene, np.full_like(scene, 40), scene]:
            mask = matte(source, scene)
            outputs.append(blend(source, scene, poster, mask, False))
        np.testing.assert_array_equal(outputs[0], outputs[2])
        self.assertTrue((outputs[1] == 40).all())
        self.assertLess(outputs[2][60, 60, 0], 140)

    def test_audio_copy(self):
        source = self.temp / "test.mp4"
        out = self.temp / "render.mp4"
        sp.run(
            [
                FF,
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=size=320x180:rate=25",
                "-f",
                "lavfi",
                "-i",
                "sine=f=440:r=48000",
                "-t",
                "0.4",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                str(source),
            ],
            check=True,
        )
        proc = encoder(out, (320, 180), "25", source)
        proc.communicate(bytes(10 * 320 * 180 * 3))
        self.assertEqual(proc.returncode, 0)
        expected = probe(source)
        self.assertIsNotNone(expected[2])
        self.assertEqual(probe(out), expected)
