"""Exercise actual FFprobe boundaries with locally encoded streams."""

import subprocess as sp
import tempfile
import unittest
from pathlib import Path

from playground.media import FF, PROBE, metadata, read


@unittest.skipUnless(PROBE.exists(), "Install playground dependencies first")
class PlaygroundInput(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "trial.mp4"

    def write(self, size, duration, *options):
        sp.run(
            [
                FF,
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c=gray:s={size}:r=10:d={duration}",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                *options,
                str(self.path),
            ],
            check=True,
        )

    def test_fragmented_mp4(self):
        for seconds in (1, 37):
            with self.subTest(seconds=seconds):
                self.write(
                    "320x180",
                    seconds,
                    "-bf",
                    "0",
                    "-movflags",
                    "frag_keyframe+empty_moov+default_base_moof",
                )
                self.assertNotIn(
                    "nb_frames", read(self.path, "-show_streams")["streams"][0]
                )
                info = metadata(self.path, prepare_upload=True)
                self.assertEqual(info["frames"], min(seconds, 20) * 10)
                self.path.unlink()

    def test_too_short(self):
        self.write("320x180", 0.2)
        with self.assertRaisesRegex(ValueError, "three frames"):
            metadata(self.path, prepare_upload=True)

    def test_exactly_twenty(self):
        self.write("320x180", 20)
        original = self.path.read_bytes()
        self.assertEqual(metadata(self.path, prepare_upload=True)["duration"], 20)
        self.assertEqual(original, self.path.read_bytes())

    def test_long_silent_portrait(self):
        self.write("180x320", 22)
        info = metadata(self.path, prepare_upload=True)
        self.assertEqual(info["original_duration"], 22)
        self.assertEqual(metadata(self.path)["frames"], 200)
        self.assertFalse(info["audio"])

    def test_fractional_audio(self):
        sp.run(
            [
                FF,
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=s=320x180:r=30000/1001:d=21",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=21",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-c:a",
                "aac",
                str(self.path),
            ],
            check=True,
        )
        info = metadata(self.path, prepare_upload=True)
        self.assertEqual(info["rate"], "30000/1001")
        self.assertEqual(info["frames"], 599)
        self.assertLessEqual(info["duration"], 20)
        self.assertTrue(info["audio"])

    def test_wide_hd_trim(self):
        self.write("1366x720", 21)
        info = metadata(self.path, prepare_upload=True)
        self.assertEqual(
            (info["width"], info["height"], info["duration"]), (1366, 720, 20)
        )
        self.assertEqual(info["frames"], 200)

    def test_oversize(self):
        self.write("1368x720", 1)
        with self.assertRaisesRegex(ValueError, "720p"):
            metadata(self.path)

    def test_native_portrait(self):
        self.write("360x640", 1)
        info = metadata(self.path)
        self.assertEqual(
            (info["width"], info["height"], info["frames"]), (360, 640, 10)
        )
        self.assertFalse(info["audio"])

    def test_invalid(self):
        self.path.write_bytes(b"this is not video")
        with self.assertRaisesRegex(ValueError, "FFprobe"):
            metadata(self.path)
