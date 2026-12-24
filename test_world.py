import unittest, tempfile, json
from pathlib import Path
import numpy as np
import cv2 as cv
from playground import world
from adfusion.temporal import paper_light


class WorldTests(unittest.TestCase):
    def test_light(self):
        for level in [0.25, 0.85]:
            val = np.float32([0.8, 1, 1.1]) * level
            out = paper_light(val)
            np.testing.assert_allclose(out / val, 1.42 if level < 0.3 else 1, rtol=1e-5)

    def test_return(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            d = root / "seed"
            d.mkdir()
            rng = np.random.default_rng(12)

            def wall():
                f = np.full((300, 460, 3), 180, np.uint8)
                for x, y in rng.integers([10, 10], [450, 290], (430, 2)):
                    if abs(x - 230) > 52 or abs(y - 150) > 65:
                        cv.circle(f, (x, y), int(rng.integers(2, 7)), (60, 60, 60), -1)
                return f

            a, b = wall(), wall()
            q = np.float32([[200, 110], [260, 110], [260, 190], [200, 190]])

            def write(file, seq):
                v = cv.VideoWriter(
                    str(file), cv.VideoWriter_fourcc(*"mp4v"), 25, (460, 300)
                )
                for f in seq:
                    v.write(f)
                v.release()

            clip = [a] * 8 + [b] * 5
            for i in range(13):
                f = cv.warpAffine(
                    a, np.float32([[1, 0, 42 - 3 * i], [0, 1, 0]]), (460, 300)
                )
                if 4 <= i <= 6:
                    cv.rectangle(f, (225, 111), (260, 184), (20, 70, 120), -1)
                clip.append(f)
            write(root / world.SOURCE, clip)
            from playground.media import FF
            import subprocess

            (root / world.SOURCE).rename(root / "input.mp4")
            subprocess.run(
                [
                    FF,
                    "-loglevel",
                    "error",
                    "-i",
                    root / "input.mp4",
                    "-c:v",
                    "libx264",
                    root / world.SOURCE,
                ],
                check=True,
            )
            for file in [world.SOURCE, *world.MOVIES]:
                write(d / file, clip[:8])
            cv.imwrite(str(d / "anchor-wall.png"), np.full((300, 460), 255, np.uint8))
            np.savez(
                d / "motion.npz",
                quads=np.repeat(q[None], 8, 0),
                coverage=np.zeros(8),
                quality=np.ones((8, 3)),
            )
            (d / "geometry.json").write_text(
                json.dumps(dict(normal=[0, 0, 1], plane=1))
            )
            (d / "direction.json").write_text("{}")
            world.seed(d, 0)
            world.extend(
                root,
                d,
                (0, 0, 460, 300),
                (0, 8),
                dict(width=460, height=300, frames=len(clip), rate="25"),
                lambda s: None,
            )
            report = json.loads((d / "world/anchor.json").read_bytes())
            states = report["states"]
            self.assertEqual(states[8:13], ["OUT_OF_VIEW"] * 5)
            self.assertEqual(states[13], "RELOCALIZING")
            self.assertIn("OCCLUDED", states[17:20])
            self.assertEqual(states[-1], "TRACKED")
            errors = [
                np.linalg.norm(
                    np.array(quad) - q - [42 - (i - 13) * 3, 0], axis=1
                ).max()
                for i, _, _, quad in report["history"]
            ]
            print(
                "Return sequence",
                states[8:],
                "max error",
                max(errors),
                "end drift",
                errors[-1],
            )
            self.assertLess(max(errors), 1)
