import json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from playground import proof, quality


class Controlled(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.d = SimpleNamespace(
            root=self.root,
            dest=self.root,
            current="C1",
            span=(0, 40),
            meta={"fps": 4, "rate": "4"},
            box=(0, 0, 320, 240),
            src=self.root / "original.mp4",
            stats={"geometry": "Low"},
        )
        self.q = np.float32([[110, 55], [205, 55], [205, 182], [110, 182]])
        self.base = np.full((240, 320, 3), 65, np.uint8)
        self.out = self.base.copy()
        self.out[55:183, 110:206] = 145
        self.out[65:175:6, 120:195] = 100

    def test_controls(self):
        rng = np.random.default_rng(48)
        cases = {}
        for name in [
            "blank",
            "steady",
            "light",
            "motion",
            "brightness",
            "color",
            "region",
            "edge",
            "opacity",
            "mask",
            "dropout",
            "texture",
        ]:
            src = self.base.copy()
            out = self.out.copy()
            q = self.q.copy()
            coverage = 0
            if name == "blank":
                out = src
            if name == "light":
                out += 26
                src += 26
            if name == "motion":
                out = np.roll(out, 4, 1)
                q[:, 0] += 4
            if name == "brightness":
                out[55:183, 110:206] += 40
            if name == "color":
                out[55:183, 110:206, 2] += 30
            if name == "region":
                out[80:94, 130:144] = 235
            if name == "edge":
                cv.polylines(out, [np.int32(q)], True, (220, 220, 220), 2)
            if name == "opacity":
                out = cv.addWeighted(out, 0.5, src, 0.5, 0)
            if name == "mask":
                coverage = 0.4
                out[55:105, 110:206] = 65
            if name == "dropout":
                out = src
            if name == "texture":
                out[60:175, 120:195] = rng.integers(111, 174, (115, 75, 3), np.uint8)
            c = quality.Critic(self.d, 0, 2, self.root / "proof.mp4")
            c.frame(0, self.base, self.base if name == "blank" else self.out, self.q, 0)
            c.frame(1, src, out, q, coverage)
            cases[name] = [v["kind"] for v in c.events]
        print("Controlled detections", cases)
        self.assertEqual({k for k, v in cases.items() if v}, set(list(cases)[4:]))

    def test_decoded_late_flash(self):
        d = self.d
        d.n = 52
        d.extended = None
        d.meta["fps"] = 4
        d.span = (0, 52)
        for path in [d.src, *[self.root / p for p in proof.MOVIES]]:
            wr = cv.VideoWriter(
                str(path), cv.VideoWriter_fourcc(*"mp4v"), 4, (320, 240)
            )
            for i in range(52):
                frame = self.base.copy() if path == d.src else self.out.copy()
                if i == 46 and path != d.src:
                    frame[55:183, 110:206] += 50
                wr.write(frame)
            wr.release()
        np.savez(
            self.root / "motion.npz",
            quads=np.repeat(self.q[None], 52, axis=0),
            coverage=np.zeros(52),
        )
        m = proof.scan(d, self.root / proof.RESULT, 0, 52)
        self.assertEqual(m["dimensions"]["flicker"], "FAIL")
        self.assertEqual(m["dimensions"]["drift"], "UNKNOWN")
        self.assertEqual(m["anomalies"][0]["frame"], 46)
        self.assertTrue((self.root / m["anomalies"][0]["sheet"]).exists())
        self.assertEqual(
            len(json.loads((self.root / m["measurements"]).read_text())["frames"]), 52
        )

    def test_stationary_support(self):
        im = cv.cvtColor(self.base, cv.COLOR_BGR2GRAY)
        self.assertIsNone(proof.stationary_error(im, im, self.q, self.q, self.d.box))
        im[:] = np.random.default_rng(1).integers(0, 255, im.shape, np.uint8)
        cv.fillConvexPoly(im, np.int32(self.q), 80)
        self.assertLess(proof.stationary_error(im, im, self.q, self.q, self.d.box), 0.1)
        self.assertGreater(
            proof.stationary_error(im, im, self.q, self.q + 5, self.d.box), 4
        )

    def test_uncertain_decline_investigates_once(self):
        from unittest.mock import patch
        from playground.agent import Director

        (self.root / "source.json").write_text(
            json.dumps(dict(width=320, height=240, frames=40, fps=4))
        )
        d = Director(self.root, 8)
        d.current = "C1"
        d.dest = self.root
        d.region = d.box = self.d.box
        d.span = (0, 40)
        d.stats = {"geometry": "Moderate"}
        d.proofs = {
            "C1": (
                {},
                {
                    "metrics": {
                        "passed": False,
                        "missing": ["drift"],
                        "dimensions": {"drift": "UNKNOWN"},
                    },
                    "images": [{}],
                },
                {},
            )
        }

        def invoke(name, args):
            if name == "decline":
                return original(name, args)
            return {}, {"evidence": self.out}

        original = d.invoke
        with (
            patch.object(d, "invoke", side_effect=invoke),
            patch.object(
                d.api,
                "decide",
                return_value=("decline", {"reason": "insufficient evidence"}),
            ),
        ):
            d.loop()
        self.assertEqual(
            [r["tool"] for r in d.data["steps"]],
            ["get_keyframes", "check_wall_alignment", "decline"],
        )
        self.assertFalse(d.reviewed)
        self.assertEqual(d.data["state"], "rejected")
