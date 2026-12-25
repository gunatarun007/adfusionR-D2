import tempfile, unittest, json
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import cv2 as cv
import numpy as np
from playground import agent, proof, surface_evidence as se
from playground.agent_tools import ToolError


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.box = (0, 0, 400, 300)
        self.q = np.float32([[130, 80], [230, 80], [230, 200], [130, 200]])
        self.im = np.random.default_rng(47).integers(0, 255, (300, 400), np.uint8)
        self.im[70:210, 120:240] = 90
        (self.root / "source.json").write_text(
            json.dumps(dict(width=400, height=300, frames=400, fps=50))
        )
        self.d = agent.Director(self.root, 16)
        self.d.box = self.d.region = self.box
        self.d.data["region"] = "R1"

    def test_rejection_requires_evidence(self):
        d = self.d
        self.assertNotIn("decline", d.options())
        with self.assertRaises(ToolError):
            d.step("decline", dict(reason="no physical wall"))
        d.data["steps"].append(dict(tool="get_keyframes", result=dict(frames=[0, 399])))
        with self.assertRaises(ToolError):
            d.step(
                "reject_unsuitable",
                dict(evidence="only slide or digital interface", frame=0.3),
            )
        with patch.object(agent, "frames", return_value=[self.im]):
            d.step(
                "reject_unsuitable",
                dict(evidence="only slide or digital interface", frame=0),
            )
        self.assertEqual(d.data["rejection"]["source_frame"], 0)

    def test_promising_mask(self):
        d = self.d
        masks = se.candidates([np.ones_like(self.im, bool)] * 3)
        self.assertEqual(len(masks), 3)
        d.masks[(self.box, 0, 400)] = (dict(candidates=masks), {})
        self.assertNotIn("decline", d.options())
        self.assertIn("propose_placement", d.options())
        self.assertFalse(se.candidates([self.im < 0]))

    def test_stationary_and_foreground(self):
        mask = np.ones_like(self.im)
        mask[:, 255:] = 0
        cur = self.im.copy()
        cur[:, 255:] = np.roll(self.im[:, 255:], 7, axis=0)
        e, r = se.stationary_pair(self.im, cur, self.q, self.q, mask, self.box)
        self.assertLess(e, 0.1)
        self.assertGreaterEqual(r["stable"], 20)
        self.assertIsNone(
            se.stationary_pair(cur * 0, cur * 0, self.q, self.q, mask, self.box)[0]
        )
        self.assertIsNone(
            se.stationary_pair(
                self.im, np.roll(self.im, 5, axis=1), self.q, self.q, mask, self.box
            )[0]
        )

    def test_spacing_and_recovery(self):
        for fps in (30, 50, 60):
            self.d.meta["fps"] = fps
            b = se.Baselines(self.d)
            b.net = object()
            with patch.object(se, "people", return_value=np.zeros_like(self.im)):

                def feed(i, g):
                    return b.update(i, g, g, self.q, True, proof.wall_error)

                feed(0, self.im)
                feed(b.step, self.im * 0)
                self.assertEqual(b.refs[0][0], 0)
                feed(4 * b.step, self.im)
                self.assertGreaterEqual(b.summary()["longest_frames"], fps - 2)
                self.assertTrue(b.summary()["missing"])

    def test_front_and_angle(self):
        lines = np.float32(
            [
                [70, 40, 300, 40],
                [70, 240, 300, 240],
                [70, 40, 70, 240],
                [300, 40, 300, 240],
            ]
        )
        self.assertTrue(se.front_support(lines, self.q, self.im > 0))
        lines[0, 3] += 25
        self.assertFalse(se.front_support(lines, self.q, self.im > 0))
        m = dict(
            orientation="Low",
            solver_consistency_px=None,
            baselines=dict(stationary=9, longest_frames=120, interval_frames=12),
        )
        self.assertIsNone(se.plane_path(m, True))
        m.update(front_support=dict(supported=True))
        self.assertIsNotNone(se.plane_path(m, True))
        self.assertIsNone(se.plane_path(m, False))

    def test_drift_on_moving_view(self):
        H = np.float32([[1, 0.005, 4], [0.002, 1, 0], [0, 0, 1]])
        cur = cv.warpPerspective(self.im, H, (400, 300))
        r = cv.perspectiveTransform(self.q[None], H)[0]
        self.assertLess(proof.wall_error(self.im, cur, self.q, r), 0.5)
        self.assertGreater(proof.wall_error(self.im, cur, self.q, r + 6), 5)
        self.assertEqual(
            proof.interval(np.tile(self.q, (359, 1, 1)), np.zeros(359), "50"), (0, 359)
        )
