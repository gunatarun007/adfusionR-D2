import unittest, tempfile, json
from pathlib import Path
from unittest.mock import patch
import cv2 as cv
import numpy as np
from playground import proof, agent
from playground.agent_tools import check, ToolError
from adfusion.geometry import project_print


class ProofTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "source.json").write_text(
            json.dumps(dict(width=320, height=240, frames=500, rate="25", fps=25))
        )
        d = self.d = agent.Director(self.root, 16)
        d.current = "C1"
        d.span = (0, 500)
        d.box = d.region = (0, 0, 320, 240)
        d.dest = self.root
        d.stats = dict(geometry="Moderate")
        d.data["attempts"] = [dict(plan={})]
        self.q = np.float32([[120, 80], [200, 80], [200, 160], [120, 160]])
        self.im = np.random.default_rng(11).integers(0, 256, (240, 320), np.uint8)

    def test_real_motion_and_slip(self):
        H = np.float32([[1, 0.01, 2], [0.01, 1, -3], [0.00004, 0.00002, 1]])
        out = cv.warpPerspective(self.im, H, (320, 240))
        predicted = cv.perspectiveTransform(self.q[None], H)[0]
        self.assertLess(proof.wall_error(self.im, out, self.q, predicted), 0.4)
        self.assertGreater(proof.wall_error(self.im, out, self.q, predicted + 6), 5)

    def test_no_texture(self):
        self.assertIsNone(proof.wall_error(self.im * 0, self.im * 0, self.q, self.q))

    def test_tilt(self):
        N = np.array([0.6, 0, 0.8])
        V = np.array([0.0, 1.0, 0.0])
        K = np.array([[320.0, 0, 160], [0, 320, 120], [0, 0, 1]])
        q = project_print(self.q, 0.75, N, V, K)
        data = dict(
            normal=N,
            vertical=V,
            focal_px=320,
            principal_point=[160, 120],
            aspect=0.75,
            prior_quad=self.q,
            quad=q,
            adjusted=True,
        )
        self.assertLess(proof.projection_error(data), 0.01)
        data.update(quad=self.q)
        self.assertGreater(proof.projection_error(data), 2)
        data.update(adjusted=False)
        self.assertIsNone(proof.projection_error(data))

    def test_selection(self):
        q = np.repeat(self.q[None], 500, axis=0)
        cov = np.zeros(500)
        cov[-150:] = 0.4
        i, j = proof.interval(q, cov, "25")
        self.assertEqual(j - i, 250)
        self.assertEqual(j, 500)
        self.assertEqual(proof.interval(q[:60], cov[:60], "25"), (0, 60))

    def test_gate(self):
        self.d.reviewed = True
        self.assertNotIn("verify_full_render", self.d.options())
        with self.assertRaises(ToolError):
            check("refine_wall_geometry", dict(corners=[]))

    def test_rollback(self):
        d = self.d
        for i in [1, 2]:
            d.current = "C" + str(i)
            with (
                patch.object(proof, "movie", return_value={"passed": i == 1}),
                patch.object(proof, "sheets", return_value={"evidence": self.im}),
            ):
                d.data["steps"].append(d.step("render_proof_10s", {}))
        self.assertNotIn("verify_full_render", d.options())
        d.step("compare_attempts", dict(candidate="C1"))
        self.assertEqual(d.current, "C1")
        self.assertIn("verify_full_render", d.options())
        self.assertFalse(d.data["proofs"][1]["metrics"]["passed"])

    def test_late_flicker_and_mask(self):
        d = self.d
        d.n = 8
        d.span = (0, 8)
        q = np.repeat(self.q[None], 8, axis=0)
        cov = np.zeros(8)

        class Stream:
            def __init__(self, *args):
                self.i = 0

            def read(self):
                self.i += 1
                return True, np.full(
                    (240, 320, 3), 240 if self.i == 7 else 80, np.uint8
                )

            def set(self, *args):
                pass

            def release(self):
                pass

        with (
            patch.object(cv, "VideoCapture", Stream),
            patch.object(proof, "timeline", return_value=(self.root, 0, 8, q, cov)),
        ):
            short = proof.scan(d, "file", 0, 5)
            self.assertFalse(short["passed"])
            self.assertEqual(short["dimensions"]["drift"], "UNKNOWN")
            self.assertFalse(proof.scan(d, "file", 0, 8)["passed"])
            cov[6] = 1
            self.assertFalse(proof.scan(d, "file", 0, 8)["passed"])

    def test_download_gate(self):
        from playground import server
        from fastapi import HTTPException

        job = dict(
            mode="agent", state="running", agent=dict(proofs=[dict(candidate="C1")])
        )
        with patch.dict(server.jobs, {"test": job}):
            self.assertEqual(server.media("test", "C1", True).filename, "C1.mp4")
            for name in ["comparison", "C2", "result"]:
                with self.assertRaises(HTTPException):
                    server.media("test", name)
            job.update(state="done")
            self.assertEqual(
                server.media("test", "comparison", True).filename, "comparison.mp4"
            )

    def test_failed_final_cannot_be_restored(self):
        d = self.d
        with (
            patch.object(proof, "movie", return_value={"passed": True}),
            patch.object(proof, "sheets", return_value={"evidence": self.im}),
        ):
            d.data["steps"].append(d.step("render_proof_10s", {}))
        self.assertFalse(d.reviewed)
        d.reviewed = True  # simulate explicit director approval
        with (
            patch.object(proof, "timeline", return_value=(d.dest, 0, 500, None, None)),
            patch.object(agent.engine, "finish"),
            patch.object(
                proof, "scan", return_value=dict(passed=False, failed_frames=[420])
            ),
        ):
            result = d.step(
                "verify_full_render",
                dict(
                    candidate="C1",
                    reason="stable crops and consistent wall perspective",
                ),
            )
        self.assertIn("blocked", result["result"])
        d.step("compare_attempts", dict(candidate="C1"))
        self.assertNotIn("verify_full_render", d.options())
        self.assertNotIn("published", d.data)
