"""Offline autonomous contracts and coordinate checks."""

import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from playground.agent_tools import SPECS, schema, check, rectangle, safe_area, ToolError
from playground.agent import Director, save
from playground.agent_cv import normalized, overlay
from playground.agent_api import DirectorSession, Unavailable, MODEL


class Contracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        save(
            self.root / "source.json", dict(width=720, height=1280, frames=100, fps=25)
        )
        self.d = Director(self.root, 6)

    def test_strict(self):
        for name in SPECS:
            s = schema(name)["function"]["parameters"]
            self.assertFalse(s["additionalProperties"])
            self.assertEqual(set(s["properties"]), set(s["required"]))
            with self.assertRaises(ToolError):
                check(name, {"file": "../test"})
        with self.assertRaises(ToolError):
            self.d.step("shell", {})

    def test_invalid(self):
        for value in (True, float("nan"), float("inf"), -1, 1.01, ".3", {}, []):
            with self.assertRaises(ToolError):
                check("get_frame", {"time": value})
        with self.assertRaises(ToolError):
            check("get_keyframes", dict(start=0.8, end=0.2))

    def test_landscape_and_portrait(self):
        for w, h in [(1280, 720), (720, 1280)]:
            a = dict(x0=0.1, y0=0.2, x1=0.9, y1=0.8)
            box = rectangle(a, w, h)
            q = normalized([[0, 0], [box[2] - box[0], box[3] - box[1]]], box, w, h)
            np.testing.assert_allclose(q, [[0.1, 0.2], [0.9, 0.8]])
            mask = overlay(
                np.zeros((h, w, 3)), np.ones((box[3] - box[1], box[2] - box[0], 3)), box
            )
            self.assertEqual(mask.sum(), 3 * (box[2] - box[0]) * (box[3] - box[1]))

    def test_exclusions(self):
        for position in ("any", "left", "right", "upper", "lower", "center"):
            for size in ("natural", "smaller"):
                x, y, r, t = safe_area(
                    (0, 0, 1200, 720),
                    [(0, 0, 240, 720), (600, 0, 780, 720)],
                    position,
                    size,
                )
                self.assertTrue(x >= 240 and (r <= 600 or x >= 780))
                self.assertTrue(160 <= r - x <= 1200 and 160 <= t - y <= 720)
        with self.assertRaises(ToolError):
            safe_area((0, 0, 640, 360), [(0, 0, 640, 360)])

    def test_first_action(self):
        self.assertNotIn("track_surface", self.d.options())
        self.assertNotIn("render_final", self.d.options())
        self.assertIn("isolate_region", self.d.options())

    def test_revision(self):
        d = self.d
        d.current = "C1"
        d.reviewed = True
        d.region = (0, 0, 720, 1280)
        with patch.object(d, "overview", return_value=np.zeros((30, 30, 3), np.uint8)):
            d.step("exclude_region", dict(x0=0, y0=0, x1=0.1, y1=1, kind="slides"))
        self.assertNotIn("render_final", d.options())
        self.assertIsNone(d.current)

    def test_repeat(self):
        self.d.step("inspect_video", {})
        with self.assertRaises(ToolError):
            self.d.step("inspect_video", {})

    def test_preview_required(self):
        self.d.current = "C1"
        with self.assertRaises(ToolError):
            self.d.step(
                "render_final",
                dict(candidate="C1", verified="physical wall and stable preview"),
            )
        self.d.reviewed = True
        with self.assertRaises(ToolError):
            self.d.step(
                "render_final",
                dict(candidate="C2", verified="physical wall and stable preview"),
            )

    def test_budget(self):
        for n in (4, 17):
            with self.assertRaises(ValueError):
                Director(self.root, n)

    def test_invalid_tool(self):
        a = DirectorSession([])
        a.checked = True
        reply = {
            "usage": dict(input_tokens=1, output_tokens=1, cost=0),
            "model": MODEL,
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {"name": "execute", "arguments": "{}"},
                            }
                        ]
                    }
                }
            ],
        }
        with patch.object(a, "_send", return_value=reply), self.assertRaises(ToolError):
            a.decide({}, [], ["inspect_video"], lambda: None)

    def test_no_paid(self):
        with self.assertRaises(Unavailable):
            self.d.api._send(dict(model=MODEL.split(":")[0]))

    def test_tracking_window_and_retries(self):
        d = self.d
        d.region = (0, 0, 720, 1280)
        d.data["region"] = "R1"
        d.holes = [(0, 0, 720, 320)]
        fail = ToolError("Insufficient fixed structure")
        fail.registration = True
        plan = dict(start=0, end=1, position="right", size="smaller")
        with patch("playground.agent.engine.draft", side_effect=fail) as draft:
            with self.assertRaisesRegex(ToolError, "Inspect anchors"):
                d.propose(plan)
            self.assertEqual(draft.call_args.args[2], (0, 320, 720, 1280))
            self.assertGreater(draft.call_args.args[-1]["window"][0], 0)
            with self.assertRaisesRegex(ToolError, "Registration already failed"):
                d.propose(dict(plan, position="left", size="natural"))
            self.assertEqual(draft.call_count, 1)
            with self.assertRaisesRegex(ToolError, "Inspect anchors"):
                d.propose(dict(plan, reference="middle"))
            self.assertEqual(draft.call_args.args[-1]["reference"], 3)
            self.assertEqual(draft.call_count, 2)

    def test_moving_foreground_filter(self):
        from adfusion.anchors import unmasked

        p = np.array([[2, 3], [5, 4], [8, 7], [-1, 1], [10, 9]])
        mask = np.zeros((10, 10), np.uint8)
        mask[3:6, 4:7] = 1
        np.testing.assert_array_equal(
            unmasked(p, mask), [True, False, True, False, False]
        )
        mask[:] = 0
        self.assertTrue(unmasked(p, mask)[1])

    def test_reference_rebase_pan(self):
        import cv2 as cv
        from adfusion.anchors import recover
        from adfusion.motion_tracking import project

        size = (400, 240)
        path = self.root / "pan.avi"
        writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 25, size)
        self.assertTrue(writer.isOpened())
        base = np.random.default_rng(42).integers(0, 255, (240, 420), dtype=np.uint8)
        base = cv.GaussianBlur(base, (5, 5), 1)
        for i in range(13):
            writer.write(cv.cvtColor(base[:, 12 - i : 412 - i], cv.COLOR_GRAY2BGR))
        writer.release()
        result, kind, _, _ = recover(
            path, size, None, None, np.ones(size[::-1], bool), reference=6
        )
        self.assertNotEqual(kind, "static")
        for i, H in enumerate(result[0]):
            np.testing.assert_allclose(
                project([[200, 120]], H), [[200 + i, 120]], atol=0.25
            )

    def test_checkpoint(self):
        self.d.checkpoint("Inspect")
        self.assertEqual(
            json.loads((self.root / "agent.json").read_bytes())["current"], "Inspect"
        )
