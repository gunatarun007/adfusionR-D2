"""Unit contracts. No network or external fixtures."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from playground import direction as d, luna_api as api


class TestDirector(unittest.TestCase):
    def test_reject_invented_coordinates(self):
        fields = {"W1": ["preferred", "avoid"]}
        for item in (
            {"W2": "preferred"},
            {"W1": "approve"},
            {"W1": "preferred", "x": 22},
        ):
            with self.assertRaises(api.Unavailable):
                api.validate(item, fields)

    def test_no_paid_model(self):
        with self.assertRaises(api.Unavailable):
            api.Session([])._send({"model": "gpt-6-luna"})

    def test_bounds(self):
        with self.assertRaises(api.Unavailable):
            api.Session([{}] * 3).ask("x", "", {}, [], {})
        self.assertEqual(d.intervals(5, 30), {"FULL": [0, 5]})
        self.assertEqual(d.intervals(101, 25)["LAST"], [50, 101])

    def test_stable_only(self):
        with (
            TemporaryDirectory() as root,
            patch.object(d, "direct", side_effect=AssertionError),
        ):
            result = d.evaluate(Path(root), {"state": "done"}, False, print)
            self.assertEqual(
                (result["output"], result["usd"], result["calls"]), ("result", 0, [])
            )

    def test_unavailable(self):
        with (
            TemporaryDirectory() as root,
            patch.object(d, "direct", side_effect=api.Unavailable("account refused")),
        ):
            r = d.evaluate(Path(root), {"state": "done"}, True, print)
            self.assertEqual(r["status"], "Stable fallback")
            self.assertEqual(r["output"], "result")
            self.assertIsNone(
                d.evaluate(Path(root), {"state": "rejected"}, True, print)["output"]
            )

    def test_quota(self):
        with (
            TemporaryDirectory() as root,
            patch.object(api, "STOP", Path(root) / "stop"),
        ):
            with self.assertRaises(api.Unavailable):
                api.halt("quota")
            with self.assertRaises(api.Unavailable):
                api.Session([])._send()

    def test_unverified_cost(self):
        with (
            TemporaryDirectory() as root,
            patch.object(api, "STOP", Path(root) / "stop"),
        ):
            session = api.Session([])
            session.checked = True
            with patch.object(
                session, "_send", return_value={"model": api.MODEL, "usage": {}}
            ):
                with self.assertRaises(api.Unavailable):
                    session.ask("a", "", {}, [], {})
            self.assertTrue(api.STOP.exists())
            self.assertIsNone(session.log[0]["usd"])

    def test_verdict_consistency(self):
        with (
            TemporaryDirectory() as root,
            patch.object(d, "preview", return_value=([0], [d.np.zeros((20, 20))])),
        ):
            path = Path(root)
            (path / "source.json").write_text('{"height":10}')
            with patch.object(
                api.Session,
                "ask",
                return_value={
                    "decision": "REJECT",
                    "reason": "Convincing wall placement",
                },
            ):
                with self.assertRaises(api.Unavailable):
                    d.review(api.Session([]), path, {}, {}, False)


if __name__ == "__main__":
    unittest.main()
