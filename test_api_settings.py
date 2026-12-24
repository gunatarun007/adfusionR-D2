import unittest, tempfile, secrets
from pathlib import Path
from unittest.mock import patch
from playground import key_store as store, api_settings as settings, luna_api as api


class Settings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.dpapi"
        for p in [
            patch.object(store, "location", return_value=self.path),
            patch.object(api, "STOP", self.path.with_suffix(".stop")),
            patch.object(settings, "cooldowns", {}),
            patch.object(settings, "last", None),
            patch.object(
                api.Session, "_send", side_effect=AssertionError("offline only")
            ),
        ]:
            p.start()
            self.addCleanup(p.stop)
        self.key = secrets.token_hex(24)

    @patch.object(settings, "probe")
    def test_protection(self, probe):
        r = settings.change("save", self.key)
        self.assertEqual(r.status_code, 200)
        self.assertNotIn(
            self.key.encode(), self.path.read_bytes() + r.body + settings.status().body
        )
        self.assertTrue(api.credential() == self.key)
        api.STOP.write_text(api.QUOTA)
        self.assertEqual(settings.change("test", "").status_code, 429)
        replacement = secrets.token_hex(24)
        self.assertEqual(settings.change("save", replacement).status_code, 200)
        self.assertTrue(api.credential() == replacement)
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(settings.change("save", self.key).status_code, 429)

    def test_free(self):
        store.save(self.key)
        desc = dict(
            id=api.MODEL,
            pricing=dict(
                input_nano_usd_per_million_tokens=0,
                output_nano_usd_per_million_tokens=0,
            ),
            supports_tools=True,
            input_modalities=["image"],
            data_policy=dict(no_training=True),
        )
        call = dict(
            type="function", function=dict(name="report_count", arguments='{"count":2}')
        )
        with (
            patch("secrets.choice", return_value=2),
            patch.object(
                api.Session,
                "_send",
                side_effect=[
                    dict(data={}),
                    dict(data=[desc]),
                    dict(
                        model=api.MODEL,
                        usage=dict(cost=0),
                        choices=[dict(message=dict(tool_calls=[call]))],
                    ),
                ],
            ) as req,
        ):
            self.assertEqual(settings.change("test", "").status_code, 200)
            self.assertEqual(req.call_args.args[0]["model"], api.MODEL)
            self.assertEqual(settings.change("test", "").status_code, 429)
            self.assertEqual(req.call_count, 3)

    def test_missing_route(self):
        store.save(self.key)
        with patch.object(
            api.Session,
            "_send",
            side_effect=[dict(data={}), dict(data=[]), api.Unavailable("HTTP 404")],
        ) as req:
            self.assertIn(b"HTTP 404", settings.change("test", "").body)
            self.assertTrue(all(not c.args for c in req.call_args_list))

    def test_nonzero_rate(self):
        store.save(self.key)
        desc = dict(
            id=api.MODEL,
            pricing=dict(input_nano_usd_per_million_tokens=100),
            supports_tools=True,
            input_modalities=["image"],
            data_policy=dict(no_training=True),
        )
        with patch.object(
            api.Session, "_send", side_effect=[dict(data={}), dict(data=[desc])]
        ) as req:
            self.assertIn(b"nonzero", settings.change("test", "").body)
            self.assertEqual(req.call_count, 2)

    def test_accounting(self):
        store.save(self.key)
        api.STOP.write_text("Accounting")
        self.assertEqual(
            settings.change("save", secrets.token_hex(24)).status_code, 409
        )
        self.assertEqual(settings.change("test", "").status_code, 409)
