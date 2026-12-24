import unittest
from unittest.mock import patch, Mock
from playground import luna_api as a


class Billing(unittest.TestCase):
    def session(self):
        s = a.Session([{}], True, 0.5)
        s.checked = True
        s.input_bound = 0.2625
        s.output_rate = 0.00000075
        s.remaining = 1
        return s

    def test_routes(self):
        self.assertEqual(a.Session([]).model, "gpt-6-luna:free")
        self.assertEqual(self.session().model, "gpt-6-luna")

    def test_reserve(self):
        s = self.session()
        s.spent = 0.24
        with self.assertRaisesRegex(a.Unavailable, "limit"):
            s.budget(dict(max_tokens=2048))
        s.spent = 0
        s.remaining = 0
        with self.assertRaisesRegex(a.Unavailable, "credits"):
            s.budget(dict(max_tokens=2048))

    @patch.object(a, "credential", return_value="test-only")
    @patch("requests.Session.request")
    def test_charge_and_stop(self, req, key):
        s = self.session()
        body = dict(model=a.PAID, max_tokens=256)
        req.return_value = Mock(status_code=200)
        req.return_value.json.return_value = dict(
            model=a.PAID, usage=dict(cost=0.000021)
        )
        s._send(body)
        self.assertEqual(s.log[0]["usd"], 0.000021)
        req.return_value = Mock(status_code=402, text="card_required")
        s.log.append({})
        with self.assertRaisesRegex(a.Unavailable, "card required"):
            s._send(body)
        self.assertEqual(req.call_count, 2)
        self.assertEqual(s.log[-1]["usd"], 0)
