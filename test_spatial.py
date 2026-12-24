from playground.agent import Director
import unittest


class Spatial(unittest.TestCase):
    def setUp(self):
        d = Director.__new__(Director)
        d.region = d.box = (0, 0, 1280, 720)
        d.w = 1280
        d.h = 720
        d.attempts = {1}
        d.plane_runs = {d.box}
        d.error = "tracking failure"
        d.current = None
        d.data = dict(calls=[], limit=10)
        self.d = d

    def test_opt_in(self):
        d = self.d
        self.assertNotIn("inspect_spatial_map", d.options())
        d.spatial = True
        self.assertEqual(d.options(), ["inspect_spatial_map"])
        d.spatial_rows = {"S1": {}}
        self.assertIn("try_spatial_anchor", d.options())
        self.assertNotIn("render_final", d.options())
        d.spatial_rows.clear()
        self.assertIn("decline", d.options())

    def test_exclusions(self):
        d = self.d
        d.spatial = True
        d.box = (0, 0, 640, 720)
        d.plane_runs.add(d.box)
        self.assertNotIn("inspect_spatial_map", d.options())
