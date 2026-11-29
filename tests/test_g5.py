"""Gate 5 level / pattern split on synthetic forecasts."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import g5_error_causes as G

EXPOSURE = {"z1": "inside", "z2": "adjacent", "z3": "outside"}


def frame(seed=0, days=90):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-05", periods=days)
    p = pd.DataFrame([(d, u) for d in dates for u in EXPOSURE], columns=["date", "segment"])
    p["exposure"] = p.segment.map(EXPOSURE)
    p["y"] = rng.uniform(50, 150, len(p))
    return p


class SplitTest(unittest.TestCase):
    def parts(self, p, scale="M"):
        return pd.DataFrame(G.split(p, scale)).set_index("group")

    def test_a_pure_level_error_is_all_level(self):
        p = frame().assign(yhat=lambda t: t.y * 1.2)
        r = self.parts(p)
        self.assertAlmostEqual(r.WAPE["all"], 0.2)
        self.assertAlmostEqual(r.pattern["all"], 0.0)
        self.assertAlmostEqual(r.level["all"], 0.2)
        self.assertAlmostEqual(r.Bias["all"], 0.2)

    def test_errors_that_cancel_within_each_unit_month_are_all_pattern(self):
        p = frame()
        sign = np.where(p.date.dt.day % 2 == 0, 1.0, -1.0)
        p["yhat"] = p.y + 10 * sign
        # Make each unit-month sum exactly to the actuals.
        fix = p.groupby(["segment", p.date.dt.to_period("M")]).apply(lambda q: (q.y - q.yhat).sum() / len(q))
        p["yhat"] += fix.reindex(pd.MultiIndex.from_arrays([p.segment, p.date.dt.to_period("M")])).to_numpy()
        r = self.parts(p)
        self.assertAlmostEqual(r.level["all"], 0.0, places=12)
        self.assertAlmostEqual(r.pattern["all"], r.WAPE["all"])

    def test_monthly_scaling_removes_a_level_that_changes_by_month_but_yearly_scaling_does_not(self):
        p = frame()
        p["yhat"] = p.y * np.where(p.date.dt.month == 1, 1.3, 0.8)
        month, year = self.parts(p, "M"), self.parts(p, None)
        self.assertAlmostEqual(month.pattern["all"], 0.0)
        self.assertGreater(year.pattern["all"], 0.05)

    def test_rescaling_is_per_unit_and_groups_pool_their_units(self):
        p = frame()
        p["yhat"] = p.y * p.segment.map({"z1": 1.5, "z2": 1.0, "z3": 0.5})
        r = self.parts(p)
        self.assertAlmostEqual(r.pattern["all"], 0.0)
        self.assertAlmostEqual(r.WAPE["inside"], 0.5)
        self.assertAlmostEqual(r.WAPE["adjacent"], 0.0)
        self.assertAlmostEqual(r.level["outside"], 0.5)

    def test_zero_forecasts_are_left_alone(self):
        p = frame().assign(yhat=0.0)
        np.testing.assert_allclose(G.level_corrected(p, "M"), 0.0)

    def test_changes_subtract_consecutive_arms(self):
        base = {"rule": "inclusive", "model": "LightGBM", "scale": "unit-month", "group": "all", "Bias": 0.0}
        parts = pd.DataFrame([{**base, "arm_year": y, "WAPE": w, "pattern": pt, "level": w - pt}
                              for y, w, pt in ((2023, 0.08, 0.07), (2024, 0.09, 0.075), (2025, 0.11, 0.08))])
        d = G.changes(parts).set_index("comparison")
        self.assertAlmostEqual(d.WAPE["2024 to 2025 (H1)"], 0.02)
        self.assertAlmostEqual(d.level["2024 to 2025 (H1)"], 0.015)
        self.assertAlmostEqual(d.level_share["2024 to 2025 (H1)"], 0.75)
        self.assertAlmostEqual(d.pattern["2023 to 2024"], 0.005)


if __name__ == "__main__":
    unittest.main()
