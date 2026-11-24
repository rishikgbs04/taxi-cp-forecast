"""Zone panels: zeros, pooling, unit selection, leakage, exposure classes."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiments
from data import POLICY_START, SEGMENTS
from evaluate import bootstrap_error_ci
from exposure import classify
from features import HOLIDAYS, LONG_WEEKENDS, THANKSGIVING, build_features
from models import LGBMModel, RidgeModel
from panel import OUTAGES, _wide, drop_outages, repair_outages, zone_units


def zone_wide(days=200):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=days)
    wide = pd.DataFrame({"z1": rng.poisson(300, days), "z2": rng.poisson(2, days), "pooled_outside": 0},
                        index=idx, dtype=float)
    wide.iloc[::9, 2] = 5.0
    return wide


class PanelTest(unittest.TestCase):
    def test_missing_unit_days_become_zero_and_missing_days_fail(self):
        long = pd.DataFrame({"date": ["2023-01-01", "2023-01-01", "2023-01-02"], "u": ["a", "b", "a"], "n": [3, 1, 2]})
        wide = _wide(long, "u", "n", ["a", "b"])
        self.assertEqual(wide.to_numpy().tolist(), [[3, 1], [2, 0]])
        with self.assertRaises(ValueError):
            _wide(long.replace("2023-01-02", "2023-01-03"), "u", "n", ["a", "b"])

    def test_units_come_from_the_selection_year_and_conserve_trips(self):
        rows = [(d, z, v if d.year == 2022 else 10_000) for d in pd.date_range("2022-12-01", "2023-01-31")
                for z, v in ((1, 150), (2, 20), (3, 5))]
        long = pd.DataFrame(rows, columns=["date", "PULocationID", "published"])
        names = zone_units(long, pd.Series({1: "inside", 2: "inside", 3: "outside", 4: "outside"}))
        self.assertEqual(names.to_dict(), {1: "z1", 2: "pooled_inside", 3: "pooled_outside", 4: "pooled_outside"})
        wide = _wide(long.assign(u=long.PULocationID.map(names)), "u", "published", sorted(set(names)))
        self.assertEqual(wide.to_numpy().sum(), long.published.sum())

    def test_outage_repair_is_causal_and_changes_only_outage_days(self):
        idx = pd.date_range("2023-06-01", "2023-11-30")
        wide = pd.DataFrame({"a": np.arange(len(idx), dtype=float) + 100}, index=idx)
        fixed, later = repair_outages(wide), wide.copy()
        later.loc["2023-09-25":] *= 5
        normal = ~idx.isin(OUTAGES)
        pd.testing.assert_frame_equal(fixed[normal], wide[normal])
        self.assertEqual(fixed.at[OUTAGES[3], "a"], np.median([wide.at[OUTAGES[3] - pd.Timedelta(days=7 * k), "a"]
                                                              for k in range(1, 5)]))
        pd.testing.assert_frame_equal(repair_outages(later).loc[OUTAGES[2:]], fixed.loc[OUTAGES[2:]])
        self.assertEqual(len(drop_outages(pd.DataFrame({"date": idx}))), len(idx) - 4)

    def test_zero_count_units_give_finite_nonnegative_forecasts(self):
        wide = zone_wide()
        for normalize in (False, True):
            df = build_features(wide, 7, normalize=normalize, log1p=True).dropna()
            for model in (RidgeModel(alpha=10, normalize=normalize), LGBMModel(normalize=normalize, n_estimators=20)):
                yhat = model.fit(df).predict(df)
                self.assertTrue(np.isfinite(yhat).all() and (yhat >= 0).all())

    def test_future_demand_cannot_change_features(self):
        wide, changed, cut = zone_wide(), zone_wide(), pd.Timestamp("2023-05-01")
        changed.loc[changed.index > cut] *= 7
        for h in (1, 7, 28):
            a, b = (build_features(w, h, normalize=True, log1p=True) for w in (wide, changed))
            keep = a.date <= cut + pd.Timedelta(days=h)
            cols = [c for c in a if c.startswith("lag_") or c in ("roll28", "ref")]
            pd.testing.assert_frame_equal(a.loc[keep, cols], b.loc[keep, cols])

    def test_three_segment_frames_have_no_log_shift(self):
        wide = pd.DataFrame(100.0, index=pd.date_range("2024-01-01", periods=80), columns=SEGMENTS)
        self.assertNotIn("log_shift", build_features(wide, 1))

    def test_calendar_covers_2021(self):
        for days in (HOLIDAYS, LONG_WEEKENDS, THANKSGIVING):
            self.assertEqual(days.min().year, 2021)

    def test_bootstrap_accepts_zero_days_but_not_negative_ones(self):
        days = pd.date_range("2024-01-01", periods=56).as_unit("us")
        pred = pd.DataFrame({"date": np.repeat(days, 2), "segment": ["a", "b"] * 56, "y": [10.0, 0.0] * 56, "yhat": 9.0})
        self.assertEqual(bootstrap_error_ci(pred, n_boot=50)["ci_status"], "estimated")
        with self.assertRaises(ValueError):
            bootstrap_error_ci(pred.assign(y=-1.0), n_boot=50)

    def test_exposure_groups(self):
        zones = {1: box(0, 0, 10, 10), 2: box(10, 0, 20, 10), 3: box(500, 0, 510, 10), 4: box(900, 0, 910, 10)}
        self.assertEqual(classify({1: 1.0, 2: 0.0, 3: 0.3, 4: 0.0}, zones),
                         {1: "inside", 2: "adjacent", 3: "adjacent", 4: "outside"})


class OriginTest(unittest.TestCase):
    def check(self, run):
        seen = []

        def fake(fc, h, train, tests, zoo=None):
            first = min(r[0] for r in tests.values())
            self.assertLessEqual(train[1], first - pd.Timedelta(days=h))
            seen.append(h)
            names = [m.name for m, _ in zoo] if zoo else ["Ridge"]
            return pd.DataFrame([{"model": n, "h": h, "period": p, "date": d, "segment": s, "y": 100.0, "yhat": 99.0}
                                 for n in names for p, r in tests.items() for d in pd.date_range(*r) for s in SEGMENTS])

        with tempfile.TemporaryDirectory() as t, patch.object(experiments, "TABLES", Path(t)), \
                patch.object(experiments, "fit_predict", side_effect=fake), patch.dict(experiments.HP, {}):
            run(None)
            self.assertFalse((Path(t) / "e0_selected_hparams.json").exists())
        self.assertEqual(set(seen), {1, 7, 28})

    def test_tuning_and_cutoff_fits_end_before_the_first_origin(self):
        self.check(experiments.e0_tune)
        self.check(experiments.e1_cutoffs)


if __name__ == "__main__":
    unittest.main()
