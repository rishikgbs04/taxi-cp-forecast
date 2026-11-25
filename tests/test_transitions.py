"""Gate 4 synthetic checks of windows, fitting boundaries and contrast recovery."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from e1_transitions import (ArmWindow, HORIZONS, aligned_targets, arm_event_windows,
                            fit_arm, prepare_arm, protocol_windows, synthetic_checks)
from features import design_matrix
from models import RidgeModel, SeasonalNaive, WeekdayClimatology
from panel import OUTAGES


def panel(window):
    dates = pd.date_range(window.train_start - pd.Timedelta(days=84), window.target_end)
    rng = np.random.default_rng(4)
    return pd.DataFrame({"unit_a": rng.poisson(100, len(dates)).astype(float),
                         "unit_b": rng.poisson(300, len(dates)).astype(float)}, index=dates)


class TransitionTest(unittest.TestCase):
    def test_protocol_arms_use_sundays_and_exact_calendar_spans(self):
        for h in HORIZONS:
            plans = protocol_windows(h)
            for year, window in plans.items():
                self.assertEqual(window.first_target.dayofweek, 6)
                self.assertEqual((window.train_end - window.train_start).days + 1, 364)
                self.assertEqual(window.train_end, window.first_target - pd.Timedelta(days=h))
                self.assertEqual(window.target_days, 240 if year == 2026 else 364)
                self.assertLessEqual(window.target_end, pd.Timestamp("2026-08-31"))
            self.assertEqual(plans[2024].target_end, pd.Timestamp("2025-01-04"))
            self.assertEqual(plans[2025].target_end, pd.Timestamp("2026-01-03"))
            self.assertEqual(plans[2026].target_end, pd.Timestamp("2026-08-31"))

    def test_weekday_alignment_includes_leap_year_and_final_target(self):
        for h in HORIZONS:
            plans = protocol_windows(h)
            matched = aligned_targets(plans[2024], plans[2025])
            self.assertEqual(len(matched), 364)
            self.assertEqual(matched.day.tolist(), list(range(1, 365)))
            self.assertTrue((matched.control_date.dt.dayofweek == matched.treatment_date.dt.dayofweek).all())
            self.assertIn(pd.Timestamp("2024-02-29"), matched.control_date.tolist())
            self.assertEqual(matched.iloc[-1].treatment_date, pd.Timestamp("2026-01-03"))

    def test_descriptive_comparisons_truncate_every_arm_equally(self):
        plans = protocol_windows(7, matched_descriptive=True)
        self.assertEqual({w.target_days for w in plans.values()}, {240})
        for year in (2023, 2024, 2025):
            self.assertEqual(len(aligned_targets(plans[year], plans[2026])), 240)

    def test_event_windows_partition_the_arm_without_day_365(self):
        for year, window in protocol_windows(1).items():
            windows = arm_event_windows(window)
            dates = [day for row in windows.itertuples() for day in pd.date_range(row.start, row.end)]
            self.assertEqual(dates, list(window.target_dates()))
            self.assertEqual(len(set(dates)), window.target_days)
            self.assertEqual(windows.days.tolist(), [7, 21, 62, 150 if year == 2026 else 274])

    def test_bad_windows_and_mismatched_arms_are_rejected(self):
        for first, h, days in [("2025-01-06", 1, 364), ("2025-01-05 12:00", 1, 364),
                               ("2025-01-05", 0, 364), ("2025-01-05", 1.0, 364),
                               ("2025-01-05", True, 364), ("2025-01-05", 1, 365),
                               ("2025-01-05", 1, 0)]:
            with self.assertRaises(ValueError):
                ArmWindow(first, h, days)
        with self.assertRaises(ValueError):
            ArmWindow(pd.Timestamp("2025-01-05", tz="UTC"), 1)
        with self.assertRaises(ValueError):
            aligned_targets(protocol_windows(1)[2024], protocol_windows(7)[2025])
        with self.assertRaises(ValueError):
            aligned_targets(protocol_windows(1)[2025], protocol_windows(1)[2026])

    def test_fits_use_only_the_364_day_training_range_once(self):
        class Recorder(WeekdayClimatology):
            def fit(self, df):
                self.fit_dates = df.date.copy()
                self.calls = getattr(self, "calls", 0) + 1
                return super().fit(df)

        for h in HORIZONS:
            for year in (2023, 2024, 2025):
                window = protocol_windows(h)[year]
                model = Recorder()
                forecast = fit_arm(panel(window), window, model)
                expected = pd.date_range(window.train_start, window.train_end).difference(OUTAGES)
                self.assertEqual(model.calls, 1)
                self.assertEqual(sorted(model.fit_dates.unique()), list(expected))
                self.assertLessEqual(model.fit_dates.max(), window.first_target - pd.Timedelta(days=h))
                targets = window.target_dates().difference(OUTAGES)
                self.assertEqual(sorted(forecast.date.unique()), list(targets))
                self.assertEqual(len(forecast), len(targets) * 2)

    def test_future_demand_cannot_change_the_first_forecast(self):
        for h in HORIZONS:
            window = protocol_windows(h)[2025]
            wide = panel(window)
            changed = wide.copy()
            changed.loc[window.train_end + pd.Timedelta(days=1):] *= 9
            before_train, before_test = prepare_arm(wide, window, normalize=True)
            after_train, after_test = prepare_arm(changed, window, normalize=True)
            pd.testing.assert_frame_equal(before_train, after_train)
            first = before_test.date == window.first_target
            pd.testing.assert_frame_equal(design_matrix(before_test[first], True),
                                          design_matrix(after_test[first], True))
            a = fit_arm(wide, window, RidgeModel(alpha=100, normalize=True))
            b = fit_arm(changed, window, RidgeModel(alpha=100, normalize=True))
            np.testing.assert_allclose(a[a.date == window.first_target].yhat,
                                       b[b.date == window.first_target].yhat, rtol=1e-12)

    def test_outages_are_lag_inputs_only_including_seasonal_naive(self):
        window = protocol_windows(7)[2023]
        wide = panel(window).assign(unit_a=100., unit_b=200.)
        wide.loc[wide.index.isin(OUTAGES)] = 0.
        train, test = prepare_arm(wide, window)
        self.assertFalse(train.date.isin(OUTAGES).any())
        self.assertFalse(test.date.isin(OUTAGES).any())
        row = test[(test.date == "2023-09-28") & (test.segment == "unit_a")].iloc[0]
        self.assertAlmostEqual(row.lag_7, np.log1p(100.))
        forecast = fit_arm(wide, window, SeasonalNaive(7))
        value = forecast[(forecast.date == "2023-09-28") & (forecast.segment == "unit_a")].yhat.iloc[0]
        self.assertEqual(value, 100.)

    def test_incomplete_history_and_invalid_panels_fail_instead_of_shortening_windows(self):
        window = protocol_windows(1)[2025]
        wide = panel(window)
        for invalid in [wide.loc[window.train_start:], wide.iloc[:-1], wide.drop(wide.index[100]),
                        wide.iloc[::-1], wide.assign(unit_a=-1.), wide.assign(unit_a=np.nan),
                        wide.set_axis(["unit_a", "unit_a"], axis=1)]:
            with self.assertRaises(ValueError):
                prepare_arm(invalid, window)

    def test_zero_units_are_supported_with_log1p(self):
        window = protocol_windows(1)[2025]
        wide = panel(window).assign(unit_b=0.)
        forecast = fit_arm(wide, window, WeekdayClimatology())
        self.assertTrue(np.isfinite(forecast.yhat).all())
        self.assertTrue((forecast[forecast.segment == "unit_b"].yhat == 0).all())
        with self.assertRaises(ValueError):
            prepare_arm(wide, window, log1p=False)

    def test_null_is_zero_and_known_shift_recovers_pooled_and_spatial_contrasts(self):
        result = synthetic_checks()
        self.assertEqual(len(result), 6)
        self.assertTrue(result.passed.all())
        null = result[result.scenario == "no shift"]
        columns = ["synthetic_H1_WAPE", "synthetic_H1_Bias", "synthetic_H2_WAPE", "synthetic_H2_Bias"]
        np.testing.assert_allclose(null[columns], 0, atol=1e-12)
        shifted = result[result.scenario != "no shift"]
        np.testing.assert_allclose(shifted.synthetic_H1_WAPE, 0.04, atol=1e-12)
        np.testing.assert_allclose(shifted.synthetic_H1_Bias, -0.04, atol=1e-12)
        np.testing.assert_allclose(shifted.synthetic_H2_WAPE, 0.2, atol=1e-12)
        np.testing.assert_allclose(shifted.synthetic_H2_Bias, -0.2, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
