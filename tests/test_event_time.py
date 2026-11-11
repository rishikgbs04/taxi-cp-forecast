"""Event-window boundaries, pooled errors and paired uncertainty checks."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import POLICY_START, SEGMENTS
from evaluate import bootstrap_error_ci
from event_time import event_windows, event_time_tables, validate_predictions


def frame(days=28, offsets=(10, -10, 0)):
    return pd.DataFrame([
        {"date": date, "segment": segment, "y": 100.0, "yhat": 100.0 + offset}
        for date in pd.date_range(POLICY_START, periods=days)
        for segment, offset in zip(SEGMENTS, offsets)
    ])


def forecasts():
    rows = []
    for h in (1, 7, 28):
        for strategy, model, offset in [("frozen", "Weekday mean", 0),
                                         ("frozen", "Seasonal naive", 10),
                                         ("frozen", "LightGBM", 5),
                                         ("monthly retrain", "LightGBM", 2)]:
            rows.append(frame(604, (offset,) * 3).assign(strategy=strategy, model=model, h=h))
    return pd.concat(rows, ignore_index=True)


class BootstrapErrorTest(unittest.TestCase):
    def test_segment_errors_do_not_cancel_in_wape(self):
        ci = bootstrap_error_ci(frame(), n_boot=40)
        self.assertAlmostEqual(ci["WAPE_lo"], 20 / 300)
        self.assertAlmostEqual(ci["WAPE_hi"], 20 / 300)
        self.assertAlmostEqual(ci["Bias_lo"], 0)
        self.assertAlmostEqual(ci["Bias_hi"], 0)

    def test_pairing_matches_keys_despite_input_order(self):
        candidate = frame(offsets=(10, 10, 10)).sample(frac=1, random_state=0)
        reference = frame(offsets=(0, 0, 0))
        ci = bootstrap_error_ci(candidate, reference, n_boot=40)
        for column in ("WAPE_lo", "WAPE_hi", "Bias_lo", "Bias_hi"):
            self.assertAlmostEqual(ci[column], 0.1)
        same = bootstrap_error_ci(candidate, candidate, n_boot=40)
        self.assertEqual(same["WAPE_lo"], 0)
        self.assertEqual(same["Bias_hi"], 0)

    def test_pairing_rejects_mismatched_actuals_and_keys(self):
        candidate = frame()
        reference = frame()
        reference.loc[0, "y"] += 1
        with self.assertRaisesRegex(ValueError, "identical keys and actuals"):
            bootstrap_error_ci(candidate, reference)
        with self.assertRaisesRegex(ValueError, "identical keys and actuals"):
            bootstrap_error_ci(candidate, candidate.iloc[1:])

    def test_short_windows_suppress_intervals(self):
        for days in (7, 21):
            ci = bootstrap_error_ci(frame(days), n_boot=40)
            self.assertEqual(ci["ci_status"], "insufficient_days")
            self.assertTrue(np.isnan(ci["WAPE_lo"]))
            self.assertTrue(np.isnan(ci["Bias_hi"]))
            self.assertEqual(ci["bootstrap_resamples"], 0)
        self.assertEqual(bootstrap_error_ci(frame(28), n_boot=40)["ci_status"], "estimated")


class EventTimeTest(unittest.TestCase):
    def test_disjoint_windows_partition_the_first_year(self):
        windows = event_windows(pd.Timestamp("2026-08-31"))
        days = [day for _, start, end, kind in windows if kind == "disjoint"
                for day in pd.date_range(start, end)]
        self.assertEqual(len(days), 365)
        self.assertEqual(len(set(days)), 365)
        self.assertEqual(days, list(pd.date_range("2025-01-05", "2026-01-04")))
        self.assertEqual([(end - start).days + 1 for _, start, end, kind in windows if kind == "disjoint"],
                         [7, 21, 62, 275])
        with self.assertRaisesRegex(ValueError, "complete first"):
            event_windows(pd.Timestamp("2025-12-31"))

    def test_missing_observations_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            validate_predictions(forecasts().iloc[1:])

    def test_metrics_comparisons_and_origin_availability(self):
        summary, comparisons = event_time_tables(forecasts(), n_boot=20)
        for h, available in [(1, 6), (7, 0), (28, 0)]:
            early = summary[(summary.h == h) & (summary.window == "days 1-7")]
            self.assertEqual(set(early.days_with_post_policy_origin), {available})
            self.assertEqual(set(early.ci_status), {"insufficient_days"})
        later = summary[(summary.h == 28) & (summary.window == "days 29-90")]
        self.assertEqual(set(later.days_with_post_policy_origin), {62})
        gain = comparisons[(comparisons.model == "LightGBM") &
                           (comparisons.strategy == "monthly retrain") &
                           (comparisons.comparison == "vs frozen same model")]
        np.testing.assert_allclose(gain.dWAPE, -0.03)
        np.testing.assert_allclose(gain.dBias, -0.03)
        estimated = gain[gain.ci_status == "estimated"]
        np.testing.assert_allclose(estimated.dWAPE_lo, -0.03)
        np.testing.assert_allclose(estimated.dBias_hi, -0.03)
        self.assertEqual(set(summary.loc[summary.window == "first 365 days", "days"]), {365})
        self.assertEqual(set(summary.loc[summary.window == "full follow-up", "days"]), {604})


if __name__ == "__main__":
    unittest.main()
