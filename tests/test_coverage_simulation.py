"""Calibration boundaries, bootstrap semantics and synthetic null checks."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coverage_simulation import (block_totals, daily_components, independent_intervals,
                                 scores, simulate, wilson_interval)
from evaluate import _block_idx


def calibration():
    return pd.DataFrame([
        {"date": day, "segment": segment, "y": actual, "yhat": actual + error}
        for day in pd.date_range("2024-01-01", periods=56)
        for segment, actual, error in [("inside", 100., 10.), ("crossing", 200., -10.), ("outside", 300., 30.)]
    ])


class CoverageSimulationTest(unittest.TestCase):
    def test_daily_components_pool_before_dividing_without_error_cancellation(self):
        frame = calibration().sample(frac=1, random_state=0)
        values = daily_components(frame)
        np.testing.assert_allclose(values[0], [600, 50, 30, 100, 10, 10, 300, 30, 30])
        np.testing.assert_allclose(scores(values.sum(axis=0)), [50 / 600, 30 / 600, 0, 0], atol=1e-14)

    def test_calibration_rejects_future_missing_and_duplicate_rows(self):
        frame = calibration()
        for bad in [frame.assign(date=pd.Timestamp("2025-01-05")), frame.iloc[1:],
                    pd.concat([frame, frame.iloc[:1]]), frame[frame.date != "2024-01-10"],
                    frame.assign(yhat=np.inf), frame.assign(y=-1), frame.iloc[:0]]:
            with self.assertRaises(ValueError):
                daily_components(bad)

    def test_prefix_totals_exactly_match_day_draws_including_partial_blocks(self):
        values = np.random.default_rng(1).uniform(1, 100, size=(65, 9))
        for block in [1, 7, 28, 65]:
            indices = _block_idx(65, block, np.random.default_rng(2), 40)
            expected = values[indices].sum(axis=1)
            actual = block_totals(values, block, np.random.default_rng(2), 40)
            np.testing.assert_allclose(actual, expected, rtol=1e-12)

    def test_bootstrap_draws_independent_arms(self):
        values = daily_components(calibration())
        original = block_totals
        draws = []

        def capture(components, block, rng, resamples):
            state = rng.bit_generator.state
            draws.append(state)
            return original(components, block, rng, resamples)

        with patch("coverage_simulation.block_totals", side_effect=capture):
            independent_intervals(values, values, 7, 20, np.random.default_rng(4))
        self.assertEqual(len(draws), 2)
        self.assertNotEqual(draws[0], draws[1])

    def test_known_synthetic_shift_and_zero_null(self):
        control = daily_components(calibration())
        treatment = control.copy()
        # Increase absolute/signed error by 10% of actual demand in each group.
        for group in range(3):
            treatment[:, 3 * group + 1:3 * group + 3] += control[:, 3 * group:3 * group + 1] * 0.1
        lo, hi = independent_intervals(control, treatment, 7, 50, np.random.default_rng(0))
        np.testing.assert_allclose(lo, [0.1, 0.1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(hi, lo, atol=1e-12)
        summary, runs = simulate(control, simulations=3, resamples=20, days=56, seed=1)
        np.testing.assert_allclose(runs.synthetic_estimate, 0, atol=1e-12)
        self.assertTrue(runs.covered.all())
        np.testing.assert_allclose(summary.coverage, 1)

    def test_reproducibility_and_block_list_order(self):
        values = daily_components(calibration())
        values[:, 1:] *= np.random.default_rng(0).uniform(0.8, 1.2, size=(56, 8))
        first, runs = simulate(values, simulations=4, resamples=30, days=56, seed=9)
        again, repeated = simulate(values, simulations=4, resamples=30, days=56, seed=9)
        pd.testing.assert_frame_equal(first, again)
        pd.testing.assert_frame_equal(runs, repeated)
        _, reversed_runs = simulate(values, simulations=4, resamples=30, days=56, blocks=(7, 28), seed=9)
        columns = ["trial", "block_days", "metric"]
        pd.testing.assert_frame_equal(runs.sort_values(columns).reset_index(drop=True),
                                      reversed_runs.sort_values(columns).reset_index(drop=True))
        self.assertEqual(len(runs), 4 * 2 * 4)

    def test_invalid_simulation_settings_fail(self):
        values = daily_components(calibration())
        for options in [{"simulations": 1}, {"resamples": 1}, {"days": 0}, {"blocks": (0,)},
                        {"blocks": (7, 7)}, {"source_block": 57}]:
            with self.assertRaises(ValueError):
                simulate(values, **options)
        with self.assertRaises(ValueError):
            simulate(values[:, :8])

    def test_wilson_interval_reports_monte_carlo_uncertainty(self):
        lo, hi = wilson_interval(475, 500)
        self.assertLess(lo, 0.95)
        self.assertGreater(hi, 0.95)
        self.assertGreater(lo, 0.92)
        self.assertLess(hi, 0.98)


if __name__ == "__main__":
    unittest.main()
