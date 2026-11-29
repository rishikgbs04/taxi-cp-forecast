"""Inference identities, calendar outages, bootstrap semantics and Holm bounds."""
import contextlib
import io
import itertools
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import g4_complete as complete
from e1_transitions import ArmWindow, prepare_arm, protocol_windows
from evaluate import _block_idx
from g4_inference import contrast, daily_components, decision, holm, holm_intervals, scores
from panel import OUTAGES

GROUPS = {"i": "inside", "a": "adjacent", "o": "outside", "zero": "outside"}


def predictions(dates):
    return pd.DataFrame([{"date": date, "segment": unit, "y": y, "yhat": y + error}
                         for date in dates if date not in OUTAGES
                         for unit, y, error in (("i", 100., 10.), ("a", 200., -10.),
                                                ("o", 300., 30.), ("zero", 0., 0.))])


def components():
    dates = pd.date_range("2024-01-01", periods=364)
    return daily_components(predictions(dates), dates, GROUPS)


class InferenceTest(unittest.TestCase):
    def test_outages_keep_zero_calendar_positions_and_errors_do_not_cancel(self):
        dates = pd.date_range("2023-09-01", "2023-10-31")
        values = daily_components(predictions(dates), dates, GROUPS)
        self.assertEqual(values.shape, (61, 12))
        np.testing.assert_array_equal(values[dates.isin(OUTAGES)], 0)
        np.testing.assert_allclose(values[0], [600, 50, 30, 100, 10, 10, 200, 10, -10, 300, 30, 30])
        np.testing.assert_allclose(scores(values.sum(axis=0)), [50/600, 30/600, 0, 0, -.05, -.15], atol=1e-12)

    def test_bad_keys_missing_labels_outage_labels_and_bad_counts_fail(self):
        dates = pd.date_range("2023-09-01", "2023-10-31")
        frame = predictions(dates)
        for bad in (frame.iloc[1:], pd.concat([frame, frame.iloc[:1]]), frame.assign(y=-1),
                    frame.assign(yhat=np.inf), frame.assign(exposure="inside"),
                    pd.concat([frame, predictions(pd.date_range("2024-01-01", periods=1))])):
            with self.assertRaises(ValueError):
                daily_components(bad, dates, GROUPS)

    def test_bootstrap_exact_day_draw_equivalence_and_independent_arms(self):
        values = components()
        values *= np.random.default_rng(9).uniform(.8, 1.2, (364, 1))
        point, bounds, draws = contrast(values, values, block=28, resamples=50, seed=7)
        rng = np.random.default_rng(7)
        a = values[_block_idx(364, 28, rng, 50)].sum(axis=1)
        b = values[_block_idx(364, 28, rng, 50)].sum(axis=1)
        np.testing.assert_allclose(draws, scores(b) - scores(a), atol=1e-12)
        np.testing.assert_allclose(bounds, np.quantile(draws, [.025, .975], axis=0), atol=1e-12)
        np.testing.assert_allclose(point, 0)
        # Vary error ratios to ensure independent resampling produces a spread.
        values[:, 1] *= np.linspace(.5, 1.5, len(values))
        _, _, draws = contrast(values, values, block=7, resamples=50, seed=1)
        self.assertGreater(draws[:, 0].std(), 0)

    def test_known_shift_short_window_rule_and_reproducibility(self):
        control = components()
        treatment = control.copy()
        for g in range(4):
            treatment[:, 3*g+1:3*g+3] += .1 * control[:, 3*g:3*g+1]
        point, bounds, draws = contrast(control, treatment, resamples=50)
        expected = [.1, .1, 0, 0, 0, 0]
        np.testing.assert_allclose(point, expected, atol=1e-12)
        np.testing.assert_allclose(bounds, [expected, expected], atol=1e-12)
        _, _, repeated = contrast(control, treatment, resamples=50)
        np.testing.assert_array_equal(draws, repeated)
        for days in (7, 21):
            _, short, sample = contrast(control[:days], treatment[:days], resamples=50)
            self.assertIsNone(sample)
            self.assertTrue(np.isnan(short).all())
        with self.assertRaises(ValueError):
            contrast(control, treatment[:-1])

    def test_holm_known_values_order_invariance_and_invalid_inputs(self):
        p = np.array([.01, .04, .03, .2])
        np.testing.assert_allclose(holm(p), [.04, .09, .09, .2])
        order = [3, 1, 0, 2]
        np.testing.assert_allclose(holm(p[order]), holm(p)[order])
        for invalid in ([np.nan], [-.1], [1.1]):
            with self.assertRaises(ValueError):
                holm(invalid)

    def test_compatible_bounds_partial_rejections_open_zero_and_all_rejected(self):
        rng = np.random.default_rng(3)
        samples = rng.normal(size=(2000, 4)) * .01 + [1., .001, -.001, -1.]
        result = holm_intervals(samples)
        self.assertEqual(result["adjusted_lo"][0], 0)
        self.assertTrue(result["lo_open"][0])
        self.assertEqual(result["adjusted_hi"][3], 0)
        self.assertTrue(result["hi_open"][3])
        self.assertEqual(decision(result["adjusted_lo"][0], result["adjusted_hi"][0], True), "supported")
        self.assertEqual(decision(result["adjusted_lo"][3], 0, False, True), "not supported")
        self.assertTrue((holm_intervals(samples + 10)["adjusted_lo"] > 0).all())
        with self.assertRaises(ValueError):
            holm_intervals(samples[:, :3])

    def test_protocol_decision_boundaries(self):
        for args, expected in [((.001, .01), "supported, small"), ((.001, .03), "supported"),
                               ((-.01, .01), "not supported"), ((-.03, -.001), "not supported"),
                               ((-.03, .01), "cannot tell"), ((0, .03), "cannot tell"),
                               ((0, .03, True), "supported")]:
            self.assertEqual(decision(*args), expected)

    def test_primary_family_contains_only_four_cells_and_short_events_have_no_intervals(self):
        saved = {}
        for rule, h, model, year in itertools.product(complete.RULES, (1, 7, 28),
                                                     complete.PRIMARY_MODELS, (2023, 2024, 2025, 2026)):
            n = len(protocol_windows(h)[year].target_dates())
            saved[rule, h, model, year] = components()[:n]
        table = complete.annual_contrasts(saved, resamples=30, seed=6)
        self.assertEqual(len(table[table.primary_cell]), 8)
        self.assertEqual(set(table[table.primary_cell].rule), {"inclusive"})
        self.assertEqual(set(table[table.primary_cell].h), {1})
        self.assertEqual(set(table[table.primary_cell].comparison), {"main"})
        self.assertTrue(table[~table.primary_cell].p_holm.isna().all())
        short = table[table.calendar_days < 28]
        self.assertTrue(short.lo.isna().all())
        self.assertTrue((short.resamples == 0).all())

    def test_zone_calibration_excludes_recording_change_and_covers_all_rules_horizons_models(self):
        saved = {(r, h, m, 2024): components() for r, h, m in itertools.product(
            complete.RULES, (1, 7, 28), complete.PRIMARY_MODELS)}
        # Sentinel after Dec 28 must never reach the calibration generator.
        for values in saved.values():
            values[357:] = np.nan
        seen = []
        def fake(values, **kwargs):
            self.assertEqual(values.shape, (357, 9))
            self.assertTrue(np.isfinite(values).all())
            seen.append(kwargs)
            return pd.DataFrame({"coverage": [1.]}), pd.DataFrame({"covered": [True]})
        with patch.object(complete, "simulate", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            summary, runs = complete.zone_coverage(saved, simulations=5, resamples=30)
        self.assertEqual(len(seen), 24)
        self.assertEqual(len(summary), 24)

    def test_pseudo_windows_feasible_prepolicy_weekday_matched_and_origin_safe(self):
        for target, h in itertools.product(complete.PSEUDO_STARTS, (1, 7, 28)):
            a = ArmWindow(pd.Timestamp(target) - pd.Timedelta(days=364), h)
            b = ArmWindow(target, h)
            self.assertEqual(a.first_target.dayofweek, 6)
            self.assertEqual(b.first_target.dayofweek, 6)
            self.assertEqual((b.first_target - a.first_target).days, 364)
            self.assertLess(b.target_end, pd.Timestamp("2024-12-29"))
            self.assertEqual(a.train_end, a.first_target - pd.Timedelta(days=h))
            self.assertGreaterEqual(a.train_start - pd.Timedelta(days=55), pd.Timestamp("2021-10-01"))
            # The rolling 28-day feature needs h+27 days, longer than the weekly
            # lags at h=28. Exercise the actual splitter at the oldest boundary.
            dates = pd.date_range("2021-10-01", b.target_end)
            wide = pd.DataFrame({"i": 100., "a": 200., "o": 300.}, index=dates)
            train, test = prepare_arm(wide, a)
            self.assertEqual(train.date.min(), a.train_start)
            self.assertEqual(test.date.min(), a.first_target)

    def test_completion_preserves_existing_outputs_before_loading_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / complete.OUTPUTS[0]
            path.write_text("preserve")
            with patch.object(complete, "load_components") as loader:
                with self.assertRaises(FileExistsError):
                    complete.run(directory)
                loader.assert_not_called()
            self.assertEqual(path.read_text(), "preserve")


if __name__ == "__main__":
    unittest.main()
