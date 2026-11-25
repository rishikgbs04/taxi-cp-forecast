"""Real-study orchestration: shared settings, frozen fits and matched metrics."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import g4_transitions as study
from e1_transitions import fit_arm, protocol_windows
from models import WeekdayClimatology
from panel import OUTAGES


def panel():
    dates = pd.date_range("2021-10-01", "2026-09-02")
    return pd.DataFrame({"toy_inside": 100. + dates.dayofweek * 10,
                         "toy_adjacent": 50. + dates.dayofweek * 5,
                         "toy_outside": 200. + dates.dayofweek * 20,
                         "zero_outside": 0.}, index=dates)


def selection():
    saved = study.load_selection()
    saved["units"] = list(panel().columns)
    saved["exposure_groups"] = {"toy_inside": "inside", "toy_adjacent": "adjacent",
                                "toy_outside": "outside", "zero_outside": "outside"}
    return saved


class RealTransitionTest(unittest.TestCase):
    def test_all_rules_horizons_arms_use_same_settings_and_one_origin_safe_fit(self):
        selected, calls, settings_seen = selection(), [], []

        class Recorder(WeekdayClimatology):
            def fit(self, frame):
                self.fit_calls = getattr(self, "fit_calls", 0) + 1
                calls.append((self, frame.copy()))
                return super().fit(frame)

        def zoo(h, settings):
            settings_seen.append(dict(settings))
            return [(Recorder(), "calendar")]

        with patch.object(study, "model_zoo", side_effect=zoo), contextlib.redirect_stdout(io.StringIO()):
            for rule in study.RULES:
                outputs = list(study.fit_rule(panel(), selected["exposure_groups"], selected, rule))
                self.assertEqual(len(outputs), 12)
                for (prediction, plan, summary), (model, train) in zip(outputs, calls[-12:]):
                    window = protocol_windows(plan["h"])[plan["arm_year"]]
                    expected_training = pd.date_range(window.train_start, window.train_end).difference(OUTAGES)
                    self.assertEqual(sorted(train.date.unique()), list(expected_training))
                    self.assertLessEqual(train.date.max(), window.first_target - pd.Timedelta(days=plan["h"]))
                    self.assertEqual(len(train), plan["train_rows"])
                    self.assertEqual(plan["train_end"], window.first_target - pd.Timedelta(days=plan["h"]))
                    self.assertEqual(plan["train_calendar_days"], 364)
                    self.assertFalse(prediction.date.isin(OUTAGES).any())
                    self.assertLessEqual(prediction.date.max(), pd.Timestamp("2026-08-31"))
                    self.assertEqual(prediction.exposure.unique().size, 3)
                    self.assertEqual(len(prediction), len(window.target_dates().difference(OUTAGES)) * 4)
                    self.assertTrue((prediction.rule == rule).all())
                    if plan["arm_year"] == 2023:
                        self.assertIn("overlaps", plan["temporal_caveat"])
                        self.assertEqual(prediction.event_day.nunique(), 360)
                        self.assertEqual(prediction.event_day.max(), 364)
                    if plan["arm_year"] == 2026:
                        self.assertEqual(set(summary.scope), {"matched_descriptive"})
                    else:
                        self.assertEqual(set(summary.scope), {"annual", "matched_descriptive"})
                    matched = summary[(summary.scope == "matched_descriptive") & (summary.window == "all")]
                    self.assertEqual(set(matched.calendar_days), {240})
                    self.assertEqual(set(matched.scored_days), {240})
        self.assertEqual(len(calls), 48)
        for model, train in calls:
            self.assertEqual(model.fit_calls, 1)
            self.assertFalse(train.date.isin(OUTAGES).any())
            self.assertNotIn("lag_1", train)
            self.assertTrue((train.log_shift == 1).all())
        expected = {key: selected[key] for key in ("ridge_alpha", "lgbm_leaves", "lgbm_trees")}
        self.assertTrue(all(settings == expected for settings in settings_seen))

    def test_real_models_first_forecasts_ignore_future_and_post_holdout_values(self):
        selected = selection()
        # One arm and horizon, all seven real models, including normalized LightGBM.
        window = protocol_windows(7)[2025]
        before, after = panel(), panel()
        after.loc[window.train_end + pd.Timedelta(days=1):window.target_end] *= 9
        after.loc["2026-09-01":] = np.nan
        for original, kind in study.model_zoo(7, selected):
            def fresh():
                return next(m for m, k in study.model_zoo(7, selected) if m.name == original.name)
            a, b = fresh(), fresh()
            for model in (a, b):
                if hasattr(model, "params"):
                    model.params["n_jobs"] = 1
            left = fit_arm(before, window, a, use_lags=kind != "calendar")
            right = fit_arm(after, window, b, use_lags=kind != "calendar")
            first = left.date == window.first_target
            np.testing.assert_allclose(left.loc[first, "yhat"], right.loc[first, "yhat"], rtol=1e-12)

    def test_group_wape_pools_absolute_errors_without_cancelling_and_events_partition(self):
        selected = selection()
        window = protocol_windows(1)[2024]
        prediction = fit_arm(panel(), window, WeekdayClimatology(), use_lags=False)
        prediction["yhat"] = prediction.y + np.where(prediction.segment == "toy_inside", 10.,
                                                     np.where(prediction.segment == "zero_outside", 5., -5.))
        prediction["arm_year"] = 2024
        prediction["exposure"] = prediction.segment.map(selected["exposure_groups"])
        summary = study.arm_metrics(prediction, window)
        total = summary[(summary.scope == "annual") & (summary.window == "all") & (summary.group == "all")].iloc[0]
        self.assertAlmostEqual(total.WAPE, (prediction.yhat - prediction.y).abs().sum() / prediction.y.sum())
        self.assertAlmostEqual(total.Bias, (prediction.yhat - prediction.y).sum() / prediction.y.sum())
        self.assertGreater(total.WAPE, abs(total.Bias))
        for scope in ("annual", "matched_descriptive"):
            group = summary[(summary.scope == scope) & (summary.group == "all")]
            all_row = group[group.window == "all"].iloc[0]
            events = group[group.window != "all"]
            self.assertEqual(events.n.sum(), all_row.n)
            self.assertEqual(events.scored_days.sum(), all_row.scored_days)
        matched = summary[(summary.scope == "matched_descriptive") & (summary.window == "all") &
                          (summary.group == "all")].iloc[0]
        cropped = prediction[prediction.date <= protocol_windows(1, True)[2024].target_end]
        self.assertAlmostEqual(matched.WAPE, (cropped.yhat - cropped.y).abs().sum() / cropped.y.sum())

    def test_changed_unit_order_missing_units_or_exposure_reassignment_fail_before_fitting(self):
        selected = selection()
        wide, groups = panel(), selected["exposure_groups"]
        for bad, mapping in [(wide.iloc[:, ::-1], groups), (wide.iloc[:, :-1], groups),
                             (wide, {**groups, "toy_inside": "outside"})]:
            with patch.object(study, "fit_arm") as fitter:
                with self.assertRaisesRegex(ValueError, "must match"):
                    next(study.fit_rule(bad, mapping, selected, "inclusive"))
                fitter.assert_not_called()

    def test_invalid_saved_selection_has_no_legacy_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            for key, value in [("validation_start", "2024-10-01"), ("ridge_alpha", 1),
                               ("lgbm_leaves", 999), ("horizons", [1]), ("units", ["duplicate"] * 2),
                               ("exposure_groups", {}), ("ridge_alpha", True)]:
                with self.subTest(key=key):
                    path.write_text(json.dumps({**selection(), key: value}))
                    with self.assertRaises(ValueError):
                        study.load_selection(path)
            with self.assertRaises(FileNotFoundError):
                study.load_selection(path.parent / "missing.json")

    def test_existing_outputs_prevent_data_loading_and_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in study.OUTPUT_NAMES:
                path = root / name
                path.write_text("preserve")
                with patch.object(study, "load_panel") as loader:
                    with self.assertRaises(FileExistsError):
                        study.run(root)
                    loader.assert_not_called()
                self.assertEqual(path.read_text(), "preserve")
                path.unlink()

    def test_failed_fit_cleans_staged_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "zone_day.parquet"
            source.write_bytes(b"synthetic source")
            selected = {**selection(), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
            with patch.object(study, "PROCESSED", root), \
                    patch.object(study, "load_selection", return_value=selected), \
                    patch.object(study, "load_panel", return_value=(panel(), {})), \
                    patch.object(study, "fit_rule", side_effect=RuntimeError("fit failed")):
                with self.assertRaisesRegex(RuntimeError, "fit failed"):
                    study.run(root)
            self.assertEqual(list(root.iterdir()), [source])


if __name__ == "__main__":
    unittest.main()
