"""Ensure frozen and monthly fits cannot see labels after their forecast origin."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiments
from data import POLICY_START, SEGMENTS


class ForecastOriginTest(unittest.TestCase):
    def test_tuning_fits_end_at_first_validation_origin(self):
        calls = []

        def predict(fc, h, train_rng, test_rngs, zoo=None):
            start, end = test_rngs["val"]
            calls.append(h)
            self.assertEqual(train_rng, (None, start - pd.Timedelta(days=h)))
            self.assertEqual(start, pd.Timestamp("2024-10-01"))
            self.assertEqual(end, pd.Timestamp("2024-10-31"))
            return pd.DataFrame({"y": [100.0], "yhat": [90.0]})

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(experiments, "TABLES", Path(directory)), \
                 patch.object(experiments, "HP", {}), \
                 patch.object(experiments, "fit_predict", side_effect=predict):
                experiments.e0_tune(None)
                self.assertEqual(experiments.HP, {})
                self.assertFalse((Path(directory) / "e0_selected_hparams.json").exists())
                self.assertTrue((Path(directory) / "e0_selected_origin_safe.json").exists())
                protocol = pd.read_csv(Path(directory) / "e0_protocol.csv")
        self.assertEqual(set(calls), {1, 7, 28})
        self.assertEqual(len(calls), 66)
        self.assertEqual(protocol.train_end.tolist(), ["2024-09-30", "2024-09-24", "2024-09-03"])

    def test_cutoff_fits_and_settings_are_safe_for_all_placebos(self):
        calls = []

        def predict(fc, h, train_rng, test_rngs, zoo=None):
            start = test_rngs["pre"][0]
            calls.append((h, train_rng, test_rngs))
            self.assertEqual(train_rng[1], start - pd.Timedelta(days=h))
            self.assertEqual(len(zoo), 7)
            for model, _ in zoo:
                if hasattr(model, "alpha"):
                    self.assertEqual(model.alpha, experiments.E1_HPARAMS["ridge_alpha"])
                if hasattr(model, "params"):
                    self.assertEqual(model.params["n_estimators"], experiments.E1_HPARAMS["lgbm_trees"])
                    self.assertEqual(model.params["num_leaves"], experiments.E1_HPARAMS["lgbm_leaves"])
            return pd.DataFrame([
                {"date": date, "segment": segment, "model": "Ridge", "h": h,
                 "period": period, "y": 100.0, "yhat": 99.0}
                for period, (begin, end) in test_rngs.items()
                for date in pd.date_range(begin, end) for segment in SEGMENTS
            ])

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(experiments, "TABLES", Path(directory)), \
                 patch.object(experiments, "HP", {"ridge_alpha": 9999, "lgbm_leaves": 99, "lgbm_trees": 9999}), \
                 patch.object(experiments, "fit_predict", side_effect=predict), \
                 patch.object(experiments, "bootstrap_wape_diff", return_value=(0.0, 0.0, 0.0)):
                predictions, _ = experiments.e1_cutoffs(None, fixed_baseline=True)
                protocol = pd.read_csv(Path(directory) / "e1_fixed_baseline_protocol.csv")
                self.assertFalse((Path(directory) / "e1_predictions.parquet").exists())
        self.assertEqual(len(calls), 12)
        self.assertEqual(len(protocol), 12)
        self.assertEqual(set(protocol.settings_source), {"fixed E1 baseline; no E0 tuning"})
        self.assertEqual(set(protocol[protocol.cutoff == "placebo 2026-01-05"].interpretation),
                         {"post-policy diagnostic"})
        for _, group in predictions.groupby(["cutoff", "h", "period"]):
            self.assertEqual(group.date.nunique(), 65)
            self.assertEqual(len(group), 195)
        for h, train, periods in calls:
            for start, end in periods.values():
                origins = pd.date_range(start, end) - pd.Timedelta(days=h)
                self.assertTrue(np.all(origins >= train[1]))

    def test_all_walkforward_training_windows_precede_their_first_origin(self):
        calls = []

        def predict(fc, h, train_rng, test_rngs, zoo=None):
            start, end = test_rngs["wf"]
            calls.append((h, train_rng, start, zoo is None))
            self.assertLessEqual(train_rng[1], start - pd.Timedelta(days=h))
            dates = pd.date_range(start, end)
            return pd.DataFrame([
                {"date": date, "segment": segment, "model": "Ridge", "h": h,
                 "period": "wf", "y": 100.0, "yhat": 99.0}
                for date in dates for segment in SEGMENTS
            ])

        fc = SimpleNamespace(wide=pd.DataFrame(index=pd.date_range("2024-01-01", "2025-03-31")))
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(experiments, "TABLES", Path(directory)), \
                 patch.object(experiments, "fit_predict", side_effect=predict):
                predictions = experiments.e2_walkforward(fc)

        for h in (1, 7, 28):
            frozen = predictions[(predictions.h == h) & (predictions.strategy == "frozen")]
            self.assertEqual(frozen.date.min(), POLICY_START)
            self.assertEqual(frozen.date.nunique(), 86)
            # One frozen fit plus January, February and March plain retraining.
            plain = [c for c in calls if c[0] == h and c[3]]
            self.assertEqual(len(plain), 4)
            self.assertEqual(plain[0][1][1], POLICY_START - pd.Timedelta(days=h))


if __name__ == "__main__":
    unittest.main()
