"""Gate 4 tuning grid, origin safety and isolation from later demand."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import g4_tuning as tuning
from panel import OUTAGES


def panel():
    days = pd.date_range("2022-06-01", "2024-02-01")
    return pd.DataFrame({"z1": 100. + days.dayofweek * 10,
                         "pooled_outside": np.where(days.dayofweek == 0, 0., 20.)}, index=days)


class TuningTest(unittest.TestCase):
    def fake_models(self, calls):
        class Recorder:
            def __init__(self, alpha=None, normalize=False, **params):
                self.alpha, self.normalize, self.params = alpha, normalize, params

            def fit(self, frame):
                self.train = frame.copy()
                return self

            def predict(self, frame, wide):
                calls.append((self, self.train, frame.copy(), wide.copy()))
                # Best candidate differs by normalization, forcing joint selection.
                penalty = (abs(self.alpha - (300 if self.normalize else 100)) / 10000
                           if self.alpha is not None else
                           abs(self.params["num_leaves"] - 15) / 100 +
                           abs(self.params["n_estimators"] - 400) / 10000)
                return frame.y.to_numpy() * (1 + penalty)
        return Recorder

    def run_tune(self, wide, calls):
        fake = self.fake_models(calls)
        with patch.object(tuning, "RidgeModel", fake), patch.object(tuning, "LGBMModel", fake), \
                contextlib.redirect_stdout(io.StringIO()):
            return tuning.tune(wide)

    def test_exact_grid_complete_validation_and_origin_safe_training(self):
        calls = []
        scores, selected, plans = self.run_tune(panel(), calls)
        self.assertEqual(len(scores), 72)
        self.assertEqual(len(calls), 72)
        self.assertEqual(len(plans), 6)
        self.assertEqual(set(scores.h), {1, 7, 28})
        self.assertEqual(set(scores[scores.family == "ridge"].parameter.astype(int)),
                         {10, 100, 300, 1000, 3000, 10000})
        self.assertEqual(set(scores[scores.family == "lgbm"].parameter),
                         {"7/200", "7/400", "15/200", "15/400", "31/200", "31/400"})
        self.assertEqual(selected["lgbm_leaves"], 15)
        self.assertEqual(selected["lgbm_trees"], 400)
        expected = scores.groupby(["family", "parameter"], sort=False).WAPE.mean()
        self.assertEqual(selected["ridge_alpha"], int(expected["ridge"].idxmin()))
        for (_, plan), group in zip(plans.iterrows(), [calls[i:i + 12] for i in range(0, 72, 12)]):
            for model, train, validation, observed in group:
                self.assertLessEqual(train.date.max(), tuning.VALIDATION_START - pd.Timedelta(days=int(plan.h)))
                self.assertEqual(train.date.min(), plan.train_start)
                expected_days = pd.date_range(plan.train_start, plan.train_end).difference(OUTAGES)
                self.assertEqual(list(sorted(train.date.unique())), list(expected_days))
                self.assertFalse(train.date.isin(OUTAGES).any())
                self.assertEqual(validation.date.nunique(), 31)
                self.assertEqual(len(validation), 62)
                self.assertEqual(observed.index.max(), tuning.VALIDATION_END)
                self.assertTrue((train.log_shift == 1).all())

    def test_post_validation_data_cannot_change_candidates_or_selection(self):
        wide, changed = panel(), panel()
        changed.loc["2023-11-01":] = np.nan
        before, after = [], []
        result_a = self.run_tune(wide, before)
        result_b = self.run_tune(changed, after)
        pd.testing.assert_frame_equal(result_a[0], result_b[0])
        self.assertEqual(result_a[1], result_b[1])
        for a, b in zip(before, after):
            pd.testing.assert_frame_equal(a[1], b[1])
            pd.testing.assert_frame_equal(a[2], b[2])

    def test_insufficient_history_fails_before_fitting(self):
        with self.assertRaisesRegex(ValueError, "Incomplete training"):
            self.run_tune(panel().loc["2023-01-01":], [])

    def test_real_ridge_supports_zero_units_and_origin_perturbation(self):
        # Exercise actual model fitting, rather than only the grid orchestration.
        from e1_transitions import ArmWindow, prepare_arm
        from models import RidgeModel
        wide, changed = panel(), panel()
        h = 7
        window = ArmWindow(tuning.VALIDATION_START, h, 31)
        changed.loc[window.train_end + pd.Timedelta(days=1):] *= 8
        for normalize in (False, True):
            outputs = []
            for counts in (wide, changed):
                train, validation = prepare_arm(counts, window, normalize=normalize)
                first = validation[validation.date == window.first_target]
                prediction = RidgeModel(alpha=100, normalize=normalize).fit(train).predict(first)
                self.assertTrue(np.isfinite(prediction).all())
                self.assertTrue((prediction >= 0).all())
                outputs.append(prediction)
            np.testing.assert_allclose(*outputs, rtol=1e-12)

    def test_saved_outputs_prevent_retuning_before_data_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in tuning.OUTPUT_NAMES:
                path = root / name
                path.write_text("keep", encoding="utf-8")
                with patch.object(tuning, "load_panel") as loader:
                    with self.assertRaisesRegex(FileExistsError, "reuse the saved selection"):
                        tuning.run(root)
                    loader.assert_not_called()
                self.assertEqual(path.read_text(), "keep")
                path.unlink()


if __name__ == "__main__":
    unittest.main()
