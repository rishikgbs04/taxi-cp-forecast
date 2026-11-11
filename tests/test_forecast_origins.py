"""Ensure frozen and monthly fits cannot see labels after their forecast origin."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiments
from data import POLICY_START, SEGMENTS


class ForecastOriginTest(unittest.TestCase):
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
