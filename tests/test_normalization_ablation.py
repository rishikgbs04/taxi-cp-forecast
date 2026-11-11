"""Verify demand-information removal, common fit support and contrast direction."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import POLICY_START, SEGMENTS
from models import RidgeModel, LGBMModel
from normalization_ablation import VARIANTS, MechanismFeatureCache, summarize_ablation


def demand():
    dates = pd.date_range("2024-01-01", "2025-05-01")
    level = np.exp(4 + 0.1 * np.sin(np.arange(len(dates)) / 17) + dates.day_of_week * 0.04)
    return pd.DataFrame({segment: level * (i + 1) for i, segment in enumerate(SEGMENTS)}, index=dates)


class NormalizationAblationTest(unittest.TestCase):
    def test_variants_share_rows_and_remove_the_declared_features(self):
        cache = MechanismFeatureCache(demand())
        for h in (1, 7, 28):
            full = cache.get(h, "lags_and_reference")
            for variant, (lags, normalized) in VARIANTS.items():
                frame = cache.get(h, variant)
                pd.testing.assert_frame_equal(frame[["date", "segment"]], full[["date", "segment"]])
                self.assertFalse(frame.isna().any().any())
                for model_class in (RidgeModel, LGBMModel):
                    design = model_class(normalize=normalized)._design(frame)
                    demand_columns = [c for c in design if c.startswith("lag_") or c == "roll28"]
                    self.assertEqual(bool(demand_columns), lags)
                    self.assertNotIn("ref", design)
                    self.assertNotIn("y", design)
                    self.assertNotIn("target", design)
                expected_target = np.log(frame.y) - (frame.ref if normalized else 0)
                np.testing.assert_allclose(frame.target, expected_target)

    def test_reference_only_transmits_level_changes_and_calendar_only_does_not(self):
        wide = demand()
        target = pd.Timestamp("2025-03-15")
        for h in (1, 7, 28):
            origin = target - pd.Timedelta(days=h)
            changed = wide.copy()
            changed.loc[origin - pd.Timedelta(days=6):origin] *= 1.25
            before, after = MechanismFeatureCache(wide), MechanismFeatureCache(changed)
            for variant in ("calendar_only", "reference_only"):
                frame = before.get(h, variant)
                model = RidgeModel(alpha=300, normalize=VARIANTS[variant][1])
                model.fit(frame[frame.date <= POLICY_START - pd.Timedelta(days=h)])
                a = frame[(frame.date == target) & (frame.segment == "inside")]
                b = after.get(h, variant)
                b = b[(b.date == target) & (b.segment == "inside")]
                ratio = model.predict(b) / model.predict(a)
                np.testing.assert_allclose(ratio, 1.25 if variant == "reference_only" else 1,
                                           rtol=1e-12)

    def test_demand_after_the_origin_cannot_change_any_fixed_model_prediction(self):
        wide = demand()
        target = pd.Timestamp("2025-03-15")
        for h in (1, 7, 28):
            changed = wide.copy()
            changed.loc[target - pd.Timedelta(days=h - 1):target] *= 10
            before, after = MechanismFeatureCache(wide), MechanismFeatureCache(changed)
            for variant, (_, normalized) in VARIANTS.items():
                frame = before.get(h, variant)
                model = RidgeModel(alpha=300, normalize=normalized)
                model.fit(frame[frame.date <= POLICY_START - pd.Timedelta(days=h)])
                a = frame[frame.date == target]
                b = after.get(h, variant)
                b = b[b.date == target]
                np.testing.assert_allclose(model.predict(a), model.predict(b), rtol=1e-12)

    def test_contrasts_use_candidate_minus_reference_and_preserve_actuals(self):
        base = pd.DataFrame([
            {"date": date, "segment": segment, "y": 100.0, "strategy": "frozen", "model": "Ridge", "h": 7}
            for date in pd.date_range(POLICY_START, periods=604) for segment in SEGMENTS
        ])
        predictions = pd.concat([base.assign(variant=variant, yhat=100 * ratio)
                                 for variant, ratio in zip(VARIANTS, [1, 1.1, 1.2, 1.05])], ignore_index=True)
        summary, contrasts = summarize_ablation(predictions, n_boot=20)
        self.assertEqual(len(summary), 24)
        effect = contrasts[(contrasts.contrast == "enable normalization with explicit lags") &
                           (contrasts.window == "full follow-up")].iloc[0]
        self.assertAlmostEqual(effect.dWAPE, -0.15)
        self.assertAlmostEqual(effect.dBias, -0.15)
        self.assertAlmostEqual(effect.dWAPE_lo, -0.15)
        bad = predictions.copy()
        bad.loc[0, "y"] = 200
        with self.assertRaisesRegex(ValueError, "identical keys and actuals"):
            summarize_ablation(bad, n_boot=20)


if __name__ == "__main__":
    unittest.main()
