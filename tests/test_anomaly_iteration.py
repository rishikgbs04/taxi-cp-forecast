"""Verify flag timing, preservation of raw inputs and error decomposition."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import POLICY_START, SEGMENTS
from features import ANOMALY_FEATURES, build_features, design_matrix
from experiments import FeatureCache
from anomaly_iteration import diagnostics, summarize_iteration


def demand():
    wide = pd.DataFrame(100.0, index=pd.date_range("2024-01-01", "2026-08-31"), columns=SEGMENTS)
    wide.loc["2025-01-20"] = 10.0
    return wide


class AnomalyFlagTest(unittest.TestCase):
    def test_flags_preserve_all_existing_inputs_and_targets(self):
        wide = demand()
        for h in (1, 7, 28):
            original = build_features(wide, h, normalize=True)
            candidate = build_features(wide, h, normalize=True, anomaly_flags=True)
            pd.testing.assert_frame_equal(original, candidate.drop(columns=ANOMALY_FEATURES))
            cache = FeatureCache(wide)
            pd.testing.assert_frame_equal(candidate, cache.get(h, "norm_flags"))
            valid_original = original.dropna()
            valid_candidate = candidate.dropna()
            pd.testing.assert_frame_equal(valid_original[["date", "segment"]], valid_candidate[["date", "segment"]])

    def test_known_anomaly_appears_only_after_the_horizon_delay(self):
        wide = demand()
        for h in (1, 7, 28):
            features = build_features(wide, h, normalize=True, anomaly_flags=True)
            target = pd.Timestamp("2025-01-20") + pd.Timedelta(days=h)
            row = features[(features.date == target) & (features.segment == "inside")].iloc[0]
            self.assertEqual(row.origin_anomaly, 1)
            self.assertAlmostEqual(row.reference_anomaly_fraction, 1 / 7)
            self.assertAlmostEqual(row.lag28_anomaly_fraction, 1 / 28)
            self.assertAlmostEqual(row.reference_log_deviation, np.log(0.1) / 7)
            previous = features[(features.date == target - pd.Timedelta(days=1)) &
                                (features.segment == "inside")].iloc[0]
            self.assertEqual(previous.origin_anomaly, 0)
            self.assertEqual(previous.reference_anomaly_fraction, 0)

    def test_future_demand_and_posthoc_labels_cannot_enter_the_design(self):
        wide = demand()
        target = pd.Timestamp("2025-03-15")
        for h in (1, 7, 28):
            changed = wide.copy()
            changed.loc[target - pd.Timedelta(days=h - 1):] *= 30
            before = build_features(wide, h, normalize=True, anomaly_flags=True)
            after = build_features(changed, h, normalize=True, anomaly_flags=True)
            before, after = before[before.date == target], after[after.date == target]
            for one_hot in (False, True):
                a = design_matrix(before, one_hot, extra=ANOMALY_FEATURES)
                b = design_matrix(after, one_hot, extra=ANOMALY_FEATURES)
                pd.testing.assert_frame_equal(a, b)
                self.assertNotIn("target_anomaly", a)
                self.assertNotIn("condition", a)
            np.testing.assert_allclose(before.ref, after.ref)

    def test_paired_effects_and_condition_shares_reconcile(self):
        wide = demand()
        cache = FeatureCache(wide)
        diagnostic = diagnostics(wide, cache, 7)
        base = cache.get(7, "norm")
        base = base[base.date >= POLICY_START][["date", "segment", "y"]]
        predictions = pd.concat([
            base.assign(variant="holiday_v2", yhat=base.y * 1.2),
            base.assign(variant="holiday_v2_and_flags", yhat=base.y * 1.1),
        ], ignore_index=True).assign(h=7, model="LightGBM", strategy="frozen")
        summary, comparisons, decomposition = summarize_iteration(predictions, diagnostic, n_boot=20)
        self.assertEqual(len(summary), 8)
        self.assertEqual(len(comparisons), 4)
        np.testing.assert_allclose(comparisons.dWAPE, -0.1)
        np.testing.assert_allclose(comparisons.dWAPE_lo, -0.1)
        self.assertEqual(set(comparisons.days), {28, 365, 239, 604})
        for _, group in decomposition.groupby(["variant", "window"]):
            self.assertAlmostEqual(group.observation_share.sum(), 1)
            self.assertAlmostEqual(group.absolute_error_share.sum(), 1)
        for r in summary.itertuples():
            parts = decomposition[(decomposition.variant == r.variant) & (decomposition.window == r.window)]
            self.assertEqual(parts.n.sum(), r.n)
        self.assertEqual(diagnostic.loc[diagnostic.date == "2025-01-20", "condition"].unique().tolist(),
                         ["target anomaly"])


if __name__ == "__main__":
    unittest.main()
