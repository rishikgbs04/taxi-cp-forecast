"""Gate 6 on synthetic data: drift detectors, calibration, adaptation strategies and their origin safety."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import g6_adaptation as A
import g6_drift as D
from features import build_features
from models import LGBMModel
from panel import OUTAGES, drop_outages

DAY = pd.Timedelta(days=1)
GROUP = {"z1": "inside", "z2": "adjacent", "z3": "outside", "z4": "outside"}
HP = {"lgbm_leaves": 7, "lgbm_trees": 10}
SHORT = {"control": (pd.Timestamp("2024-01-07"), pd.Timestamp("2024-02-03")),
         "treatment": (pd.Timestamp("2025-01-05"), pd.Timestamp("2025-02-15"))}


def panel(seed=0, start="2023-01-01", end="2025-02-28"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end)
    base = np.array([400.0, 200.0, 300.0, 50.0]) * (1 + 0.2 * (idx.dayofweek.to_numpy()[:, None] >= 5))
    return pd.DataFrame(rng.poisson(base), index=idx, columns=list(GROUP), dtype=float)


class DetectorTest(unittest.TestCase):
    def test_page_hinkley_is_quiet_at_its_calibrated_threshold_and_finds_a_shift(self):
        rng = np.random.default_rng(1)
        calm = rng.normal(0, 0.02, 364)
        lam = D.page_hinkley(calm)[1] * 1.0001
        self.assertEqual(D.page_hinkley(calm, D.PH_DELTA, lam)[0], [])
        shifted = np.r_[rng.normal(0, 0.02, 100), rng.normal(0.15, 0.02, 100)]
        alarms = D.page_hinkley(shifted, D.PH_DELTA, lam)[0]
        self.assertTrue(any(100 <= a <= 115 for a in alarms))
        down = np.r_[rng.normal(0, 0.02, 100), rng.normal(-0.15, 0.02, 100)]
        self.assertTrue(D.page_hinkley(down, D.PH_DELTA, lam)[0])

    def test_page_hinkley_starts_again_after_an_alarm(self):
        x = np.r_[np.zeros(50), np.ones(50), np.zeros(50)]
        alarms = D.page_hinkley(x, 0.0, 2.0)[0]
        self.assertGreaterEqual(len(alarms), 2)
        self.assertLessEqual(len(alarms), 6)             # without a restart it would alarm on every later day
        self.assertTrue(alarms[0] >= 50 and any(a >= 100 for a in alarms))

    def test_adwin_finds_a_shift_and_not_noise(self):
        rng = np.random.default_rng(2)
        noise = rng.normal(0, 0.02, 300)
        self.assertEqual(D.adwin(noise, 1e-4, 0.12), [])
        shifted = np.r_[noise[:150], noise[150:] + 0.1]
        alarms = D.adwin(shifted, 1e-4, 0.12)
        self.assertTrue(alarms and 150 <= alarms[0] <= 190)

    def test_mmd_shortcut_matches_full_formula_and_grows_with_a_shift(self):
        rng = np.random.default_rng(3)
        ref, same, moved = rng.normal(0, 1, (80, 5)), rng.normal(0, 1, (14, 5)), rng.normal(1.5, 1, (14, 5))
        bw = D.median_bandwidth(ref)
        k = D.rbf(ref, ref, bw)
        term = (k.sum() - np.trace(k)) / (80 * 79)
        self.assertAlmostEqual(D.mmd2(ref, same, bw), D.mmd2(ref, same, bw, term))
        self.assertGreater(D.mmd2(ref, moved, bw), D.mmd2(ref, same, bw) + 0.1)
        self.assertGreater(D.ks_stat(ref[:, 0], moved[:, 0]), D.ks_stat(ref[:, 0], same[:, 0]))

    def test_inputs_use_only_the_training_year_as_reference(self):
        wide = panel(start="2022-01-01", end="2024-03-31")
        s = D.input_streams(wide, 2023)
        self.assertEqual(len(s["ref_level"]), 364 - len(OUTAGES[(OUTAGES >= "2022-01-09") & (OUTAGES < "2023-01-08")]))
        self.assertEqual(s["level"].index.min(), D.ARMS[2023])
        self.assertEqual(s["ref_days"].max(), D.ARMS[2023] - DAY)
        self.assertEqual(s["ref_days"].min(), D.ARMS[2023] - 364 * DAY)
        self.assertTrue((s["level"].index <= D.arm_end(2023)).all())
        self.assertFalse(s["level"].index.isin(OUTAGES).any())
        np.testing.assert_allclose(s["shares"].sum(axis=1), 1)
        stats = D.window_stats(s)
        self.assertEqual(len(stats), len(s["level"]) - D.WINDOW + 1)
        self.assertEqual(stats.index[0], s["level"].index[D.WINDOW - 1])

    def test_calibration_gives_no_alarm_on_its_own_year_and_alarms_on_a_change(self):
        rng = np.random.default_rng(4)
        days = pd.date_range("2023-01-08", periods=364)
        errors = pd.Series(rng.normal(0, 0.03, 364), index=days)
        stats = pd.DataFrame({"ks": rng.uniform(0.1, 0.3, 351), "mmd": rng.uniform(0, 0.01, 351)}, index=days[13:])
        cal = D.calibrate(errors, stats)
        self.assertTrue(all(len(v) == 0 for v in D.alarms(errors, stats, cal).values()))
        later = pd.Series(np.r_[rng.normal(0, 0.03, 100), rng.normal(0.2, 0.03, 264)], index=days)
        found = D.alarms(later, stats.assign(ks=stats.ks + 0.5), cal)
        self.assertTrue(found["Page-Hinkley"] and found["ADWIN"] and len(found["KS"]) == 1)

    def test_summary_separates_the_recording_change_week_and_measures_delay(self):
        found = {"Page-Hinkley": [pd.Timestamp("2024-12-30"), pd.Timestamp("2024-06-01")],
                 "ADWIN": [pd.Timestamp("2025-01-19")]}
        rows = {(r["detector"], r["arm_year"]): r for y in (2024, 2025) for r in D.summarize(found, y)}
        self.assertEqual(rows["Page-Hinkley", 2024]["alarms"], 1)
        self.assertEqual(rows["Page-Hinkley", 2024]["alarms_recording_change_week"], 1)
        self.assertEqual(rows["ADWIN", 2025]["delay_days"], 14)
        self.assertTrue(np.isnan(rows["ADWIN", 2024]["delay_days"]))


class Spy(LGBMModel):
    """Records the last training label and the first target of each forecast."""
    calls = []

    def fit(self, df):
        Spy.calls.append(("fit", df.date.max()))
        return super().fit(df)

    def predict(self, df, wide=None):
        Spy.calls.append(("predict", df.date.min()))
        return super().predict(df, wide)


class AdaptationTest(unittest.TestCase):
    def frame(self, wide, h):
        return drop_outages(build_features(wide, h, use_lags=True, log1p=True))

    def test_label_ranges_end_by_the_origin_and_have_the_right_length(self):
        sunday = pd.Timestamp("2025-03-02")
        for h in (1, 7):
            for strategy in A.STRATEGIES:
                start, end = A.label_range(strategy, sunday, h)
                self.assertEqual(end, sunday - h * DAY)
                if strategy in A.SLIDING:
                    self.assertEqual((end - start).days + 1, 7 * A.SLIDING[strategy])
        self.assertEqual(A.frozen_range(sunday, 7), (sunday - 370 * DAY, sunday - 7 * DAY))

    def test_every_refit_uses_only_labels_known_at_its_first_forecast(self):
        wide = panel()
        for h in (1, 7):
            df = self.frame(wide, h)
            for strategy in A.STRATEGIES:
                Spy.calls = []
                make = lambda hp, policy=False: Spy(num_leaves=7, n_estimators=5, policy=policy)
                with patch.object(A, "lgbm", make), patch.object(A, "PERIODS", SHORT):
                    A.run_strategy(strategy, df, wide, h, *SHORT["treatment"], HP, ph_lambda=1e-6)
                last_fit = None
                for kind, date in Spy.calls:
                    if kind == "fit":
                        last_fit = date
                    else:
                        self.assertLessEqual(last_fit, date - h * DAY, (strategy, h))

    def test_later_demand_cannot_change_earlier_forecasts(self):
        wide, cut = panel(5), pd.Timestamp("2025-01-25")
        later = wide.copy()
        later.loc[cut:] *= 3
        for strategy in A.STRATEGIES:
            a, b = (A.run_strategy(strategy, self.frame(w, 1), w, 1, *SHORT["treatment"], HP, ph_lambda=1e-6)
                    for w in (wide, later))
            keep = a.date <= cut
            np.testing.assert_allclose(a.yhat[keep], b.yhat[keep], err_msg=strategy)
            self.assertFalse(np.allclose(a.yhat[~keep], b.yhat[~keep]), strategy)

    def test_drift_alarms_use_only_actuals_known_at_the_origin(self):
        wide, cut = panel(9), pd.Timestamp("2025-01-22")           # a Wednesday
        later = wide.copy()
        later.loc[cut:] *= 3
        runs = {}
        for name, w in (("same", wide), ("later", later)):
            log = []
            runs[name] = A.run_strategy("drift-triggered", self.frame(w, 7), w, 7, *SHORT["treatment"], HP,
                                        ph_lambda=0.5, log=log)
            runs[name + " fits"] = [r["sunday"] for r in log]
        keep = runs["same"].date < cut + 7 * DAY                    # targets that cannot see day `cut` at h = 7
        np.testing.assert_allclose(runs["same"].yhat[keep], runs["later"].yhat[keep])
        self.assertEqual(runs["same fits"], [SHORT["treatment"][0]])
        self.assertGreater(len(runs["later fits"]), 1)              # the change is found once it is known

    def test_frozen_fits_once_and_drift_triggered_refits_only_on_an_alarm(self):
        wide = panel(6)
        df = self.frame(wide, 1)
        run = lambda s, lam: A.run_strategy(s, df, wide, 1, *SHORT["treatment"], HP, ph_lambda=lam, log=log)
        log = []
        frozen = run("frozen", 1.0)
        self.assertEqual(len(log), 1)
        log = []
        quiet = run("drift-triggered", np.inf)
        self.assertEqual(len(log), 1)
        np.testing.assert_allclose(quiet.yhat, frozen.yhat)
        log = []
        run("drift-triggered", 1e-9)
        self.assertGreater(len(log), 1)
        self.assertTrue(all((r["train_end"] - r["train_start"]).days + 1 == 364 for r in log[1:]))

    def test_policy_flag_starts_two_weeks_after_go_live(self):
        wide, log = panel(7), []
        A.run_strategy("policy-aware", self.frame(wide, 1), wide, 1, *SHORT["treatment"], HP, log=log)
        flags = {r["sunday"]: r["policy_flag"] for r in log[1:]}
        self.assertFalse(flags[pd.Timestamp("2025-01-12")])
        self.assertTrue(flags[pd.Timestamp("2025-01-26")])

    def test_fine_tuning_adds_trees_to_the_same_model(self):
        wide = panel(8)
        df = self.frame(wide, 1)
        model = A.lgbm(HP).fit(A._clean(A._rows(df, *A.frozen_range(SHORT["treatment"][0], 1))))
        trees = model.m.booster_.num_trees()
        A.fine_tune(model, A._clean(A._rows(df, pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-28"))), HP)
        self.assertEqual(model.m.booster_.num_trees(), trees + A.FINE_TUNE_TREES)

    def test_daily_errors_pool_groups(self):
        pred = pd.DataFrame({"date": pd.Timestamp("2025-01-05"), "segment": list(GROUP),
                             "y": [10.0, 20.0, 30.0, 40.0], "yhat": [12.0, 18.0, 30.0, 44.0]})
        d = A.daily_errors(pred, GROUP).set_index("group")
        self.assertEqual(d.y["all"], 100)
        self.assertEqual(d.ae["all"], 8)
        self.assertEqual(d.error["all"], 4)
        self.assertEqual(d.ae["outside"], 4)

    def test_summary_gain_and_excess_gain(self):
        rows = []
        for period, (start, _) in A.PERIODS.items():
            days = pd.date_range(start, periods=364)
            for strategy in A.STRATEGIES:
                ae = 10.0 if strategy == "frozen" else (8.0 if period == "control" else 6.0)
                for g in ("all", "inside", "adjacent", "outside"):
                    rows.append(pd.DataFrame({"date": days, "group": g, "y": 100.0, "ae": ae, "error": -ae,
                                              "rule": "inclusive", "h": 1, "period": period, "strategy": strategy}))
        with tempfile.TemporaryDirectory() as t, patch.object(A, "TABLES", Path(t)), \
                patch.object(A, "plot", lambda daily: None):
            pd.concat(rows).to_csv(Path(t) / "g6_adaptation_daily_inclusive_h1.csv", index=False)
            A.summarize()
            gains = pd.read_csv(Path(t) / "g6_adaptation_gains.csv").set_index(["strategy", "quantity"])
            rec = pd.read_csv(Path(t) / "g6_adaptation_recovery.csv").set_index("strategy")
        self.assertAlmostEqual(gains.estimate["sliding 4w", "gain, control"], 0.02)
        self.assertAlmostEqual(gains.estimate["sliding 4w", "gain, treatment"], 0.04)
        self.assertAlmostEqual(gains.estimate["sliding 4w", "excess gain (H4)"], 0.02)
        self.assertAlmostEqual(gains.lo95["sliding 4w", "excess gain (H4)"], 0.02)
        self.assertEqual(rec.weeks_to_recover["sliding 4w"], 4)      # earliest possible: first full 4-week window


if __name__ == "__main__":
    unittest.main()
