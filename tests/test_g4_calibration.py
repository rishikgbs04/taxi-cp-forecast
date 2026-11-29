"""Gate 4 calibration on synthetic data: windows, origins, contrasts, simulation, and its use on saved results."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import e1_transitions as A
import g4_calibration as E
import g4_inference as I
from models import LGBMModel, WeekdayClimatology
from panel import repair_outages

DAYS = pd.Timedelta(days=1)
GROUP = {"z1": "inside", "z2": "adjacent", "z3": "outside", "z4": "outside"}


def noise_arm(rng, scale=(0.10, 0.10, 0.10), n=364):
    """[day, group, (abs error, actual)] with independent days."""
    y = rng.normal(1000, 50, (n, 3))
    return np.stack([np.abs(rng.normal(0, 1, (n, 3))) * 1000 * np.array(scale), y], axis=2)


class DesignTest(unittest.TestCase):
    def test_arms_start_on_sunday_with_matched_weekdays(self):
        for first in E.ARMS.values():
            self.assertEqual(first.day_of_week, 6)
        self.assertEqual(E.target_range(E.ARMS[E.CONTROL])[1], pd.Timestamp("2025-01-04"))
        self.assertEqual(E.target_range(E.ARMS["2025-26"], E.SHORT_DAYS)[1], pd.Timestamp("2026-08-31"))

    def test_no_window_crosses_its_cutoff_and_training_is_equal_length(self):
        for first in E.ARMS.values():
            for h in E.HORIZONS:
                start, end = E.train_range(first, h)
                self.assertEqual(end, first - h * DAYS)
                self.assertEqual((end - start).days + 1, 364)
        self.assertLess(E.target_range(E.ARMS[E.CONTROL])[1], E.ARMS[E.TREATMENT])

    def test_fit_sees_no_label_after_the_first_origin(self):
        wide = pd.DataFrame(100.0, index=pd.date_range("2022-06-01", "2025-01-31"), columns=list(GROUP))
        seen = []

        class Spy(WeekdayClimatology):
            def fit(self, df):
                seen.append((df.date.min(), df.date.max()))
                return super().fit(df)

        first = pd.Timestamp("2024-01-07")
        for h in E.HORIZONS:
            pred = E.predict_arm(E.frames(wide, h), wide, first, h, [(Spy(), "calendar")])
            self.assertEqual(seen[-1], E.train_range(first, h))
            self.assertEqual((pred.date.min(), pred.date.max()), E.target_range(first))
        with self.assertRaises(ValueError):          # an arm that runs out of data must not be shortened silently
            E.predict_arm(E.frames(wide, 1), wide, first + 28 * DAYS, 1, [(Spy(), "calendar")])

    def test_outages_are_dropped_and_zero_days_are_modelled(self):
        wide = pd.DataFrame(0.0, index=pd.date_range("2022-06-01", "2023-12-31"), columns=list(GROUP))
        for f in E.frames(wide, 1).values():
            self.assertFalse(f.date.isin(E.OUTAGES).any())
            self.assertTrue(np.isfinite(f.target.dropna()).all())

    def test_changing_targets_cannot_change_a_frozen_forecast(self):
        rng = np.random.default_rng(0)
        idx = pd.date_range("2022-06-01", "2024-12-31")
        wide = pd.DataFrame(rng.poisson(300, (len(idx), 4)).astype(float), index=idx, columns=list(GROUP))
        first, hp = pd.Timestamp("2024-01-07"), {"ridge_alpha": 10, "lgbm_leaves": 7, "lgbm_trees": 10}
        later = wide.copy()
        later.loc[first:] *= 3
        for h in E.HORIZONS:                 # the first h targets read nothing on or after the first target
            a, b = (E.predict_arm(E.frames(w, h), w, first, h, E.zoo(h, hp), days=h).yhat for w in (wide, later))
            np.testing.assert_allclose(a, b)


class AgreementTest(unittest.TestCase):
    """g4_calibration and e1_transitions were written separately; they must describe the same study."""

    def test_windows_agree(self):
        for h in E.HORIZONS:
            for matched in (False, True):
                for year, w in A.protocol_windows(h, matched).items():
                    first = E.ARMS[f"{year - 1}-{year % 100}"]
                    days = E.SHORT_DAYS if matched or year == 2026 else E.DAYS
                    self.assertEqual((w.train_start, w.train_end), E.train_range(first, h))
                    self.assertEqual((w.first_target, w.target_end), E.target_range(first, days))

    def test_forecasts_agree(self):
        rng, idx = np.random.default_rng(14), pd.date_range("2021-10-01", "2025-01-31")
        wide = pd.DataFrame(rng.poisson(200, (len(idx), 4)).astype(float), index=idx, columns=list(GROUP))
        for h in E.HORIZONS:
            for year in (2023, 2024):                 # 2023 targets and 2024 training include outage days
                first = E.ARMS[f"{year - 1}-{year % 100}"]
                make = lambda: LGBMModel(n_estimators=10, num_leaves=7)
                a = A.fit_arm(wide, A.ArmWindow(first, h), make())
                b = E.predict_arm(E.frames(repair_outages(wide), h), wide, first, h, [(make(), "lags")])
                m = a.merge(b, on=["date", "segment"], suffixes=("_a", "_b"))
                self.assertEqual(len(m), len(a))
                self.assertEqual(len(m), len(b))
                np.testing.assert_allclose(m.yhat_a, m.yhat_b)


class EstimandTest(unittest.TestCase):
    def test_outage_days_keep_their_position_but_contribute_nothing(self):
        dates = pd.date_range("2023-01-08", periods=364)
        pred = pd.DataFrame([(d, u, 100.0, 90.0) for d in dates.difference(E.OUTAGES) for u in GROUP],
                            columns=["date", "segment", "y", "yhat"])
        arr = E.daily_array(pred, GROUP)
        self.assertEqual(arr.shape, (364, 3, 2))
        gone = dates.isin(E.OUTAGES)
        self.assertEqual(gone.sum(), 4)
        self.assertTrue((arr[gone] == 0).all() and (arr[~gone] > 0).all())
        np.testing.assert_allclose(E.arm_wape(arr, np.ones((1, 364))), 0.1)
        with self.assertRaises(ValueError):
            E.daily_array(pred[pred.date != pd.Timestamp("2023-05-01")], GROUP)

    def test_daily_array_matches_direct_wape(self):
        rng = np.random.default_rng(1)
        dates = pd.date_range("2024-01-07", periods=40)
        pred = pd.DataFrame([(d, u) for d in dates for u in GROUP], columns=["date", "segment"])
        pred["y"], pred["yhat"] = rng.uniform(50, 150, len(pred)), rng.uniform(50, 150, len(pred))
        w = E.arm_wape(E.daily_array(pred, GROUP), np.ones((1, 40)))[0]
        for value, keep in zip(w, (list(GROUP), ["z1"], ["z2"], ["z3", "z4"])):
            q = pred[pred.segment.isin(keep)]
            self.assertAlmostEqual(value, (q.yhat - q.y).abs().sum() / q.y.sum())

    def test_contrast_recovers_an_injected_inside_shift(self):
        rng = np.random.default_rng(2)
        c, t = noise_arm(rng), noise_arm(rng)
        t = t.copy()
        t[:, E.IN, 0] += 0.05 * t[:, E.IN, 1]
        point, draws = E.excess(c, t, n_boot=500)
        lo, hi = E.interval(draws[:, 1])
        self.assertTrue(lo < 0.05 < hi and lo > 0)
        lo, hi = E.interval(draws[:, 0])
        self.assertTrue(lo < 0.05 / 3 < hi)
        self.assertAlmostEqual(point[2], 0, delta=0.02)

    def test_identical_arms_give_exactly_zero_point_estimates(self):
        c = noise_arm(np.random.default_rng(3))
        np.testing.assert_allclose(E.excess(c, c, n_boot=50)[0], 0, atol=1e-12)

    def test_arms_are_resampled_independently(self):
        c = noise_arm(np.random.default_rng(3))
        self.assertTrue((E.excess(c, c, n_boot=200)[1].std(axis=0) > 0).all())

    def test_intervals_cover_zero_for_independent_days(self):
        rng, hits = np.random.default_rng(4), []
        for s in range(150):
            _, d = E.excess(noise_arm(rng), noise_arm(rng), block=7, n_boot=400, seed=s)
            lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
            hits.append((lo <= 0) & (hi >= 0))
        self.assertTrue((np.mean(hits, axis=0) > 0.88).all())

    def test_extra_model_axis_gives_the_same_numbers(self):
        rng = np.random.default_rng(5)
        arms = [np.stack([noise_arm(rng), noise_arm(rng)], axis=1) for _ in range(2)]
        point, draws = E.excess(*arms, n_boot=60)
        for m in range(2):
            p, d = E.excess(arms[0][:, m], arms[1][:, m], n_boot=60)
            np.testing.assert_allclose(point[m], p)
            np.testing.assert_allclose(draws[:, m], d)

    def test_resampling_uses_whole_days_in_blocks(self):
        w = E.resample_weights(364, 28, 20, np.random.default_rng(0))
        self.assertTrue((w.sum(axis=1) == 364).all())

    def test_widening_keeps_the_estimate_and_scales_the_interval(self):
        d = np.random.default_rng(6).normal(1, 1, 4000)
        a, b = E.interval(d), E.interval(E.widen(1.0, d, 2.0))
        np.testing.assert_allclose(b - 1, 2 * (a - 1))


class DecisionTest(unittest.TestCase):
    def test_protocol_outcomes(self):
        self.assertEqual(E.decide(0.03, 0.06), "supported")
        self.assertEqual(E.decide(0.005, 0.015), "supported, small")
        self.assertEqual(E.decide(-0.01, 0.015), "not supported")
        self.assertEqual(E.decide(-0.06, -0.01), "not supported")
        self.assertEqual(E.decide(-0.01, 0.05), "cannot tell")
        self.assertEqual(E.decide(-0.05, 0.01), "cannot tell")
        self.assertEqual(E.decide(0.03, 0.06, stopped=True), "cannot tell")

    def test_holm_orders_by_p_value_and_stops_at_the_first_failure(self):
        z = np.random.default_rng(7).normal(0, 1, 4000)
        cells = {n: (m, m + 0.01 * z) for n, m in {"a": 0.0, "b": 0.10, "c": 0.02, "d": 0.005}.items()}
        out = E.holm(cells).set_index("cell")
        self.assertEqual(list(out.index), list("abcd"))
        self.assertEqual(out.decision["b"], "supported")
        # c is significant alone (z = 2) but not at the Holm level, so testing stops there.
        self.assertGreater(out.lo95["c"], 0)
        self.assertEqual(out.decision["c"], "cannot tell")
        width = (out.hi_adj - out.lo_adj) / (out.hi95 - out.lo95)
        self.assertGreater(width["b"], width["c"])
        self.assertAlmostEqual(width["a"], 1.0)

    def test_nothing_is_supported_after_a_failed_cell(self):
        z = np.random.default_rng(12).normal(0, 1, 20000)
        out = E.holm({"first": (2.15, 2.15 + z), "second": (2.10, 2.10 + z)}).set_index("cell")
        self.assertLess(out.lo_adj["first"], 0)          # needs 97.5%, fails
        self.assertGreater(out.lo_adj["second"], 0)      # would pass its own 95% interval
        self.assertEqual(out.decision["second"], "cannot tell")

class SimulationTest(unittest.TestCase):
    def process(self, rho=0.5, models=("Weekday mean", "LightGBM"), seed=13, n=364):
        rng = np.random.default_rng(seed)
        e = np.zeros((n + 300, 3 * len(models)))
        for t in range(1, n + 300):
            e[t] = rho * e[t - 1] + rng.normal(0, 0.1, e.shape[1])
        y = np.exp(rng.normal(7, 0.05, (n, 3)))
        arrays = {m: np.stack([y * 0.08 * np.exp(e[-n:, 3 * i:3 * i + 3]), y], axis=2) for i, m in enumerate(models)}
        return E.error_process(arrays, pd.date_range("2024-01-07", periods=n), n_rep=30)

    def test_correction_of_a_nearly_nonstationary_series_is_capped(self):
        for seed in range(3):
            proc = self.process(rho=0.985, seed=seed)
            for c, u in zip(proc["coef"], proc["uncorrected"]):
                self.assertLessEqual(E.largest_root(c), max(E.MAX_ROOT, E.largest_root(u)) + 1e-9)

    def test_added_shift_appears_in_the_simulated_estimates(self):
        proc, shift = self.process(), 0.05 * (np.array(E.GROUPS) == "inside")
        base, moved = (np.mean([p for p, _ in E.null_sims(proc, 30, n_boot=20, seed=1, shift=q)], axis=0)
                       for q in (0.0, shift))
        np.testing.assert_allclose((moved - base)[:, 1], 0.05, atol=1e-6)
        self.assertTrue(((moved - base)[:, 0] > 0.012).all() and ((moved - base)[:, 0] < 0.021).all())
        c = E.coverage_run(proc, 10, seed=1, shift=0.2)
        c = c.set_index("cell")
        self.assertEqual(c.supported["H1 LightGBM"], 1)
        self.assertTrue(c.supported[["H1 Weekday mean", "H2 Weekday mean"]].isna().all())   # not a primary model
        self.assertTrue(c.coverage95.notna().all())

    def test_calibration_factor_is_the_95th_percentile_and_at_least_one(self):
        half = np.ones((1, 3))                            # draws whose 95% half-width is exactly 1
        draws = np.linspace(-1, 1, 2001)[:, None, None] * half / 0.95
        points = np.linspace(0, 3, 1001)
        for scale, want in ((1.0, 2.85), (0.1, 1.0)):
            with patch.object(E, "null_sims", return_value=[(scale * p * half, draws) for p in points]):
                np.testing.assert_allclose(E.calibrate(None, 1, 0), want, atol=0.02)

    def test_error_process_recovers_level_and_persistence(self):
        rng, n = np.random.default_rng(8), 364
        dates = pd.date_range("2024-01-07", periods=n)
        e = np.zeros((n, 3))
        for t in range(1, n):
            e[t] = 0.6 * e[t - 1] + rng.normal(0, 0.2, 3)
        y = np.exp(rng.normal(7, 0.05, (n, 3)))
        arm = np.stack([y * 0.08 * np.exp(e), y], axis=2)
        proc = E.error_process({"m": arm}, dates)
        x = E.simulate(proc, 50, n, rng)
        z = x[..., 3:] - proc["weekday"][(6 + np.arange(n)) % 7][:, 3:]
        rho = (z[:, 1:] * z[:, :-1]).mean(axis=(0, 1)) / (z ** 2).mean(axis=(0, 1))
        np.testing.assert_allclose(rho, 0.6, atol=0.15)
        self.assertEqual(x.shape, (50, n, 6))
        self.assertAlmostEqual(x[..., 3:].mean(), np.log(0.08), delta=0.15)
        self.assertEqual(E.to_array(x[:1], 1)[0].shape, (n, 1, 3, 2))

    def test_persistence_correction_moves_towards_the_truth_and_stays_stationary(self):
        rng, n, fitted, fixed = np.random.default_rng(11), 364, [], []
        dates = pd.date_range("2024-01-07", periods=n)
        for _ in range(8):
            e = np.zeros((n + 300, 3))
            for t in range(1, n + 300):
                e[t] = 0.9 * e[t - 1] + rng.normal(0, 0.1, 3)
            y = np.exp(rng.normal(7, 0.05, (n, 3)))
            proc = E.error_process({"m": np.stack([y * 0.08 * np.exp(e[-n:]), y], axis=2)}, dates, n_rep=40)
            fitted.append(proc["uncorrected"][3:].sum(axis=1).mean())
            fixed.append(proc["coef"][3:].sum(axis=1).mean())
            self.assertTrue(all(E.largest_root(c) <= E.MAX_ROOT + 1e-9 for c in proc["coef"]))
        self.assertLess(abs(np.mean(fixed) - 0.9), abs(np.mean(fitted) - 0.9))

    def test_largest_root_of_a_known_process(self):
        self.assertAlmostEqual(E.largest_root([0.8, 0.0, 0.0]), 0.8)

    def test_gaps_are_not_bridged(self):
        rng = np.random.default_rng(9)
        dates = pd.date_range("2023-01-08", periods=364).delete([256, 257])
        arm = np.exp(rng.normal(0, 0.1, (362, 3, 2)))
        proc = E.error_process({"m": arm}, dates)
        self.assertLess(len(proc["resid"]), 364 - 28 - 2 - 27)
        self.assertTrue(np.isfinite(proc["coef"]).all())


class ApplyTest(unittest.TestCase):
    def components(self, seed=15):
        rng, out = np.random.default_rng(seed), {}
        models = ["Seasonal naive", "Weekday mean", "LightGBM"]
        for rule in ("inclusive", "nonflex"):
            for h in E.HORIZONS:
                for i, model in enumerate(models):
                    for year in (2023, 2024, 2025):
                        y = rng.uniform(800, 1200, (364, 4))
                        err = y * rng.normal(0.01 * (1 + i) + 0.01 * (year == 2025), 0.08, (364, 4))   # signed: bias differs from WAPE
                        out[rule, h, model, year] = np.stack([y, np.abs(err), err], axis=2).reshape(364, 12)
        return out

    def test_factor_one_reproduces_g4_complete_and_factor_two_doubles_the_spread(self):
        import g4_complete as C
        comp = self.components()
        ones = {(h, m, e): 1.0 for h in E.HORIZONS for m in ("Seasonal naive", "Weekday mean", "LightGBM") for e in ("H1", "H2")}
        rows, primary = E.recalibrate(comp, ones)
        identity = {"comparison": "main", "rule": "inclusive", "h": 1, "model": "LightGBM",
                    "control_year": 2024, "treatment_year": 2025}
        saved, _ = C.infer_pair(comp["inclusive", 1, "LightGBM", 2024], comp["inclusive", 1, "LightGBM", 2025],
                                identity, events=False)
        saved = pd.DataFrame(saved).query("block_days == 28").set_index("metric")
        mine = rows.query("comparison == 'main' and rule == 'inclusive' and h == 1 and model == 'LightGBM'").set_index("metric")
        for metric in ("H1_WAPE", "H2_WAPE"):
            self.assertAlmostEqual(mine.lo_calibrated[metric], saved.lo[metric], places=12)
            self.assertAlmostEqual(mine.hi_plain[metric], saved.hi[metric], places=12)
        self.assertEqual(len(primary), 4)
        twice, _ = E.recalibrate(comp, {k: 2.0 for k in ones})
        width = lambda t, a, b: (t[b] - t[a]).to_numpy()
        np.testing.assert_allclose(width(twice, "lo_calibrated", "hi_calibrated"),
                                   2 * width(rows, "lo_calibrated", "hi_calibrated"), rtol=1e-9)
        np.testing.assert_allclose(twice.estimate, rows.estimate)

    def test_each_estimand_uses_its_own_factor_and_column(self):
        comp = self.components(17)
        models = ("Seasonal naive", "Weekday mean", "LightGBM")
        factors = {(h, m, e): (1.0 if e == "H1" else 4.0) for h in E.HORIZONS for m in models for e in ("H1", "H2")}
        rows, _ = E.recalibrate(comp, factors)
        r = rows.query("comparison == 'main' and rule == 'inclusive' and h == 1 and model == 'LightGBM'").set_index("metric")
        self.assertEqual(r.factor["H1_WAPE"], 1.0)
        self.assertEqual(r.factor["H2_WAPE"], 4.0)
        plain = lambda m: r.hi_plain[m] - r.lo_plain[m]
        self.assertAlmostEqual(r.hi_calibrated["H1_WAPE"] - r.lo_calibrated["H1_WAPE"], plain("H1_WAPE"))
        self.assertAlmostEqual(r.hi_calibrated["H2_WAPE"] - r.lo_calibrated["H2_WAPE"], 4 * plain("H2_WAPE"))
        wape = lambda x, g: x[:, 3 * g + 1].sum() / x[:, 3 * g].sum()   # groups: all, inside, adjacent, outside
        c, t = comp["inclusive", 1, "LightGBM", 2024], comp["inclusive", 1, "LightGBM", 2025]
        self.assertAlmostEqual(r.estimate["H1_WAPE"], wape(t, 0) - wape(c, 0))
        self.assertAlmostEqual(r.estimate["H2_WAPE"], (wape(t, 1) - wape(c, 1)) - (wape(t, 3) - wape(c, 3)))

    def test_wider_intervals_never_create_a_supported_cell(self):
        comp = self.components(16)
        keys = {(h, m, e) for h in E.HORIZONS for m in ("Seasonal naive", "Weekday mean", "LightGBM") for e in ("H1", "H2")}
        narrow, wide = (E.recalibrate(comp, {k: f for k in keys})[0] for f in (1.0, 3.0))
        yes = lambda d: d.str.startswith("supported")
        grew = ~yes(narrow.decision_plain) & yes(wide.decision_calibrated)
        self.assertTrue(yes(narrow.decision_plain).any())
        self.assertFalse(grew.any())

    def test_interpretation_places_h1_next_to_years_without_a_toll(self):
        base = {"h": 1, "block_days": 28, "window": "all", "rule": "inclusive", "model": "LightGBM"}
        con = pd.DataFrame([{**base, "comparison": c, "metric": "H1_WAPE", "estimate": v}
                            for c, v in (("main", 0.011), ("historical_sensitivity", 0.010),
                                         ("post_policy_descriptive", -0.01), ("matched_2024_2025", 9.0))])
        pseudo = pd.DataFrame([{**base, "cutoff": "2023-12-24", "metric": "H1_WAPE", "estimate": 0.012}])
        out = E.interpretation(con, pseudo).set_index(["metric", "model", "rule"])
        row = out.loc[("H1_WAPE", "LightGBM", "inclusive")]
        self.assertEqual(row["2024 to 2025 (H)"], 0.011)
        self.assertEqual(row["2023 to 2024"], 0.010)
        self.assertEqual(row["pseudo 2023-12-24"], 0.012)
        self.assertNotIn(9.0, row.to_numpy())


if __name__ == "__main__":
    unittest.main()
