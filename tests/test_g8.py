"""Gate 8 scoring logic on synthetic data; the September 2026 file is never read here."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import g8_september as G

DAYS = pd.date_range("2026-09-01", "2026-09-30")


def daily(gains, seed=0):
    """Daily pooled errors where frozen has WAPE 0.10 and each rule's retrain is lower by gains[rule]."""
    rng = np.random.default_rng(seed)
    rows = []
    for rule, g in gains.items():
        y = rng.uniform(9000, 11000, len(DAYS))
        for strategy, w in (("frozen", 0.10), ("weekly full retrain", 0.10 - g), ("sliding 52w", 0.10)):
            rows.append(pd.DataFrame({"date": DAYS, "y": y, "ae": y * w, "rule": rule, "strategy": strategy}))
    return pd.concat(rows, ignore_index=True)


class G8Test(unittest.TestCase):
    def test_decision_rule_matches_the_plan(self):
        self.assertEqual(G.decide(0.002, -0.004, 0.009), "consistent with the recording explanation")
        self.assertEqual(G.decide(0.002, -0.004, 0.011), "cannot tell")
        self.assertEqual(G.decide(0.006, 0.001, 0.009), "cannot tell")
        self.assertEqual(G.decide(0.014, 0.006, 0.02), "consistent with a persistent effect")

    def test_gain_and_difference(self):
        d = daily({"inclusive": 0.015, "nonflex": 0.002})
        self.assertAlmostEqual(G.gain(d, "inclusive", "weekly full retrain"), 0.015)
        point, lo, hi = G.difference(d, "weekly full retrain")
        self.assertAlmostEqual(point, 0.013)
        self.assertAlmostEqual(lo, 0.013)                     # constant daily gains: no spread
        self.assertAlmostEqual(G.difference(d, "sliding 52w")[0], 0.0)

    def test_both_rules_are_resampled_on_the_same_days(self):
        rng = np.random.default_rng(3)
        d = daily({"inclusive": 0.0, "nonflex": 0.0})
        noise = rng.normal(0, 0.03, len(DAYS))
        for rule in ("inclusive", "nonflex"):           # identical day-to-day noise in both rules
            m = (d.rule == rule) & (d.strategy == "weekly full retrain")
            d.loc[m, "ae"] = d.loc[m, "y"].to_numpy() * (0.10 + noise)
        d.loc[d.rule == "nonflex", "y"] = d.loc[d.rule == "inclusive", "y"].to_numpy()
        d.loc[d.rule == "nonflex", "ae"] = d.loc[d.rule == "inclusive", "ae"].to_numpy()
        point, lo, hi = G.difference(d, "weekly full retrain")
        self.assertAlmostEqual(point, 0.0)
        self.assertAlmostEqual(hi - lo, 0.0)

    def test_context_reads_september_of_the_gate6_years(self):
        with tempfile.TemporaryDirectory() as t:
            for rule in G.RULES:
                for h in G.HORIZONS:
                    rows = []
                    for year in (2024, 2025):
                        days = pd.date_range(f"{year}-08-25", f"{year}-10-05")
                        for strategy, w in (("frozen", 0.10), ("weekly full retrain", 0.08 if year == 2025 else 0.10),
                                            ("sliding 52w", 0.10)):
                            ae = np.where(days.month == 9, w, 0.5) * 100.0
                            rows.append(pd.DataFrame({"date": days, "group": "all", "y": 100.0, "ae": ae,
                                                      "strategy": strategy}))
                    pd.concat(rows).to_csv(Path(t) / f"g6_adaptation_daily_{rule}_h{h}.csv", index=False)
            c = G.context(Path(t)).set_index(["rule", "h", "september", "strategy"]).gain
        self.assertAlmostEqual(c["inclusive", 1, 2025, "weekly full retrain"], 0.02)
        self.assertAlmostEqual(c["nonflex", 7, 2024, "weekly full retrain"], 0.0)

    def test_check_build_stops_on_any_difference_before_september(self):
        with tempfile.TemporaryDirectory() as t:
            old, new = Path(t) / "old", Path(t) / "new"
            old.mkdir(), new.mkdir()
            base = pd.DataFrame({"date": pd.to_datetime(["2026-08-30", "2026-08-31"]).date,
                                 "PULocationID": [1, 1], "published": [5, 6]})
            base.to_parquet(old / "zone_day.parquet", index=False)
            base.assign(published=[5, 7]).to_parquet(new / "zone_day.parquet", index=False)
            with patch.object(G.panel, "PROCESSED", old), self.assertRaises(AssertionError):
                G.check_build(new, {})

    def test_data_check_counts_flex_rows_and_negative_fares(self):
        with tempfile.TemporaryDirectory() as t:
            raw = Path(t)
            for name, pay, fare in (("yellow_tripdata_2024-09.parquet", [0, 1, 1, 1], [5, 5, 5, 5]),
                                    ("yellow_tripdata_2025-09.parquet", [0, 0, 1, 2], [-5, 5, 5, 5]),
                                    ("sep26.parquet", [0, 0, 0, 1], [5, 5, 5, -5])):
                pd.DataFrame({"payment_type": pay, "fare_amount": fare}).to_parquet(raw / name)
            c = G.data_check(raw, raw / "sep26.parquet").set_index("month")
        self.assertEqual(c.flex_share["2024-09"], 0.25)
        self.assertEqual(c.negative_share_of_flex["2025-09"], 0.5)
        self.assertEqual(c.negative_share_of_flex["2026-09"], 0.0)

    def test_refuses_to_score_twice(self):
        with tempfile.TemporaryDirectory() as t, patch.object(G, "TABLES", Path(t)), \
                patch.object(G, "build_holdout_panel") as build:
            (Path(t) / G.OUTPUTS[1]).write_text("done")
            with self.assertRaises(SystemExit):
                G.main()
            build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
