"""Gate 8: score September 2026 once, as fixed in docs/g8_september_plan.md.

    python src/g8_september.py

Builds all raw months plus the September 2026 holdout into data/holdout/processed (never data/processed), checks that
the build reproduces the existing zone panel to 2026-08-31, runs three Gate 6 strategies from 2026-01-04 for the
inclusive and nonflex rules, and scores 2026-09-01 to 2026-09-30. Refuses to run if results already exist.
"""
import json
import os
import shutil
import sys

import duckdb
import numpy as np
import pandas as pd

import panel
from data import EXTERNAL, RESULTS, ROOT
from features import build_features
from g4_calibration import interval, load_tuned, resample_weights
from g6_adaptation import daily_errors, run_strategy
from ingest_tlc import build

TABLES = RESULTS / "tables"
HOLDOUT = ROOT / "data" / "holdout"
RAW, HOLDOUT_FILE = ROOT / "data" / "raw", HOLDOUT / "yellow_tripdata_2026-09.parquet"
START, SEP_START, SEP_END = pd.Timestamp("2026-01-04"), pd.Timestamp("2026-09-01"), pd.Timestamp("2026-09-30")
RULES, HORIZONS = ("inclusive", "nonflex"), (1, 7)
STRATEGIES = ("frozen", "weekly full retrain", "sliding 52w")
BLOCK, N_BOOT = 7, 2000
CONSISTENT_MAX, CONSISTENT_UPPER, PERSISTENT_LOWER = 0.005, 0.010, 0.005
OUTPUTS = ("g8_september_daily.csv", "g8_september_results.csv", "g8_september_data_check.csv",
           "g8_september_context.csv")


def decide(d, lo, hi):
    """Decision rule fixed in docs/g8_september_plan.md (values are WAPE fractions)."""
    if d < CONSISTENT_MAX and hi < CONSISTENT_UPPER:
        return "consistent with the recording explanation"
    if lo > PERSISTENT_LOWER:
        return "consistent with a persistent effect"
    return "cannot tell"


def gain(daily, rule, strategy, weights=None):
    """WAPE(frozen) - WAPE(strategy) for one rule; with weights, one value per bootstrap draw."""
    f = daily[(daily.rule == rule) & (daily.strategy == "frozen")].sort_values("date")
    s = daily[(daily.rule == rule) & (daily.strategy == strategy)].sort_values("date")
    if not np.array_equal(f.date.to_numpy(), s.date.to_numpy()):
        raise ValueError("strategies must cover the same days")
    if weights is None:
        return (f.ae.sum() - s.ae.sum()) / f.y.sum()
    return (weights @ (f.ae.to_numpy() - s.ae.to_numpy())) / (weights @ f.y.to_numpy())


def difference(daily, strategy, seed=0):
    """D = gain(inclusive) - gain(nonflex), with a block-bootstrap interval; both rules on the same day draws."""
    days = np.sort(daily.date.unique())
    weights = resample_weights(len(days), BLOCK, N_BOOT, np.random.default_rng(seed))
    point = gain(daily, "inclusive", strategy) - gain(daily, "nonflex", strategy)
    draws = gain(daily, "inclusive", strategy, weights) - gain(daily, "nonflex", strategy, weights)
    return point, *interval(draws)


def data_check(raw=None, holdout=None):
    """Flex Fare share of all rows, and share of Flex Fare rows with a negative fare, for three Septembers."""
    raw, holdout, rows = raw or RAW, holdout or HOLDOUT_FILE, []
    for label, path in (("2024-09", raw / "yellow_tripdata_2024-09.parquet"),
                        ("2025-09", raw / "yellow_tripdata_2025-09.parquet"), ("2026-09", holdout)):
        n, flex, neg = duckdb.sql(f"""
            SELECT COUNT(*), SUM((payment_type = 0)::INT), SUM((payment_type = 0 AND fare_amount < 0)::INT)
            FROM read_parquet('{path.as_posix()}')""").fetchall()[0]
        rows.append({"month": label, "rows": n, "flex_share": flex / n, "negative_share_of_flex": neg / max(flex, 1)})
    return pd.DataFrame(rows)


def context(tables=TABLES):
    """Gains in the same calendar month of the Gate 6 runs: September 2024 (frozen 2024-01-07) and 2025 (frozen 2025-01-05)."""
    rows = []
    for rule in RULES:
        for h in HORIZONS:
            d = pd.read_csv(tables / f"g6_adaptation_daily_{rule}_h{h}.csv", parse_dates=["date"])
            d = d[(d.group == "all") & (d.date.dt.month == 9)]
            for year in (2024, 2025):
                q = d[d.date.dt.year == year].assign(rule=rule)
                for strategy in STRATEGIES[1:]:
                    rows.append({"rule": rule, "h": h, "september": year, "strategy": strategy,
                                 "gain": gain(q, rule, strategy)})
    return pd.DataFrame(rows)


def build_holdout_panel():
    """All raw months plus September 2026, built into data/holdout/processed via hard links (no copies)."""
    links, out = HOLDOUT / "raw_links", HOLDOUT / "processed"
    shutil.rmtree(links, ignore_errors=True)
    links.mkdir(parents=True)
    for f in sorted(RAW.glob("yellow_tripdata_*.parquet")) + [HOLDOUT_FILE]:
        os.link(f, links / f.name)
    build(links, out, EXTERNAL / "zones.parquet")
    return out


def check_build(out, selection):
    """Stop unless the new build matches the existing zone panel to 2026-08-31 and the tuned units."""
    old = pd.read_parquet(panel.PROCESSED / "zone_day.parquet")
    new = pd.read_parquet(out / "zone_day.parquet")
    new_before = new[pd.to_datetime(new.date) <= SEP_START - pd.Timedelta(days=1)].reset_index(drop=True)
    pd.testing.assert_frame_equal(old.reset_index(drop=True), new_before)
    panel.PROCESSED = out
    for rule in RULES:
        wide, groups = panel.load_panel(rule, "zone")
        if list(wide.columns) != selection["units"] or groups != selection["exposure_groups"]:
            raise ValueError("units or exposure groups differ from the tuned panel")
        if wide.index.max() != SEP_END:
            raise ValueError("September 2026 is incomplete")


def main():
    if any((TABLES / name).exists() for name in OUTPUTS):
        sys.exit("September 2026 has already been scored; see docs/g8_september_results.md")
    selection = json.loads((TABLES / "g4_selected_hparams.json").read_text())
    out = build_holdout_panel()
    check_build(out, selection)
    hp = load_tuned()
    rows = []
    for rule in RULES:
        wide, group = panel.load_panel(rule, "zone")
        for h in HORIZONS:
            df = panel.drop_outages(build_features(wide, h, use_lags=True, log1p=True))
            for strategy in STRATEGIES:
                pred = run_strategy(strategy, df, wide, h, START, SEP_END, hp)
                pred = pred[pred.date.between(SEP_START, SEP_END)]
                d = daily_errors(pred, group)
                rows.append(d[d.group == "all"].assign(rule=rule, h=h, strategy=strategy))
                print(f"scored {rule} h={h} {strategy}", flush=True)
    daily = pd.concat(rows, ignore_index=True)
    results = []
    for h in HORIZONS:
        for strategy in STRATEGIES[1:]:
            q = daily[daily.h == h]
            point, lo, hi = difference(q, strategy)
            results.append({"h": h, "strategy": strategy, "primary": h == 1 and strategy == "weekly full retrain",
                            "gain_inclusive": gain(q, "inclusive", strategy), "gain_nonflex": gain(q, "nonflex", strategy),
                            "D": point, "lo95": lo, "hi95": hi, "decision": decide(point, lo, hi)})
    daily.to_csv(TABLES / OUTPUTS[0], index=False)
    pd.DataFrame(results).to_csv(TABLES / OUTPUTS[1], index=False)
    data_check().to_csv(TABLES / OUTPUTS[2], index=False)
    context().to_csv(TABLES / OUTPUTS[3], index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(results).to_string(index=False))
    print(pd.read_csv(TABLES / OUTPUTS[2]).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    main()
