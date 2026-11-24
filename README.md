# Taxi demand forecasting across NYC congestion pricing

**Research question.** Can taxi demand models trained before NYC congestion pricing (go-live 5 Jan 2025) still predict demand after it — and what does it take to keep them accurate?

Team: Rishik Gannavarapu, Nitin Mohan, Akarsh Malik.

## Quick start

```bash
pip install -r requirements.txt
bash run_all.sh            # experiments + figures + headline numbers + regression tests
```

Outputs land in `results/tables/` (CSV/Parquet) and `results/figures/` (PNG).
The investigation & iteration checkpoint write-up is in [`docs/checkpoint_investigation_iteration.md`](docs/checkpoint_investigation_iteration.md).

The E0/E1 temporal-protocol correction and its rerun results are documented in
[`docs/evaluation_protocol.md`](docs/evaluation_protocol.md). E0 training ends at
October 1 minus the forecast horizon. E1 freezes at the first pre-window origin
and uses fixed baseline settings independently of E0, so October tuning cannot
leak into earlier placebo comparisons. `e0_protocol.csv` and `e1_protocol.csv`
record the dates and settings. January 2026 is a post-policy diagnostic;
the matched 2023-to-2024 historical control remains pending.

## Layout

| Path | What it does |
|---|---|
| `src/data.py` | Loads daily trips per segment (inside CBD / crossing / outside), defines the policy date and cutoff splits |
| `src/features.py` | Calendar + holiday features; direct h-step lag features; optional level-normalization |
| `src/models.py` | Seasonal naive, weekday mean, Ridge, LightGBM (+ level-normalized and post-policy-flag variants) |
| `src/evaluate.py` | WAPE, bias, MAE, RMSE; moving-block bootstrap CIs (paired when comparing models on one window) |
| `src/experiments.py` | E0 tuning, E1 real vs. placebo cutoffs, E2 walk-forward (frozen vs. retrain), E3 segment breakdowns |
| `src/ablations.py` | E4 leave-one-feature-group-out ablation on the monthly-retrain walk-forward |
| `src/error_analysis.py` | E5 worst days, error by day type (anomaly / holiday / lag-contaminated / ordinary), weekday, residual ACF |
| `src/iterate.py` | E6 fixes from the error analysis (anomaly-robust lags, long-weekend features) and training-window length |
| `src/figures.py`, `src/report_numbers.py` | Figures and headline numbers used in the checkpoint report |
| `src/ingest_tlc.py` | Scale-up: raw TLC Parquet → `daily_segment.parquet` (drop-in) and `zone_hour.parquet` |
| `tests/test_ingest.py` | Smoke test of the ingestion on synthetic TLC-schema files |

## Data

`data/external/daily.parquet`, `zone_monthly.parquet` and `zones.parquet` are small aggregates of the
[NYC TLC yellow-taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
(Jan 2024 – Aug 2026, 110.4M trips after cleaning), taken from the MIT-licensed repository
[SpecialSon2244/nyc-congestion-pricing-taxi-dashboard](https://github.com/SpecialSon2244/nyc-congestion-pricing-taxi-dashboard)
(licence in `data/external/SOURCE_LICENSE.txt`). The CBD zone set (38 taxi zones) is defined there from
which zones' trips pay the CBD fee. To rebuild from raw files and extend history back to 2022:

```bash
python src/ingest_tlc.py download --service yellow --start 2022-01 --end 2026-08
python src/ingest_tlc.py build
# then point src/data.py:load_daily at data/processed/daily_segment.parquet
```
