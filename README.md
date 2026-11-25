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
in both legacy and fixed-baseline diagnostics. Run `python src/experiments.py --fixed-e1`
for independent baseline settings, saved as `e1_fixed_baseline_*` without changing
legacy tables. `e0_protocol.csv` and `e1_fixed_baseline_protocol.csv` record the
dates and settings. E0 saves corrected selections as `e0_*_origin_safe`;
legacy walk-forward settings remain unchanged. January 2026 is a post-policy diagnostic;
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
| `src/event_time.py`, `src/origin_sensitivity.py` | E2b event-time windows; effect of the frozen-cutoff correction |
| `src/normalization_ablation.py`, `src/anomaly_iteration.py` | E4b lags x normalization; E5b/E6c reference diagnostics and anomaly flags |
| `src/validate_panel.py`, `src/audit_filters.py` | Raw panel vs published aggregates; which cleaning filter drops which rows |
| `src/panel.py`, `src/exposure.py` | Segment, group and zone panels under four count rules; zone exposure groups |
| `src/coverage_simulation.py` | Gate 4 preliminary no-shift bootstrap coverage simulation on pre-policy legacy forecasts |
| `src/e1_transitions.py`, `tests/test_transitions.py` | Gate 4 transition schedules, origin-safe arm fitting and synthetic shift checks |
| `docs/g4_bootstrap_coverage.md` | Simulation design, measured coverage, Monte Carlo uncertainty and scope limits |
| `docs/g4_transition_validation.md` | Transition-window behavior, synthetic results and pending real-data work |
| `src/g4_estimate.py` | Gate 4: October 2023 tuning, interval coverage and calibration, H1/H2 estimates (locked until sign-off) |
| `docs/protocol.md` | Draft E1/E2 evaluation protocol, awaiting team sign-off |
| `docs/LLM_HANDOFF.md` | What changed, rules for coding assistants, remaining work |
| `tests/test_ingest.py` | Smoke test of the ingestion on synthetic TLC-schema files |

Gate 4's preliminary coverage diagnostic is reproducible without raw downloads:

```bash
python src/coverage_simulation.py --simulations 500 --resamples 2000 --seed 20261124
python tests/test_coverage_simulation.py
```

Results are saved as `results/tables/g4_bootstrap_coverage*`. See
[`docs/g4_bootstrap_coverage.md`](docs/g4_bootstrap_coverage.md) for the measured
undercoverage and the distinction between this three-segment simulation and
the pending zone-panel evaluation. Real H1/H2 estimation still requires team sign-off.

Gate 4's transition-window and synthetic-shift checks also run without raw data:

```bash
python src/e1_transitions.py --synthetic-check
python tests/test_transitions.py
```

These write `results/tables/g4_transition_*`. The CLI only runs toy data; the
real transition study remains pending. See
[`docs/g4_transition_validation.md`](docs/g4_transition_validation.md).

## Data

`data/external/daily.parquet`, `zone_monthly.parquet` and `zones.parquet` are small aggregates of the
[NYC TLC yellow-taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
(Jan 2024 – Aug 2026, 110.4M trips after cleaning), taken from the MIT-licensed repository
[SpecialSon2244/nyc-congestion-pricing-taxi-dashboard](https://github.com/SpecialSon2244/nyc-congestion-pricing-taxi-dashboard)
(licence in `data/external/SOURCE_LICENSE.txt`). The CBD zone set (38 taxi zones) is defined there from
which zones' trips pay the CBD fee. To rebuild from raw files and extend history back to 2022:

```bash
python src/ingest_tlc.py download --service yellow --start 2021-10 --end 2026-08
python src/ingest_tlc.py build
python src/validate_panel.py      # must print PASS
python src/audit_filters.py
python src/exposure.py            # needs data/geo/taxi_zones.zip from the TLC site
```
