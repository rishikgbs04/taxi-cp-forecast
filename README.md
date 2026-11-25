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
legacy walk-forward settings remain unchanged. January 2026 is a post-policy diagnostic.
The new Gate 4 yearly-arm forecasts are generated separately by `src/g4_transitions.py`.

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
| `src/g4_tuning.py`, `tests/test_g4_tuning.py` | October 2023 zone-panel tuning with origin-safe training and one shared selection for both arms |
| `src/g4_transitions.py`, `tests/test_g4_transitions.py` | Real-data frozen yearly arms for four rules, with pooled/exposure/event metrics and matched descriptive spans |
| `docs/g4_bootstrap_coverage.md` | Simulation design, measured coverage, Monte Carlo uncertainty and scope limits |
| `docs/g4_transition_validation.md` | Transition-window behavior, synthetic results and pending real-data work |
| `docs/g4_frozen_arms.md` | Real-data fitting command, output schemas and interpretation limits |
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
the pending zone-panel coverage evaluation. The owner's sign-off override is
recorded in `docs/protocol.md`.

Gate 4's transition-window and synthetic-shift checks also run without raw data:

```bash
python src/e1_transitions.py --synthetic-check
python tests/test_transitions.py
```

These write the synthetic `results/tables/g4_transition_*` diagnostics. This
CLI only runs toy data; real fitting uses the separate command below. See
[`docs/g4_transition_validation.md`](docs/g4_transition_validation.md).

Gate 4 tuning uses the inclusive zone panel and the protocol grid:

```bash
python src/ingest_tlc.py download --service yellow --start 2021-10 --end 2026-08
python src/ingest_tlc.py build
python src/g4_tuning.py
python tests/test_g4_tuning.py
```

Tuning validates only on October 1-31, 2023. Each horizon trains on 364 calendar
days ending at October 1 minus h, excluding outage labels. Zone features use
log1p. Each candidate's pooled WAPE is averaged equally over horizons 1/7/28
and the plain/normalized variants, selecting one Ridge alpha and one LightGBM
leaves/trees pair for all later arms. Exact ties follow grid order. The 72
candidate scores, six fit/split records and selection metadata are saved to
`g4_tuning.csv`, `g4_tuning_protocol.csv` and `g4_selected_hparams.json` under
`results/tables/`. Existing tuning outputs cause the command to stop so the
saved selection is reused. Legacy experiment outputs are preserved.

The real-data tuning run is complete. All 52 tests pass, including five new
tuning tests; raw-panel validation reports PASS. Verification used local Python
3.13.12 rather than the locked Python 3.12 environment. The full legacy
experiment pipeline was not rerun.

Fit the real yearly arms using the saved tuning selection:

```bash
python src/g4_transitions.py
python tests/test_g4_transitions.py
```

This fits all seven models for four count rules, three horizons and the
2023/2024/2025/2026 arms, saving zone forecasts, pooled/exposure-group metrics,
event-window metrics and fit provenance. The 2026 descriptive evaluation ends
August 31; matched 240-day summaries for earlier years reuse the same fits.
The runner preserves existing outputs and checks that the data, units and
exposure mapping agree with the saved tuning source. See
[`docs/g4_frozen_arms.md`](docs/g4_frozen_arms.md). H1/H2 contrasts, bootstrap
inference, Holm adjustment and zone-panel coverage calibration remain pending.
The full real-data fitting run and saved-output audit passed. All 59 tests
pass, including seven new real-transition tests.

The project owner explicitly overrode the sign-off prerequisite on November 24,
2026; the pending team signatures no longer block this work. Coverage limitations
still need reporting, and September 2026 remains reserved for Gate 8.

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
