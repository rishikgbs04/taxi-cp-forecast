# Taxi demand forecasting across NYC congestion pricing

**Research question.** Can taxi demand models trained before NYC congestion pricing (go-live 5 Jan 2025) still predict demand after it — and what does it take to keep them accurate?

Team: Rishik Gannavarapu, Nitin Mohan, Akarsh Malik.

## Quick start

```bash
pip install -r requirements.txt
bash run_all.sh            # experiments + figures + headline numbers + regression tests
```

Outputs land in `results/tables/` (CSV/Parquet) and `results/figures/` (PNG).
**Final report:** [`docs/final_report.pdf`](docs/final_report.pdf) (source `docs/final_report.md`; rebuild with `python src/report_figures.py` and `python docs/build_report.py`).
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
| `src/g4_inference.py`, `src/g4_complete.py` | H1/H2 contrasts, block-bootstrap intervals, primary Holm bounds, zone coverage and pre-policy pseudo-cutoffs |
| `src/g4_report.py`, `run_gate4.sh` | Reproduce Gate 4 completion tables, findings and scientific figures from saved yearly forecasts |
| `docs/g4_bootstrap_coverage.md` | Simulation design, measured coverage, Monte Carlo uncertainty and scope limits |
| `docs/g4_transition_validation.md` | Transition-window behavior, synthetic results and pending real-data work |
| `docs/g4_frozen_arms.md` | Real-data fitting command, output schemas and interpretation limits |
| `src/g4_calibration.py`, `tests/test_g4_calibration.py` | Zone-panel interval calibration (coverage, power) and its application to the saved Gate 4 contrasts |
| `src/g6_adaptation.py`, `src/g6_drift.py`, `tests/test_g6.py` | Gate 6: adaptation strategies (E3, H4) and drift detectors (E4) |
| `src/g5_error_causes.py`, `tests/test_g5.py` | Gate 5: level vs pattern split of the Gate 4 forecast errors |
| `docs/g5_error_causes.md` | Gate 5 result |
| `src/g8_september.py`, `tests/test_g8.py` | Gate 8: one-time September 2026 check, fixed in advance in `docs/g8_september_plan.md` |
| `docs/g8_september_plan.md`, `docs/g8_september_results.md` | September 2026 prediction (fixed in advance) and result |
| `docs/g6_results.md` | Gate 6 design, results and limits |
| `docs/g4_interpretation.md` | Calibrated primary cells; H1 and H2 next to years without a toll |
| `docs/protocol.md` | E1/E2 evaluation protocol; Gate 4 ran from this draft without team sign-off |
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
the pending zone-panel coverage evaluation. Akarsh's sign-off override is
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
[`docs/g4_frozen_arms.md`](docs/g4_frozen_arms.md).
The full real-data fitting run and saved-output audit passed. All 59 tests
pass, including seven new real-transition tests.

Complete Gate 4 inference and diagnostics from those saved forecasts:

```bash
bash run_gate4.sh
python -m unittest discover -s tests -v
```

The command produces annual and matched descriptive H1/H2 and bias contrasts,
2,000-draw independent-arm intervals with 28-day and 7-day blocks, four-cell
Holm inference, pre-policy zone-panel coverage simulations, and matched annual
pseudo-cutoffs. Windows under 28 days have no intervals. See
`results/tables/g4_findings.txt`, `g4_primary_decisions.csv`, and the
`g4_primary_and_pseudo.png` / `g4_zone_coverage.png` figures. Full methods,
output schemas and qualifications are in
[`docs/g4_frozen_arms.md`](docs/g4_frozen_arms.md#gate-4-completion-inference-and-diagnostics).
The calibration reports measured coverage rather than assuming nominal 95%;
primary decisions remain nominal and must be interpreted with those limits.
Existing completion outputs are preserved. If only figure rendering needs
retrying, run `python src/g4_report.py` after preserving any partial report files.

Akarsh overrode the sign-off prerequisite on November 24, 2026; Rishik and Nitin had
not signed. Coverage limitations still need reporting, and September 2026 remains
reserved for Gate 8.

Zone-panel calibration and interpretation (no refitting; reads the saved forecasts):

```bash
python src/g4_calibration.py coverage   # about 12 min; factors already committed
python src/g4_calibration.py power      # about 3 min
python src/g4_calibration.py apply      # under 1 min; checks it reproduces g4_contrasts.csv first
```

See [`docs/g4_interpretation.md`](docs/g4_interpretation.md): with calibrated intervals weekday mean H1 becomes
"cannot tell"; LightGBM H1 matches an ordinary year; H2 is a Flex Fare effect, not toll exposure.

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
