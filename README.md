# Toll or Bookkeeping? Stress-Testing Taxi Demand Forecasts Across NYC Congestion Pricing

Final project for Machine Learning, NYU Tandon School of Engineering, Fall 2026.
Team: Rishik Gannavarapu, Nitin Mohan, Akarsh Malik.

**Report:** [`docs/final_report.pdf`](docs/final_report.pdf) (NeurIPS 2026 format; LaTeX source in `docs/neurips/`)

## What this project is about

New York started its congestion toll on January 5, 2025. We asked whether taxi demand models trained before the
toll lose accuracy after it, whether the loss is concentrated in the zones the toll affects, and which ways of
updating a model recover it. We compared each model's change in accuracy across go-live with its change across an
ordinary year, using 207.7 million yellow-taxi records from October 2021 to August 2026.

**What we found.** On the trips as recorded, frozen models did get worse in 2025 and retraining helped more than
usual, but the extra error showed up *outside* the toll zone. Almost all of it lines up with a change in how
app-booked Flex Fare trips (TLC `payment_type` 0) were recorded: from go-live until December 2025 many of them had
negative fares and were dropped by standard cleaning. Without Flex Fare trips, the effects are close to zero. A
prediction we wrote down before opening September 2026 (data we had kept aside) held.

| Hypothesis | Result |
|---|---|
| H1: models degrade more across go-live than in an ordinary year | Same size as an ordinary year for lagged LightGBM (+1.09 vs +1.07 pp); large for calendar-only models; gone without Flex Fare |
| H2: degradation is concentrated inside the toll zone | Reversed: outside zones got worse (-5.1 pp) |
| H3: models with recent demand degrade less | Supported; level-normalized lags remove the excess |
| H4: retraining recovers accuracy | About 1.5 pp more gain than in 2024, but only when Flex Fare trips are counted |
| Drift detection | First alarms 48-128 days after go-live |

## Quick start

Python 3.12. The tests need no raw data.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements-lock.txt
for t in tests/test_*.py; do python "$t"; done
bash run_all.sh                        # checkpoint experiments, figures and all tests
```

Results go to `results/tables/` (CSV, Parquet, JSON) and `results/figures/` (PNG). They are committed, so you can
read every number in the report without rerunning anything.

## Reproducing the main results

The main experiments need the raw TLC files (about 3.3 GB, 59 monthly files):

```bash
python src/ingest_tlc.py download --service yellow --start 2021-10 --end 2026-08
python src/ingest_tlc.py build              # writes data/processed/
python src/validate_panel.py                # must print PASS
python src/audit_filters.py                 # cleaning losses by month and payment type
python src/exposure.py                      # zone groups; needs data/geo/taxi_zones.zip from the TLC site
```

Then, in order:

| Step | Command | Time |
|---|---|---|
| Tuning (October 2023) | `python src/g4_tuning.py` | 1-2 min |
| Frozen yearly models (E1, E2) | `python src/g4_transitions.py` | about 30 min |
| Contrasts, intervals, Holm, pseudo-cutoffs | `bash run_gate4.sh` | about 30 min |
| Interval correction | `python src/g4_calibration.py coverage`, then `power`, then `apply` | about 15 min |
| Level vs pattern error | `python src/g5_error_causes.py` | under 1 min |
| Drift detectors (E4) | `python src/g6_drift.py` | under 1 min |
| Adaptation strategies (E3) | `python src/g6_adaptation.py run inclusive 1` (also `inclusive 7`, `nonflex 1`, `nonflex 7`), then `python src/g6_adaptation.py summarize` | about 20 min per run |
| Report figures and PDF | `python src/report_figures.py`, then `python docs/build_report.py` | under 1 min |

The tuning, yearly-model and `run_gate4.sh` steps refuse to overwrite their saved outputs; move the old files first
if you want to rerun them.
The September 2026 check (`src/g8_september.py`) was run once and will not run again.
`docs/build_report.py` needs [Tectonic](https://tectonic-typesetting.github.io) or a TeX distribution with `latexmk`.

## Repository layout

The `g4`/`g5`/`g6`/`g8` prefixes are the stages of our project plan: g4 is the yearly comparison (E1, E2), g5 the
error analysis, g6 adaptation and drift (E3, E4), and g8 the September 2026 holdout check.

| Path | Contents |
|---|---|
| `src/ingest_tlc.py`, `src/validate_panel.py`, `src/audit_filters.py` | Raw TLC files to daily counts under four count rules; validation against published totals; cleaning audit |
| `src/panel.py`, `src/exposure.py` | Daily zone panels (60 units), handling of missing days, inside / adjacent / outside zone groups |
| `src/features.py`, `src/models.py`, `src/evaluate.py` | Features, the model ladder (seasonal naive to LightGBM), metrics and block bootstrap |
| `src/g4_tuning.py`, `src/e1_transitions.py`, `src/g4_transitions.py` | Tuning, yearly windows and the frozen yearly models |
| `src/g4_inference.py`, `src/g4_complete.py`, `src/g4_report.py`, `run_gate4.sh` | H1/H2 contrasts, intervals, Holm decisions, coverage checks, pseudo-cutoffs |
| `src/g4_calibration.py`, `src/coverage_simulation.py` | Coverage simulations and the corrected intervals |
| `src/g5_error_causes.py` | Level vs pattern split of the forecast errors |
| `src/g6_adaptation.py`, `src/g6_drift.py` | Adaptation strategies and drift detectors |
| `src/g8_september.py` | One-time September 2026 check |
| `src/report_figures.py`, `docs/neurips/`, `docs/build_report.py` | Report figures, LaTeX source (official NeurIPS 2026 style) and PDF build |
| `src/experiments.py`, `src/ablations.py`, `src/error_analysis.py`, `src/iterate.py`, `src/event_time.py`, `src/normalization_ablation.py`, `src/anomaly_iteration.py`, `src/origin_sensitivity.py`, `src/figures.py`, `src/report_numbers.py`, `src/data.py` | Checkpoint experiments on three city-wide segments (MVP and investigation checkpoints), run by `run_all.sh` |
| `tests/` | Unit and integration tests, including checks that no model sees data after its forecast date |
| `results/tables/`, `results/figures/` | All saved results |
| `data/external/`, `data/geo/` | Small committed inputs (published aggregates, zone list, MTA boundary). `data/raw`, `data/processed` and `data/holdout` are not committed |

## Documentation

| File | Contents |
|---|---|
| [`docs/final_report.pdf`](docs/final_report.pdf) | Final report, NeurIPS format (source: `docs/neurips/main.tex`) |
| [`docs/protocol.md`](docs/protocol.md) | Evaluation plan, decision rules and a dated log of every change |
| [`docs/g4_frozen_arms.md`](docs/g4_frozen_arms.md), [`docs/g4_interpretation.md`](docs/g4_interpretation.md) | Yearly comparison: method, outputs, and how to read H1 and H2 |
| [`docs/g4_bootstrap_coverage.md`](docs/g4_bootstrap_coverage.md), [`docs/g4_transition_validation.md`](docs/g4_transition_validation.md) | Early coverage check and synthetic tests of the yearly windows |
| [`docs/g5_error_causes.md`](docs/g5_error_causes.md) | Level vs pattern error |
| [`docs/g6_results.md`](docs/g6_results.md) | Adaptation and drift detection |
| [`docs/g8_september_plan.md`](docs/g8_september_plan.md), [`docs/g8_september_results.md`](docs/g8_september_results.md) | September 2026 prediction (written first) and result |
| [`docs/checkpoint_investigation_iteration.md`](docs/checkpoint_investigation_iteration.md), [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md) | November checkpoint and the fixes to its evaluation |
| [`docs/LLM_HANDOFF.md`](docs/LLM_HANDOFF.md) | Handoff notes for contributors: what changed, working rules, remaining work |

## Data and licences

- Trip records: [NYC TLC trip record data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). Field
  definitions follow the TLC yellow-taxi data dictionary of March 18, 2025.
- Congestion zone boundary and zone list: MTA datasets on [data.ny.gov](https://data.ny.gov) (`srxy-5nxn`,
  `yfdc-w5jh`), saved in `data/geo/`.
- `data/external/daily.parquet`, `zone_monthly.parquet` and `zones.parquet` are small published aggregates from the
  MIT-licensed repository
  [SpecialSon2244/nyc-congestion-pricing-taxi-dashboard](https://github.com/SpecialSon2244/nyc-congestion-pricing-taxi-dashboard)
  (licence in `data/external/SOURCE_LICENSE.txt`). Our raw rebuild reproduces them to within 14 trips out of 110.4
  million.
