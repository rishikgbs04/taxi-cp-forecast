# Gate 4: real-data frozen yearly arms

This implements Gate 4 step 5: forecasts and within-arm scoring. It uses the
already saved October 2023 selection without retuning. H1/H2 contrasts,
bootstrap intervals, Holm adjustment, decisions and pre-policy pseudo-cutoffs
remain separate work. The preliminary bootstrap undercoverage has not been
resolved by fitting these models.

## Reproduction

With the processed TLC panels and `g4_selected_hparams.json` already available:

```bash
python src/g4_transitions.py
python -m unittest discover -s tests -v
```

The runner reads only the processed zone panel, exposure mapping and saved
tuning metadata. It never downloads data, opens the September holdout or
rewrites legacy/synthetic outputs. It rejects a changed source checksum, unit
order or exposure mapping. Existing real-arm outputs cause an error rather
than an overwrite. Forecasts are streamed into a temporary Parquet file;
outputs are published after all fits and summaries succeed. Failed fits clean
up staged files.

## Models and dates

Every count rule (`published`, `corrected`, `nonflex`, `inclusive`) uses the
same units selected from 2022 published counts and the same saved Ridge and
LightGBM settings. All zone features use log1p and the original feature set.
Models are seasonal naive, weekday mean, calendar Ridge, lagged Ridge, lagged
LightGBM, normalized Ridge and normalized LightGBM. Each is fitted once per
rule, horizon and arm, with LightGBM restricted to one worker for local runs.

Horizons are 1, 7 and 28 days. Arm starts are January 8, 2023; January 7, 2024;
January 5, 2025; and January 4, 2026. Training spans 364 calendar days ending
at first target minus horizon. The first three arms have 364 target days;
2026 ends August 31 after 240 days. All earlier arms also have matched
240-day summaries, derived by cropping forecasts without refitting.

Outages are repaired causally as lag inputs and excluded as training/scoring
labels. The 2023 annual arm therefore has four omitted target dates. Event-day
indices retain those calendar positions; later bootstrap inference must insert
zero contributions at the omitted positions instead of compressing time.

The 2023 sensitivity is **retrospective**: its forecasting inputs and training
labels obey the origin cutoff, but the shared October 2023 hyperparameter
selection overlaps its evaluation targets. It is not a prospectively tuned
validation result. The protocol's shared selection and windows are preserved.
The 2026 arm is post-policy and descriptive. Outside exposure zones remain a
comparator; the results support predictive, not causal, interpretations.

## Outputs

All files are under `results/tables/`:

| File | Contents |
|---|---|
| `g4_transition_predictions.parquet` | One row per rule, arm, horizon, model, date and zone unit; actual, forecast, exposure, arm role and calendar event day |
| `g4_transition_metrics.csv` | WAPE, signed bias, MAE, RMSE and row counts by rule/arm/horizon/model, annual or matched descriptive scope, event window and pooled/exposure group |
| `g4_transition_fit_protocol.csv` | Planned training boundaries, last eligible training label, eligible label days/rows, target boundaries, forecast counts, features and shared settings for every fit |
| `g4_transition_fit_metadata.json` | Source and selection checksums, unit/exposure mapping, settings, run counts, environment and interpretation caveats |

Prediction keys are `(rule, arm_year, h, model, date, segment)`. The legacy
column name `segment` identifies a zone unit here, not a trip-end segment.
`exposure` contains the geofence-derived inside/adjacent/outside group.
`event_day` starts at 1 and is based on calendar distance from the first target.
No duplicate prediction set is stored for the matched descriptive comparison.

Metric scopes are `annual` for 2023-2025 and `matched_descriptive` for all four
years. Every scope includes `window=all` plus the disjoint protocol event
windows. Both numerator and denominator exclude outage labels. Absolute errors
are computed per unit before pooling; opposite errors in different zones do
not cancel in WAPE. Bias uses signed errors and is always reported beside it.
These are point metrics without confidence intervals or hypothesis decisions.

## Verification and limits

Regression tests cover all rules/horizons/years with the same settings, one
frozen fit, exact eligible training dates, outage gaps, zero-count units,
matched descriptive truncation, exposure pooling without error cancellation,
invalid selection/unit definitions, preservation of outputs and failed-fit
cleanup. An integration test exercises all seven real models and changes all
demand after the first origin; their first-target forecasts remain unchanged.

Local verification uses Python 3.13.12; the locked Python 3.12 environment and
the full legacy experiment pipeline have not been rerun. Forecasts are ready
for the next Gate 4 inference feature; this implementation does not establish
nominal bootstrap coverage or compute the main policy contrasts.

All 59 tests pass, including seven new real-transition tests.
The real-data run completed all 336 fits and saved 6,693,120 forecast rows and
11,760 metric rows. An independent read-back audit verified every fit's
complete date/unit keys, finite nonnegative counts and predictions, source
actuals, exposure labels and calendar event days. All pooled/exposure full-span
scores in both scopes reconcile with their saved forecasts. The audit also
confirmed the expected rule/model/horizon/year combinations and absence of
duplicate keys.
