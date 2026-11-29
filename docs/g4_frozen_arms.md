# Gate 4: real-data frozen yearly arms

> **Read with [`g4_interpretation.md`](g4_interpretation.md).** With zone-panel calibrated intervals, weekday mean H1
> changes from "supported" to "cannot tell"; LightGBM H1 matches an ordinary year in size; H2 follows Flex Fare
> recording, not toll exposure. The decisions below are those of record, as run.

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

The subsequent inference implementation is documented in the completion
section below; the preceding scope describes the saved fitting stage.

All 59 tests pass, including seven new real-transition tests.
The real-data run completed all 336 fits and saved 6,693,120 forecast rows and
11,760 metric rows. An independent read-back audit verified every fit's
complete date/unit keys, finite nonnegative counts and predictions, source
actuals, exposure labels and calendar event days. All pooled/exposure full-span
scores in both scopes reconcile with their saved forecasts. The audit also
confirmed the expected rule/model/horizon/year combinations and absence of
duplicate keys.

## Gate 4 completion: inference and diagnostics

With saved yearly forecasts, tuning metadata and the processed zone panel:

```bash
bash run_gate4.sh
python -m unittest discover -s tests -v
```

This runs `src/g4_complete.py` followed by `src/g4_report.py`. It neither
retunes nor refits the saved yearly arms. Only the pre-policy pseudo arms
require new fitting. September 2026 remains locked. Existing completion/report
outputs are rejected; a report-only retry can use `python src/g4_report.py`.

### Contrasts and resampling

`g4_contrasts.csv` covers all four rules, horizons and seven models. Comparisons
are the main 2025-minus-2024 annual contrast, 2024-minus-2023 annual sensitivity,
and matched 240-day 2024-minus-2023, 2025-minus-2024 and 2026-minus-2025 contrasts.
Every comparison has full-span and protocol event-window rows, with pooled
WAPE/bias changes, inside-minus-outside changes and secondary adjacent-minus-outside
changes. Group errors are pooled before dividing by group actuals. Neither
percentage-error averages over zones nor cancellation of absolute errors is used.

Each arm is represented on its complete calendar, including zero denominator
and error contributions at outage positions. Bootstrap draws move days jointly
across all units and components; arm draws are independent. The existing
noncircular moving-block sampler is reused exactly. Primary inference uses
28-day blocks and 2,000 draws, with a separate 7-day-block sensitivity. Bounds
are unadjusted 95% percentile intervals unless marked Holm-compatible.
Windows under 28 calendar days have point estimates only; other short windows
retain a `few_blocks` warning rather than silently disappearing.

### Four-cell adjustment and decisions

`g4_primary_decisions.csv` contains exactly the two primary models × H1/H2
WAPE cells for inclusive zones at h=1, repeated for the two block sensitivities.
Only the main full-year contrast enters these families. Bias, other models,
count rules, horizons, event windows and pseudo-cutoffs remain secondary.

Two-sided Holm-adjusted p-values are reported for each four-cell family.
Confidence bounds use the compatible directional Holm construction with half
the family error budget in each tail. This is deliberately distinct from
putting data-ranked confidence levels on ordinary marginal intervals. It can
be more conservative than the two-sided point-null Holm test.

For each direction, rejected hypotheses have an open bound at zero while some
hypotheses remain; the remaining bounds use the remaining family's local
level. If all reject, conservative equal-weight local bounds are used, clipped
at zero. Combining the two directional families gives nominal simultaneous
95% intervals. An endpoint of zero with `lo_open=True` or `hi_open=True`
excludes zero. See [Strassburger and Bretz's method](https://doi.org/10.1002/sim.3338)
and the [authors' construction and examples](https://mcp-conference.org/2007/presentations/Strassburger_Klaus.pdf).

P-values use percentile sign-tail probabilities with a +1 Monte Carlo correction.
They are approximate bootstrap tests, not exact randomization tests. The
decision rule is applied to compatible bounds: positive intervals are
supported (small when wholly within 2 pp); wholly negative or equivalent
intervals are not supported; other intervals cannot tell. Unadjusted secondary
labels are retained separately and never represented as confirmatory decisions.
Coverage limitations qualify all nominal decisions.

### Zone-panel coverage

`g4_zone_coverage.csv` and `g4_zone_coverage_runs.csv` repeat the empirical-null
simulation for both primary models, all four rules and all three horizons:
24 calibrations. Each uses the corresponding saved 2024 zone forecasts from
January 7 through December 28, before the recording change. Zero-count units
are supported and all 60 zones contribute to daily pooled components.

In each of 500 trials, two independent synthetic 364-day arms are sampled in
28-day circular blocks from the same empirical population. Their population
contrast is exactly zero. Both 28-day and 7-day inference blocks use 2,000
draws. Four marginal metrics are checked: pooled WAPE/bias and
inside-minus-outside WAPE/bias. Wilson intervals quantify Monte Carlo
uncertainty in measured coverage. No block length or method is selected to
improve a disappointing rate.

This measures conditional marginal coverage for a particular empirical-null
generator. It does not validate simultaneous Holm coverage, the other five
models, adjacent contrasts, short event windows or variation across years.
Observed undercoverage must accompany the findings; a completed diagnostic
does not establish nominal calibration for every planned inference.

### Pre-policy pseudo-cutoffs

`g4_pseudo_cutoffs.csv` and `g4_pseudo_protocol.csv` cover December 24 and
December 31, 2023. Each compares matched 364-day arms whose starts differ by
364 days, for both primary models, every rule and every horizon. Training
still spans 364 calendar days ending at first target minus h; outage dates
are never fitted or scored. All target dates end before December 29, 2024.

These are the two weekly cutoffs feasible across all horizons with the
available October 2021 history. The h=28 rolling feature requires 55 warm-up
days. Earlier cutoffs would shorten training or lack features; later targets
would cross the specified pre-recording-change boundary. Dates were chosen
from feasibility constraints rather than observed contrast values.

These adjacent cutoffs overlap heavily. Shared October 2023 tuning also
overlaps their control targets, so they are retrospective sensitivity
diagnostics, not independent prospective null replications. The small number
of feasible yearly transitions cannot identify general year-to-year variation.

### Report artifacts and provenance

`g4_primary_and_pseudo.png` shows main primary intervals and pseudo-cutoffs on
the same percentage-point scales. `g4_zone_coverage.png` shows measured coverage
for every calibrated cell. `g4_findings.txt` summarizes primary decisions,
bias, count-rule comparisons and coverage qualifications directly from tables.
`g4_completion_metadata.json` records settings, seeds, source/selection hashes,
the interval construction and limitations. New result names preserve all
legacy and preliminary diagnostic outputs.

Inference tests check calendar outage slots, complete unit coverage, exact
bootstrap equivalence, independent arms, known shifts, deterministic seeds,
the short-window rule, Holm adjustment, compatible open-zero bounds, decision
boundaries, primary-family isolation, calibration date limits, actual oldest
pseudo-arm feature preparation and preservation of existing outputs.
The locked Python 3.12 environment and full legacy pipeline remain unverified.

### Measured completion and calibration outcome

The complete run produced 25,200 contrast rows, eight primary rows (four cells
per block sensitivity), 96,000 coverage trials and 576 pseudo-contrast rows
from 96 additional pseudo-arm fits. All 70 tests pass. A separate saved-output
audit reconciled scores with the previously saved within-arm metrics, Holm
adjustments with the four-cell families, Wilson intervals with actual trial
counts, and pseudo-arm training/target boundaries. Both figures were rendered
and visually inspected.

For inclusive zones at h=1, measured 28-day marginal WAPE coverage is:

| Model | H1 coverage | H2 coverage |
|---|---|---|
| Weekday mean | 88.4% | 92.6% |
| LightGBM | 90.8% | 90.6% |

All four Monte Carlo upper bounds are below nominal 95%. Across the broader
192 calibrated model/rule/horizon/metric/block cells, 166 have Monte Carlo
upper bounds below 95%; these counts are descriptive, not adjusted tests.
Thus the **coverage validation criterion is not satisfied by this generator**.
The implementation and planned computations are complete, but their nominal
decisions must not be presented as coverage-validated confirmatory evidence.
Changing blocks, intervals or margins to obtain a preferred conclusion is not
part of this change.

The nominal primary result is supported H1 for weekday mean, cannot tell for
LightGBM H1, and not supported H2 for both models. Count-rule comparisons also
differ, especially between inclusive and nonflex; the generated findings
retain those differences. These are qualified predictive results, not causal
claims, and the coverage issue remains explicit for the final report.
