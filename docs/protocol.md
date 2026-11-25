# Evaluation protocol: E1 (degradation) and E2 (spatial concentration)

Status: **draft for team sign-off.** No excess-degradation or exposure-contrast estimate is computed until
all three members agree. After sign-off, every change is dated in the log at the end.

| Member | Read and agreed (date) |
|---|---|
| Rishik | |
| Nitin | |
| Akarsh | |

## Question
Do demand models trained before January 5, 2025 lose more accuracy across that date than across an ordinary
year (H1), and is the loss larger in zones more exposed to the toll (H2)? Claims are predictive, not causal.

## Data
NYC TLC yellow taxi, 2021-10-01 to 2026-08-31, daily pickups. September 2026 is in `data/holdout`: only its
row count and schema have been read. It is scored once, after all choices are locked.

Four count rules, applied identically in every month (`ingest_tlc.RULES`):

| Rule | Definition | Role |
|---|---|---|
| published | fare >= 0 | Matches earlier checkpoints |
| corrected | + unpaired negative-fare Flex Fare rows | Fixes the Jan-Nov 2025 recording loss |
| inclusive | + Flex Fare rows with missing distance | Fixes a loss that is uneven across years |
| nonflex | published without Flex Fare (payment_type 0) | Channel check |

**Primary rule: inclusive.** The others are reported beside it. If conclusions differ across rules, that
difference is the finding.

Known data problems:
- Flex Fare (payment_type 0; TLC dictionary as quoted by a web search. nyc.gov refused an automated download,
  so a team member should confirm it) grew from about 2% of published-rule trips in 2023 to about 20% in 2025.
- Negative-fare Flex Fare rows: 16-19% of Flex Fare rows per quarter in 2025, about 3% in 2024, none in 2026.
  Cause unknown. The rise starts around December 30, 2024, so it overlaps go-live.
- Flex Fare rows with distance below 0.1 mi: 29-36% in 2023 Q3-Q4, about 2-14% per quarter in 2024, about 10% from 2025.
- Rows under 60 seconds outside Flex Fare rise from about 1.3% to 3% from 2025 Q2. Still dropped.
- Recording outages on 2022-09-17/18 and 2023-09-21 to 24. Those days are never fitted or scored; as lag inputs
  they are replaced by the median of the four previous same weekdays.

## Units and exposure
- Zone units: zones with at least 100 published-rule trips a day in 2022; the rest are pooled per group. 60 units.
- Primary groups (`exposure.py`): inside (>= 60% of area in the MTA geofence), adjacent (2-60%, or within 100 ft of
  an inside zone), outside. This gives 37 / 7 / 219 zones.
- Agreement with the official MTA list: 37 of 38. Battery Park is adjacent here; using the MTA list is a sensitivity check.
- Secondary: 2024 share of trips touching the zone (January 1 to December 28, 2024).
- Adjacent is reported separately. Outside is a comparator, not an untreated control.

## Design
| | Control | Treatment |
|---|---|---|
| First target day (Sunday) | 2024-01-07 | 2025-01-05 |
| Evaluation | 364 days | 364 days |
| Training labels | 364 days ending at first target - h | same |

- Sensitivity: 2022→23 from 2023-01-08 (COVID recovery; outage days contribute nothing to either sum).
- Descriptive only: 2025→26 from 2026-01-04, to August 31; other years are also cut to that span.
- Models are frozen. Lagged models may read demand observed up to the origin.
- Event windows: days 1-7, 8-28, 29-90, 91-364. Windows under 28 days have point estimates only; 29-90 uses 7-day
  blocks. Event-window intervals are not calibrated (see below) and are descriptive.
- The old 65-day before/after design is a diagnostic: half-widths 4-14 pp.

## Models and tuning
Seasonal naive, weekday mean, calendar Ridge, lagged Ridge, lagged LightGBM and normalized variants. Horizons 1, 7, 28 days.
Zone panels use log1p. Features: original set; holiday-v2 is a sensitivity check because it was chosen on 2025-26 errors.
Tuning: validate on October 2023, training on the 364 days ending October 1, 2023 - h, on the zone panel with the primary rule, averaged over
horizons. Ridge alpha 10, 100, 300, 1000, 3000, 10000; LightGBM leaves 7, 15, 31 and trees 200, 400. One setting for both arms.
Result: Ridge 10, LightGBM 31 leaves / 400 trees (`g4_tuning.csv`). Both are at a grid edge. A wider grid was checked on the
same month: Ridge is flat below 10, and LightGBM gains at most 0.2 pp of WAPE. The grid was left as written.
The control evaluation starts after the validation month.

## Estimands
- **H1:** WAPE(treatment) - WAPE(control), pooled over units.
- **H2:** H1 inside minus H1 outside, WAPE pooled within group. Adjacent minus outside is secondary.
- Bias is reported next to every WAPE.

**Primary cells:** zone panel, inclusive rule, horizon 1 day, model *lagged LightGBM*, for H1 and H2: two cells,
Holm-adjusted. Everything else is secondary. Weekday mean stays as a secondary level reference, with calibrated intervals.

## Uncertainty and decision rule
- Block bootstrap over days, 28-day blocks, 2,000 draws, all units together, arms independent. 7-day blocks as a check.
- **Calibration.** The plain bootstrap is too narrow. On simulated data without any change (daily error process fitted to
  the 2022-23 and 2023-24 arms, targets to 2024-12-28, 1,000 simulations) its 95% intervals covered zero 44-48% of the
  time for weekday mean and 82-92% for LightGBM. Longer blocks did not fix it. Intervals for 364-day, 28-day-block
  comparisons are therefore widened around the estimate by a fixed factor per model, horizon and estimand
  (`g4_calibration.csv`, the larger of the two years, never below 1). On fresh simulations coverage is then 94-99% for
  LightGBM and 92-94% for weekday mean (`g4_coverage.csv`), and the chance of any false "supported" in the two primary
  cells falls from 5-11% to 2-4%. Other intervals are marked uncalibrated. Factors from the inclusive rule are used for all
  rules, and those from the original features and zone groups for the two sensitivity checks.
- The error process has weekday means and autoregression on 1-, 7- and 28-day means. One year of data understates
  persistence, so the coefficients get a bootstrap bias correction (largest root capped at 0.99).
- **Limits of the calibration.** It depends on this process and on one year at a time. A factor learned on one year gave
  85-99% coverage for LightGBM on the other. If whole years differ at random by 10% in error level, LightGBM H1
  intervals cover only 65-74%; H2 is hardly affected when the year effect is common to all zones.
- With few yearly transitions, year-to-year variation cannot be estimated, so pre-policy pseudo arms are shown next to
  the results: first targets every 28 days from 2023-01-08, 364 target days ending by 2024-12-28. They overlap, so their
  spread understates it.
- Holm: cells are ordered by two-sided bootstrap p-value (from the calibrated draws); the smaller of the two gets the
  97.5% interval and the larger the 95% interval; if the first covers zero, neither can be called different from zero.
- Equivalence margin: 2 pp. **Supported:** adjusted interval above 0. **Not supported:** interval within ±2 pp, or
  below 0. **Cannot tell:** anything else. Intervals above 0 but inside ±2 pp are "supported, small".
- Simulated 95% half-widths after calibration, zone panel, inclusive, h = 1: LightGBM H1 1.3-1.5 pp and H2 2.2-2.3 pp;
  weekday mean H1 12-16 pp and H2 13-18 pp. The first draft gave 2.9 (H1) and 1.9 (H2) for weekday mean, and 1.3 and 1.7
  for LightGBM; those were too narrow.
- Power after Holm (`g4_power.csv`, 300 simulations): a 2 pp H1 shift is found 64-79% of the time and a 3 pp one 95-97%; a
  3 pp H2 shift 70-71% and a 5 pp one 99%. With no change, H1 reaches "not supported" in 41-58% of simulations and H2 in
  3-8%. So H2 can be supported or undecided, but hardly ever shown to be within ±2 pp.

## Added after seeing data
Not in the proposal: count rules, Flex Fare split, outage repair, exposure share, extra transitions, September 2026.
Tested and dropped: channel-aware forecasting (worse in all six cells, by 0.2-1.1 pp).

## What has already been looked at
- All checkpoint results, including 2025-26 forecast errors by model, zone group and event window.
- Demand growth by channel and group, 2023-2025.
- Monthly-retrain WAPE for 2025 and 2026 on published, corrected, non-flex and flex-only panels.
- For the 2025 arm of the old design: the change in bias and WAPE caused by the count rule.
- Post-minus-pre WAPE spread over 14 pseudo-cutoffs. The latest was 2024-09-29, whose 65-day post window ended 2024-12-02.
- Interval widths only, for the estimands above. Not seen: their point estimates.

## Log
- 2026-11-23: first draft.
- 2026-11-24, before sign-off and before any H1 or H2 estimate: coverage simulation run on pre-policy data. Added interval
  calibration, its limits, power, the exact Holm procedure, pseudo-arm definition, event-window blocks and the tuning result
  and training length. Corrected the half-widths of the first draft.
- 2026-11-24, later, still before any estimate: verification found that the simulated errors were less persistent than
  they should be. Added the bias correction and longer burn-in; factors, coverage and power above are from the rerun.
- 2026-11-24, later, still before any estimate: weekday mean moved from primary to secondary on Nitin's decision, for the
  other members to confirm by signing. Reason: calibrated half-widths of 12-18 pp; as a primary cell it found a 10 pp shift
  only 21-32% of the time. This rests on simulations of pre-policy errors, but the checkpoint results for 2025, including
  weekday mean, had already been seen (see above). Coverage and power above are rerun with two cells.
