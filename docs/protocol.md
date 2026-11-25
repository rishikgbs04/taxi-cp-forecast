# Evaluation protocol: E1 (degradation) and E2 (spatial concentration)

Status: **draft for team sign-off.** No excess-degradation or exposure-contrast estimate is computed until
all three members agree. After sign-off, every change is dated in the log at the end.

Execution override: Akarsh authorized proceeding without team signatures on
2026-11-24; see the log. The evaluation design below remains unchanged.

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
- Event windows: days 1-7, 8-28, 29-90, 91-364. Windows under 28 days have point estimates only.
- The old 65-day before/after design is a diagnostic: half-widths 4-14 pp.

## Models and tuning
Seasonal naive, weekday mean, calendar Ridge, lagged Ridge, lagged LightGBM and normalized variants. Horizons 1, 7, 28 days.
Zone panels use log1p. Features: original set; holiday-v2 is a sensitivity check because it was chosen on 2025-26 errors.
Tuning: validate on October 2023, training ends October 1, 2023 - h, on the zone panel with the primary rule, averaged over
horizons. Ridge alpha 10, 100, 300, 1000, 3000, 10000; LightGBM leaves 7, 15, 31 and trees 200, 400. One setting for both arms.
The control evaluation starts after the validation month.

## Estimands
- **H1:** WAPE(treatment) - WAPE(control), pooled over units.
- **H2:** H1 inside minus H1 outside, WAPE pooled within group. Adjacent minus outside is secondary.
- Bias is reported next to every WAPE.

**Primary cells:** zone panel, inclusive rule, horizon 1 day, models *weekday mean* (level reference) and
*lagged LightGBM*, for H1 and H2: four cells, Holm-adjusted. Everything else is secondary.

## Uncertainty and decision rule
- Block bootstrap over days, 28-day blocks, 2,000 draws, all units together, arms independent. 7-day blocks as a check.
- Intervals describe day-to-day noise only. With few yearly transitions they cannot describe year-to-year variation,
  so pre-policy pseudo-cutoffs (targets end before 2024-12-29) are shown next to them.
- Equivalence margin: 2 pp. **Supported:** adjusted interval above 0. **Not supported:** interval within ±2 pp, or
  below 0. **Cannot tell:** anything else. Intervals above 0 but inside ±2 pp are "supported, small".
- Measured 95% half-widths, zone panel, inclusive, h = 1 (legacy settings, 1,000 draws): H1 2.9 pp weekday mean,
  1.3 pp LightGBM; H2 1.9 and 1.7 pp. Detectable at 80% power is about 1.4 times these, before Holm.

## Added after seeing data
Not in the proposal: count rules, Flex Fare split, outage repair, exposure share, extra transitions, September 2026.
Tested and dropped: channel-aware forecasting (worse in all six cells, by 0.2-1.1 pp).

## What has already been looked at
- All checkpoint results, including 2025-26 forecast errors by model, zone group and event window.
- Demand growth by channel and group, 2023-2025.
- Monthly-retrain WAPE for 2025 and 2026 on published, corrected, non-flex and flex-only panels.
- For the 2025 arm of the old design: the change in bias and WAPE caused by the count rule.
- Post-minus-pre WAPE spread over 14 pseudo-cutoffs. The latest was 2024-09-29, whose 65-day post window ended 2024-12-02.
- Originally interval widths only for the estimands above. Gate 4 completion now
  computes their point estimates and intervals, with outputs recorded in
  `g4_contrasts.csv` and `g4_primary_decisions.csv`.

## Log
- 2026-11-23: first draft.
- 2026-11-24: Akarsh explicitly overrode the team sign-off prerequisite and authorized proceeding with pending features and real-data experiments. Agreement cells remain unchanged. The evaluation design and September holdout restriction remain in force.
- 2026-11-24: Gate 4 numerical specification: percentile block-bootstrap intervals; Holm two-sided p-values for the four primary cells; simultaneous Holm-compatible directional bounds with alpha/2 allocated to each tail. Zero bounds marked open exclude zero. This avoids interpreting data-ranked marginal intervals as simultaneous confidence bounds. Coverage diagnostics are marginal empirical-null checks and qualify nominal decisions.
- 2026-11-24: Pre-policy annual pseudo-cutoffs use December 24 and December 31, 2023, each matched to an arm beginning 364 days earlier. Earlier cutoffs lack the 55-day rolling-feature warm-up needed for h=28; later annual targets cross December 28, 2024. Dates were selected by history/target availability, not their results. These overlapping diagnostics use the shared October 2023 selection retrospectively and are not independent placebo replications.
