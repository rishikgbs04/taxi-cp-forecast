# Gate 8: September 2026 result

Scored once on 2026-11-29 with `python src/g8_september.py`, as fixed in [`g8_september_plan.md`](g8_september_plan.md).
The plan was committed and pushed to GitHub before the September file was read (`4ecde87`, 18:39 UTC).

## Run notes
- The build check passed: the new build reproduced the existing zone panel to 2026-08-31 exactly, with the same 60
  units and exposure groups. `data/processed` is unchanged (its hash still matches the Gate 4 tuning source).
- **One bug:** after scoring and saving the daily errors and results, the script stopped in the raw-data check (a
  DuckDB API change). That check and the Gate 6 context table were then run on their own with the fix; nothing was
  rescored and no setting changed. A test for the data check was added.

## Primary result: as predicted
1 day ahead, weekly full retrain, September 1-30, 2026 (`g8_september_results.csv`). Percentage points of WAPE.

| | Gain with Flex Fare (inclusive) | Gain without (nonflex) | D | 95% interval | Decision |
|---|---|---|---|---|---|
| September 2026 | +0.50 | +0.61 | **-0.11** | -0.25 to +0.21 | consistent with the recording explanation |

D is below 0.5 pp and its upper bound below 1.0 pp, the rule set in advance. All secondary cells agree:

| Horizon, strategy | D | 95% interval |
|---|---|---|
| 1 day, sliding 52 weeks | -0.03 | -0.23 to +0.12 |
| 7 days, weekly full retrain | -0.30 | -0.75 to +0.27 |
| 7 days, sliding 52 weeks | +0.42 | +0.06 to +0.64 |

## Same month in earlier years
Gain from weekly full retrain over the frozen model, 1 day ahead (`g8_september_context.csv`):

| September | With Flex Fare | Without | Difference |
|---|---|---|---|
| 2024 (ordinary year) | -0.19 | +0.18 | -0.37 |
| 2025 (first toll year) | +1.97 | -0.09 | +2.06 |
| 2026 | +0.50 | +0.61 | -0.11 |

In September 2025, retraining helped 2 pp more when Flex Fare trips were counted. A year later the gap is gone.

## Data check: as predicted
Raw monthly files (`g8_september_data_check.csv`):

| September | Flex Fare share of all rows | Flex Fare rows with a negative fare |
|---|---|---|
| 2024 | 13.3% | 3.65% |
| 2025 | 25.1% | 16.36% |
| 2026 | 30.7% | 0.01% |

The prediction was under 1% of Flex Fare rows with a negative fare in September 2026; it is 0.01%.

## What this adds
- Flex Fare kept growing (25% to 31% of rows), yet the extra need to retrain when counting Flex Fare trips disappeared.
  It disappeared together with the negative-fare recording problem.
- So the 2025 effect follows the **recording change** more than Flex Fare growth itself, and more than anything that
  would persist from the toll.

## Limits
- One month, 30 days, four 7-day blocks; intervals are wide relative to the effects and not calibrated.
- The 7-day sliding-52-week cell's interval lies above 0 but below 0.5 pp; under the plan it still counts as consistent.
- The test was written after Gates 4-6 had shaped the explanation; it confirms a prediction, it cannot rule out every
  alternative (for example, the toll's effect fading by 2026 at the same time as the recording fix).
