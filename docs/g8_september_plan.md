# Gate 8: September 2026 check, written before the month is opened

September 2026 is the only data nobody has looked at. Only its row count and schema have been read
(`data/holdout/yellow_tripdata_2026-09.parquet`, 3,876,044 rows). This file fixes the prediction, the test and the
decision rule **before** the month is built or scored. It is scored once, with `python src/g8_september.py`; the result
goes in `docs/g8_september_results.md`, whatever it is.

## Why this test
Gates 4-6 found that 2025's extra forecast error, and the extra gain from retraining in 2025, appear only when Flex
Fare trips are counted (`payment_type` 0). Without them (rule `nonflex`) both are close to zero. Our explanation: 2025
had a change in how Flex Fare trips were recorded (negative-fare rows, 16-19% of Flex Fare rows per quarter, none in
2026) and fast Flex Fare growth, mostly outside the toll zone. The alternative: something about the toll itself keeps
recorded demand moving in ways a frozen model misses.

The two explanations predict different things for September 2026, more than a year and a half after go-live:
- **Recording explanation:** Flex Fare recording is stable in 2026, so retraining should help about as much whether or
  not Flex Fare trips are counted.
- **Persistent explanation:** retraining keeps helping more when Flex Fare trips are counted, by about as much as in
  2025 (1.4 pp more over the first year).

## What is scored
- Models: LightGBM with the October 2023 settings (`g4_selected_hparams.json`). Nothing is refitted on September labels
  that the forecasts are scored on: Gate 6 rules (refit each Sunday on labels up to Sunday minus h).
- Strategies, all started on 2026-01-04 and run to 2026-09-30 with `g6_adaptation.run_strategy`:
  frozen (trained on the 364 days to 2026-01-03), weekly full retrain, sliding 52 weeks.
- Rules: inclusive and nonflex. Horizons: 1 day (primary) and 7 days.
- Scored days: 2026-09-01 to 2026-09-30, pooled over the 60 zone units.
- Gain = WAPE(frozen) - WAPE(weekly full retrain), on the same days.

## Prediction and decision rule (primary: 1 day ahead, weekly full retrain)
**D = gain(inclusive) - gain(nonflex)**, in percentage points of WAPE, with a 95% interval from a block bootstrap over
the 30 days (7-day blocks, 2,000 draws, both rules and both strategies resampled on the same days).

| Outcome | Rule | Reading |
|---|---|---|
| Consistent with the recording explanation | D < 0.5 and upper bound < 1.0 | Predicted |
| Consistent with a persistent effect | lower bound > 0.5 | Not predicted |
| Cannot tell | anything else | One month may be too short |

The thresholds come from Gate 6: in 2025 the difference was about 1.4 pp (inclusive +1.50, nonflex +0.14, first year,
full retrain).

## Secondary, reported but not decisive
- D for 7 days ahead, and for sliding 52 weeks.
- Gains for September 2026 next to the same calendar month in the Gate 6 runs: September 2024 (model frozen
  2024-01-07) and September 2025 (frozen 2025-01-05). Same strategies, read from the saved Gate 6 daily files.
- Data check from the raw files, prediction: **fewer than 1% of Flex Fare rows in September 2026 have a negative fare**,
  against the share in September 2025. Also the Flex Fare share of all rows, September 2024, 2025 and 2026.

## Guard rails
- The September file is built into `data/holdout/processed`, never into `data/processed`, so the committed Gate 4-6
  inputs and their hashes do not change.
- Before scoring, the script checks that the new build reproduces the existing processed zone panel exactly up to
  2026-08-31, and that the 60 units and exposure groups match `g4_selected_hparams.json`. If not, it stops.
- The script refuses to run twice: an existing results file stops it.
- No setting above changes after the first run. If a bug is found, the fix and both results are reported.

Written 2026-11-29, before any September 2026 trip was read.
