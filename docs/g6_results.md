# Gate 6: adaptation (E3, H4) and drift detection (E4)

Hypothesis numbers follow the proposal: H4 is explicit adaptation (retraining); drift detection (E4) has no numbered
hypothesis; H3 (implicit adaptation through lags) is answered from the Gate 4 contrasts, see the final report, Section 4.3.

Code: `src/g6_adaptation.py`, `src/g6_drift.py`; tests: `tests/test_g6.py`. Reproduce (raw build and the Gate 4 forecasts
are needed):

```bash
python src/g6_drift.py                                 # under a minute; writes the thresholds adaptation reads
python src/g6_adaptation.py run inclusive 1            # about 20 minutes each; the four runs can go in parallel
python src/g6_adaptation.py run inclusive 7
python src/g6_adaptation.py run nonflex 1
python src/g6_adaptation.py run nonflex 7
python src/g6_adaptation.py summarize
```

## Status
- **Designed after the Gate 4 results were seen** (2026-11-29). The design and tests were committed (`a5b315c`) before
  any Gate 6 model was run on real data. No protocol sign-off covers it.
- The second drift calibration (on 2024) was added after the first drift results were seen. It is marked as such.
- Intervals are 28-day block bootstrap, 2,000 draws, 95%, **not calibrated** (Gate 4 calibration covers H1/H2 only).
  Gains compare two models on the same days, so slow drift affects both; the bootstrap is likely less optimistic here
  than for H1, but this is untested.
- Rules: inclusive (primary) and nonflex (no Flex Fare). Horizons 1 and 7 days. LightGBM with the October 2023 settings.

## E3: does adaptation help more after go-live than in an ordinary year? (H4)
Gain = WAPE(frozen) - WAPE(strategy) on the same days, first 52 weeks of each period. Excess gain = gain from
2025-01-05 minus gain from 2024-01-07. Inclusive rule, 1 day ahead. Source: `g6_adaptation_gains.csv`.

| Strategy | Gain, 2024 | Gain, 2025 | Excess gain (H4), 95% |
|---|---|---|---|
| Weekly full retrain | +0.09 | +1.50 | **+1.42** [+0.97, +1.89] |
| Sliding 52 weeks | -0.13 | +1.46 | **+1.59** [+1.12, +2.10] |
| Policy-aware | +0.09 | +1.44 | **+1.36** [+0.91, +1.84] |
| Drift-triggered | 0.00 | +0.98 | **+0.98** [+0.62, +1.31] |
| Sliding 26 weeks | -2.44 | -0.96 | +1.48 [-0.07, +3.46] |
| Sliding 12 weeks | -2.82 | -1.72 | +1.10 [-0.49, +2.97] |
| Sliding 4 weeks | -3.63 | -2.45 | +1.17 [-0.81, +3.67] |
| Fine-tuned | -2.14 | 0.00 | +2.14 [+1.30, +3.30] |

All values in percentage points of WAPE.

- **In an ordinary year retraining buys nothing.** Full retrain, 52-week window and policy-aware gain about 0 in 2024.
- **In 2025 it buys about 1.5 pp.** The frozen model's error rises over the year (weeks 14-52: 10.3-10.7% against 8.4-9.6%
  in 2024); retrained models stay near ordinary levels (8.4-9.1%). Source: `g6_adaptation_metrics.csv`.
- **The policy indicator adds nothing** beyond plain retraining (+1.44 against +1.50).
- **Short windows hurt in both years.** 4 to 26 weeks of labels are too few for 60 zones; the excess gain is not distinguishable from 0.
- **Fine-tuning's excess gain is misleading.** It hurts in 2024 (-2.14) and only breaks even in 2025.
- **Without Flex Fare the effect disappears.** Nonflex rule, 1 day ahead: excess gain +0.19 [-0.20, +0.50] for full
  retrain, +0.15 [-0.07, +0.43] for 52 weeks. At 7 days ahead the pattern is the same (inclusive full retrain +1.76
  [+1.26, +2.36]; nonflex +0.31 [-0.04, +0.65]).

So H4 holds for recorded demand, but, as with H1 and H2, the extra need to adapt in 2025 comes with the growth in
recorded Flex Fare trips, not with demand that excludes them.

**Recovery time** (`g6_adaptation_recovery.csv`, figure `results/figures/g6_recovery.png`): 4-week WAPE returns within
1 pp of each strategy's own 2024 level after 4-7 weeks for every strategy, frozen included. The early-January spike
recovers by itself; the later divergence (from about week 14) is what retraining fixes. Recovery time does not separate
the strategies and should be reported as descriptive.

## E4: do detectors flag the change, and how often do they cry wolf?
Thresholds: most sensitive setting with no alarm on the 2023 arm. False alarms: 2024 arm. Delay: days from 2025-01-05 to
the first alarm. Alarms on 2024-12-29 to 2025-01-04 (recording change) are counted apart; there were none.
Source: `g6_drift_alarms.csv`. Error detectors at 1 day ahead.

| Detector (what it watches) | Rule | False alarms 2024 | First alarm 2025 | Delay |
|---|---|---|---|---|
| Page-Hinkley (forecast error) | inclusive | 0 | 2025-04-15 | 100 days |
| ADWIN (forecast error) | inclusive | 0 | none | - |
| KS (demand level) | inclusive | 5 | 2025-05-13 | 128 days |
| MMD (zone shares) | inclusive | 2 | 2025-02-22 | 48 days |
| Page-Hinkley | nonflex | 0 | none | - |
| ADWIN | nonflex | 0 | none | - |
| KS | nonflex | 1 | none | - |
| MMD | nonflex | 0 | 2025-08-28 | 235 days |

- **No detector flagged go-live quickly.** The fastest, MMD on zone shares, took 7 weeks; Page-Hinkley took 14.
- **KS and MMD are not specific.** They alarm in 2024 (5 and 2 times) about as often as in 2025 (5 and 3).
- **ADWIN never alarms.** One-day outliers make the value range wide, and its Hoeffding bound scales with that range.
- **Without Flex Fare, almost nothing is flagged in 2025.**
- **Loose thresholds explain part of this.** 2023 was itself a year of large drift (a model trained on 2022 forecasting
  the recovery). Calibrated on 2024 instead (a check added after seeing the results), Page-Hinkley alarms after 61
  days and MMD after 59; nonflex still has no error alarm in 2025.
- At 7 and 28 days ahead, the error detectors raise no alarm in 2024 or 2025 with 2023 thresholds; with 2024 thresholds,
  Page-Hinkley (inclusive) alarms after 82 and 99 days.

So detection is not supported: under thresholds that keep false alarms down, these detectors flag the 2025 change months late,
and mainly through Flex Fare trips.

The drift-triggered strategy above uses these Page-Hinkley thresholds. It refitted on 2025-04-20, 2025-10-26 and
2026-03-01 (inclusive, 1 day ahead) and never in 2024 (`g6_adaptation_fits_inclusive_h1.csv`).

## Limits
- One ordinary year (2024) and one policy year; seasonal spikes (Thanksgiving to New Year) dominate weekly curves.
- Intervals are not calibrated; the excess gain compares two independent years.
- Detector settings beyond the threshold (Page-Hinkley tolerance 0.005, KS/MMD windows of 14 days, ADWIN minimum
  sub-window 7 days) were chosen once, without tuning.
- Fine-tuning settings (25 trees a week on 4 weeks) were chosen once; other settings could do better.
- Horizon 28 and the published and corrected rules were not run for adaptation.
- The TLC yellow-taxi data dictionary dated March 18, 2025 lists `payment_type` 0 = Flex Fare trip (checked
  2026-11-29). It does not say what code 0 meant in earlier years' records.
