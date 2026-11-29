# Can Taxi Demand Models Trained Before NYC Congestion Pricing Still Predict Demand After It?

**Final report** · Rishik Gannavarapu (bg2960), Nitin Mohan (nm5029), Akarsh Malik (am15764)<br>
Machine Learning · NYU Tandon School of Engineering · Fall 2026 · December 1, 2026<br>
Code: `github.com/rishikgbs04/taxi-cp-forecast` · every number below comes from a committed table in `results/tables/`.

---

## Summary

We asked whether yellow-taxi demand models trained before congestion pricing (go-live January 5, 2025) lose accuracy
after it, where, and what recovers it. On recorded trips, frozen models did lose accuracy in 2025, retraining helped more
than in an ordinary year, and the loss was not concentrated inside the toll zone. Tracing that loss led somewhere we did
not expect: **almost all of it follows one change in how trips were recorded**. In 2025 a large share of app-booked
*Flex Fare* trips (TLC `payment_type` 0) were recorded with negative fares, so standard cleaning removed them. The rows
appeared at go-live and disappeared in December 2025. Without Flex Fare trips, every effect we measured is close to
zero. We then wrote down a prediction for September 2026, a month nobody had looked at, before opening it: if the
recording change explains the 2025 effect, the extra benefit of retraining when Flex Fare trips are counted should be
gone. It was (difference -0.11 pp, 95% interval -0.25 to +0.21).

| Hypothesis (proposal) | Result |
|---|---|
| H1: excess degradation 2024→2025 vs 2023→2024 | Not distinguishable from an ordinary year for lagged LightGBM (+1.09 pp vs +1.07 pp). Large for calendar-only models (+5 to +6 pp). Gone without Flex Fare trips |
| H2: concentrated in toll-zone and boundary zones | **Reversed.** Outside zones got worse (H2 = -5.1 pp); inside zones slightly improved |
| H3: lagged models degrade less than calendar-only models | **Supported.** Recent lags, and especially level-normalized lags, absorb the level shift |
| H4: retraining recovers accuracy | Supported on recorded trips (+1.4 to +1.6 pp more gain than in 2024); not without Flex Fare trips |
| E4: drift detectors flag the change | Not quickly: first alarms 48 to 128 days after go-live, with as many false alarms in 2024 for input-drift tests |

The main lesson for practitioners: **before crediting a policy with a forecasting failure, audit how the data was
recorded around the policy date.** A naive before/after analysis of this dataset would have reported a toll effect.

---

## 1. Problem statement and motivation

On January 5, 2025 New York started the first congestion pricing program in the US: trips into Manhattan below 60th
Street pay a fee ($0.75 per taxi trip). Demand forecasts drive dispatch, driver positioning and planning, and they are
trained on history that a policy may make stale. The policy has an exact date and a geographic boundary, which makes it
a rare natural experiment for distribution shift: one can compare the transition across go-live with an ordinary year,
and exposed zones with less exposed ones.

Guiding question: **do demand models trained before the toll degrade after it more than in an ordinary year, where,
and which updates recover accuracy?** The four hypotheses from our proposal (H1-H4) are in the summary table. The
answer was not obvious: the fee is small, and our November checkpoint found no degradation at the level of three
city-wide segments.

## 2. Related work

Policy studies measure behavior under the toll: speeds inside the zone rose about 11% [1]; rideshare trips fell about
6% [2, 3]; demand changes were spatially uneven [4], using forecasting models to build a no-policy counterfactual.
Taxi-demand forecasting work [5, 6] evaluates models within a stable period. The concept-drift literature catalogs
retraining, windowing and detection [7]; dataset-shift studies compare two-sample tests [8]; WILDS shows real-world
shifts hurt accuracy [9]. Our gap: nobody had tested how operational demand forecasts hold up across this specific,
dated shift. What we add beyond the proposal is a lesson those literatures rarely show on real data: the "shift" a
model sees can be a change in the measurement process at the same date as the policy.

## 3. System design and scope

**Pipeline (all in `src/`).** Raw TLC Parquet (59 monthly yellow-taxi files, October 2021 to August 2026, 207.7M
rows) → month-by-month DuckDB aggregation under four trip-count rules (`ingest_tlc.py`) → validation against the
published aggregates (`validate_panel.py`) → daily zone panels with outage repair (`panel.py`) → zone exposure groups
from the MTA geofence (`exposure.py`) → frozen yearly arms (`g4_transitions.py`) → contrasts, bootstrap and Holm
(`g4_inference.py`, `g4_complete.py`) → calibration (`g4_calibration.py`) → error decomposition (`g5_error_causes.py`)
→ adaptation and drift (`g6_adaptation.py`, `g6_drift.py`) → one-time holdout check (`g8_september.py`).

**Unit of analysis.** Daily pickups for 60 units: zones with at least 100 trips a day in 2022, the rest pooled per
exposure group. Exposure groups: 37 *inside* zones (at least 60% of area in the geofence), 7 *adjacent*, 219
*outside*; our inside list agrees with the official MTA list on 37 of 38 zones (Battery Park differs).

**Models.** Seasonal naive, weekday mean (training-year mean per unit and weekday), Ridge on calendar features only,
lagged Ridge, lagged LightGBM, and level-normalized versions of the last two (lags and target relative to the last
observed week). Horizons 1, 7 and 28 days. Settings tuned once on October 2023: Ridge alpha 10, LightGBM 31 leaves /
400 trees.

**Scope versus the proposal.** The core goal (control-vs-treatment evaluation, slices, three or more adaptation
strategies, two or more drift detectors) was delivered. Several planned pieces were cut or changed; Appendix A lists
every change and why.

## 4. Evaluation pipeline

**Yearly arms.** Each arm trains on the 364 days ending at its first target minus the horizon and is scored, frozen,
on the next 364 days. First targets are Sundays so weekdays line up: 2023-01-08, 2024-01-07 (control),
2025-01-05 (treatment), 2026-01-04 (descriptive, 240 days). Lag features may use demand observed up to each forecast
origin; model parameters never see a later label. Tests change demand after the origin and check that no forecast
moves.

**Estimands.** H1 = WAPE(2024→2025) - WAPE(2023→2024), pooled over units. H2 = H1 inside minus H1 outside. Bias
(signed error / actuals) is reported beside every WAPE.

**Count rules.** The same trips counted four ways, applied identically in every month:

| Rule | Counts | Why |
|---|---|---|
| published | fare ≥ 0 (as in public aggregates) | matches earlier work |
| corrected | + negative-fare Flex Fare rows with no matching positive row | undoes the 2025 recording loss |
| inclusive (primary) | + Flex Fare rows with missing distance | undoes a second, uneven loss |
| nonflex | published without Flex Fare | channel check |

**Uncertainty.** Block bootstrap over days (28-day blocks, 2,000 draws, all units resampled together, arms
independent), Holm across the primary cells, a ±2 pp margin for "no meaningful difference". Because one yearly
transition cannot show year-to-year variation, two pre-policy pseudo-cutoffs (December 24 and 31, 2023) and the
2022→2023 transition are shown beside every estimate. We tested the intervals themselves (Section 6.3).

**Baselines and slices.** Seasonal naive and weekday mean are the floor; slices are exposure group, count rule,
horizon, event window (days 1-7, 8-28, 29-90, 91-364) and model family.

## 5. Experiments and results

Each experiment answers one question. Our gates numbered the work; the hypotheses below are the proposal's.

### 5.1 Data audit (does the data mean the same thing every year?)

Our checkpoint used a published daily aggregate. Rebuilding from raw files reproduced it to 14 trips in 110.4 million
(worst day-segment cell 0.0027%), so the pipeline was right, but auditing each cleaning filter by payment type showed
three problems (Figure 1):

- **Flex Fare grew fast and unevenly**: 2-5% of rows in 2023, a jump to about 12% between January and March 2024,
  and 25% in September 2025. Its growth over January 5 - August 31, 2025 explains essentially all recorded growth:
  +13.0% overall, -0.1% without Flex Fare.
- **Negative-fare Flex Fare rows appeared at go-live**: from about 3% of Flex Fare rows in late 2024 to 16-19% per
  quarter in 2025 (34% in November 2025), then 0% from December 2025. The usual `fare_amount >= 0` filter silently
  drops them. We do not know why they exist; the timing coincides with the toll's start.
- **Recording outages**: 2022-09-17/18 and 2023-09-21 to 24 have almost no non-Flex trips. These days are never fitted
  or scored; as lag inputs they are replaced by the median of the four previous same weekdays.

The TLC data dictionary (March 18, 2025) confirms `payment_type` 0 = Flex Fare trip. It does not say what code 0 meant
before.

![Figure 1](../results/figures/report_flex_recording.png)
*Figure 1. Share of yellow-taxi rows that are Flex Fare, and share of Flex Fare rows with a negative fare, by month.
Stars: September 2026, read once at the end (Section 5.6).*

### 5.2 H1 and H2: did models degrade more across go-live, and where?

Inclusive rule, 1 day ahead (`g4_contrasts.csv`, `g4_primary_decisions.csv`). Primary cells, as run:

| Cell | Estimate | Decision (Holm) | Same quantity, 2023→2024 | Pseudo-cutoffs |
|---|---|---|---|---|
| LightGBM, H1 | +1.09 pp | cannot tell | +1.07 | +1.08, +1.14 |
| LightGBM, H2 | -5.09 pp | not supported | -0.30 | -0.32, -0.28 |
| Weekday mean, H1 | +5.15 pp | supported (see 6.3) | +1.91 | +2.09, +1.95 |
| Weekday mean, H2 | -8.36 pp | not supported | -2.64 | -2.43, -2.56 |

- **H1 is the size of an ordinary year for LightGBM.** Its error grows by about 1 pp every year (8.1% → 9.2% → 10.3%
  in the 2023, 2024, 2025 arms); 2025 is no exception.
- **H2 has the wrong sign.** Forecasts degraded more *outside* the toll zone.
- **Both follow the count rule** (Figure 2). They grow as more Flex Fare rows are counted and nearly vanish without
  them (nonflex: H1 -0.52, H2 -0.34). The pattern reverses in 2026 (H2 +4.62 for 2025→2026).
- **No choice of setting changes this** (Figure 3). Across all 84 rule × horizon × model settings, H2 is never
  positive with an interval above zero (largest estimate +0.42 pp), and every setting with a clearly positive H1
  counts Flex Fare trips (largest nonflex H1: +0.12 pp).

![Figure 2](../results/figures/report_by_rule.png)
*Figure 2. H1 and H2 for LightGBM by count rule (red), next to transitions without a toll (grey).*

![Figure 3](../results/figures/report_spec_curve.png)
*Figure 3. All 84 settings, sorted, with plain 95% bootstrap intervals, coloured by count rule.*

### 5.3 H3: do lagged models absorb the shift that calendar-only models miss?

H1 by model, inclusive rule, 1 day ahead:

| Model | 2024→2025 (H1) | 2023→2024 | Without Flex Fare (H1) |
|---|---|---|---|
| Ridge, calendar only | **+6.13** [+3.77, +8.17] | -0.48 | +0.05 |
| Weekday mean | **+5.15** [+2.39, +8.34] | +1.91 | -0.16 |
| Lagged Ridge | +0.93 [-0.07, +1.83] | +0.63 | -0.21 |
| Lagged LightGBM | +1.09 [+0.00, +2.04] | +1.07 | -0.52 |
| Ridge, level-normalized | -0.30 [-1.23, +0.47] | +0.43 | -0.30 |
| LightGBM, level-normalized | -0.24 [-1.10, +0.52] | +1.09 | -0.26 |

H3 is supported: models without recent demand degrade by 5-6 pp more in 2025 than lagged models do, and normalizing
lags to the last observed week removes the excess entirely. The 2025 change behaves like a **level shift**, which
recent observations reveal. Again, without Flex Fare trips there is nothing to absorb.

### 5.4 Error causes: what kind of error grew? (Gate 5)

We split each frozen forecast's error into a *level* part (a unit forecast too high or low over a month) and a
*pattern* part (what is left after matching each unit's monthly total) (Figure 4, `g5_error_changes.csv`).

- In the ordinary 2023→2024 transition, the +1.07 pp was almost all pattern (+1.01), spread evenly across groups.
- In 2024→2025, the same-sized +1.09 pp was mostly level (+0.74), with forecasts 2.3 pp too low overall and **7.7 pp
  too low outside the zone**, where WAPE rose 4.7 pp. Inside zones improved slightly (-0.37).
- Without Flex Fare there was no level change (-0.04).

So "same size as an ordinary year" hides a different failure: an under-forecast of recorded trips outside the zone.

![Figure 4](../results/figures/report_level_pattern.png)
*Figure 4. Change in WAPE split into level and pattern parts, by exposure group.*

### 5.5 H4 and drift detection: what recovers accuracy, and is the change detectable? (Gate 6)

**Adaptation (H4).** Eight LightGBM strategies, refitted each Sunday with labels up to Sunday minus the horizon:
frozen, weekly full retrain, sliding 4/12/26/52 weeks, policy-aware (post-policy indicator), drift-triggered and
fine-tuned. Excess gain = gain over frozen in 2025 minus gain over frozen in 2024 (`g6_adaptation_gains.csv`):

| Strategy (inclusive, 1 day) | Gain 2024 | Gain 2025 | Excess gain, 95% |
|---|---|---|---|
| Weekly full retrain | +0.09 | +1.50 | +1.42 [+0.97, +1.89] |
| Sliding 52 weeks | -0.13 | +1.46 | +1.59 [+1.12, +2.10] |
| Policy-aware | +0.09 | +1.44 | +1.36 [+0.91, +1.84] |
| Drift-triggered | 0.00 | +0.98 | +0.98 [+0.62, +1.31] |
| Sliding 4 / 12 / 26 weeks | -3.6 / -2.8 / -2.4 | -2.5 / -1.7 / -1.0 | not distinguishable from 0 |
| Fine-tuned (25 trees a week) | -2.14 | 0.00 | +2.14, only because it hurts less |

Retraining buys nothing in an ordinary year and about 1.5 pp in 2025; the policy indicator adds nothing over plain
retraining; short windows lose seasonality. Without Flex Fare the excess gain is +0.19 [-0.20, +0.50]. Recovery time
does not separate strategies: every strategy, frozen included, returns within 1 pp of its own 2024 level 4-7 weeks
after go-live; the gap that retraining fixes opens later in the year.

**Drift detection.** Page-Hinkley and ADWIN on daily forecast error; KS on weekday-adjusted demand level; MMD on zone
trip shares. Thresholds were the most sensitive that raise no alarm in 2023 (`g6_drift_alarms.csv`):

| Detector | False alarms 2024 | First alarm after go-live | Without Flex Fare |
|---|---|---|---|
| Page-Hinkley (error) | 0 | 100 days | no alarm in 2025 |
| ADWIN (error) | 0 | none | none |
| KS (demand level) | 5 | 128 days | none in 2025 |
| MMD (zone shares) | 2 | 48 days | 235 days |

No detector flagged the change quickly, and input-drift tests alarmed about as often in 2024 as in 2025. 2023 itself
drifted heavily, which makes these thresholds loose; recalibrated on 2024 (a check we added after seeing this), the
delays are still about two months.

### 5.6 September 2026: a prediction written before the data was opened (Gate 8)

By November 29 the 2025 effect had a candidate explanation, so we tested it on the only untouched data. Before reading
September 2026 we committed and pushed (`4ecde87`) a prediction and a decision rule: if the recording change explains
the 2025 effect, then D = (retraining gain with Flex Fare) - (gain without) should be below 0.5 pp with an upper bound
below 1.0 pp; a persistent effect would give a lower bound above 0.5 pp.

| September | Gain, with Flex Fare | Gain, without | D |
|---|---|---|---|
| 2024 | -0.19 | +0.18 | -0.37 |
| 2025 | +1.97 | -0.09 | +2.06 |
| 2026 | +0.50 | +0.61 | **-0.11** [-0.25, +0.21] |

**Consistent with the recording explanation**, as were all three secondary cells. The data check also matched:
negative-fare Flex Fare rows were 16.36% in September 2025 and 0.01% in September 2026, while Flex Fare kept growing
(25.1% → 30.7% of rows). The 2025 effect follows the recording problem, not Flex Fare growth and not a lasting toll
effect on demand.

## 6. Investigation and iteration

### 6.1 How the finding emerged

1. **Checkpoint (November 11):** on three city-wide segments, error *fell* after go-live, and placebo cutoffs did the
   same. The 65-day before/after window was dominated by the holidays. Lesson: compare years, not windows.
2. **Scaling up (Gates 1-3):** rebuilding from raw files to reach zones and an extra control year exposed the Flex Fare
   recording problem. We added count rules instead of picking one, so the analysis could show whether conclusions
   depend on recording.
3. **Gate 4:** H2 came out reversed and H1 tracked the count rule (Section 5.2).
4. **Gate 5:** the error that grew was a level error outside the zone, absent without Flex Fare.
5. **Gate 6:** retraining helped only with Flex Fare counted; detectors mostly saw Flex Fare.
6. **Gate 8:** the one prediction we could test on unseen data held.

### 6.2 What we tried that did not work

| Attempt | Outcome |
|---|---|
| 65-day before/after design (checkpoint) | Measured holiday difficulty; 95% half-widths of 4-14 pp. Kept as a diagnostic only |
| Cleaning anomalous days out of lag inputs (checkpoint) | Worse at 1 day ahead (+0.34 pp LightGBM): a storm's low lag is real information |
| Forecasting Flex Fare and other trips separately and adding them | Worse in all six cells tested, by 0.2-1.1 pp. Dropped |
| Post-policy indicator | Adds nothing over retraining (checkpoint and Gate 6) |
| Short training windows (4-26 weeks) | Worse in both years: too little data to learn seasonality |
| Fine-tuning a frozen LightGBM with a few trees a week | Hurts in an ordinary year (-2.1 pp) |
| ADWIN | Never alarms: one-day outliers widen its bound |
| Plain block-bootstrap intervals | Too narrow (Section 6.3) |
| Our first calibration | Itself too narrow: least squares understated how long errors persist; fixed with a bias correction |

### 6.3 Checking our own uncertainty

We simulated years with no change from the pre-policy error process (weekday means plus autoregression on 1-, 7- and
28-day means, with a bias correction). Plain 95% intervals covered zero only **44-48% of the time for weekday mean**
and 82-92% for LightGBM; longer blocks did not fix it. A frozen level model's error drifts slowly, which 28-day blocks
cannot see. A teammate's independent check that resampled 28-day pieces of 2024 found 88-93%; it removes that slow
drift, so it is more optimistic. Widening intervals by a fixed factor per cell (3.0 for weekday mean H1, 1.2 for
LightGBM H1, set before any estimate existed) restores 92-99% coverage. With calibrated intervals the only primary
decision that changes is **weekday mean H1: from "supported" to "cannot tell"** (calibrated Holm bounds -5.75 to
+16.57 pp). Even calibrated intervals cannot cover year-to-year variation: if whole years differ at random by 10% in
error level, LightGBM H1 coverage falls to 65-74%.

### 6.4 Assumptions that turned out wrong or incomplete

| Proposal assumption | What we found |
|---|---|
| 2023→2024 is a quiet no-policy control | Flex Fare share rose from about 5% to 12% of rows in early 2024, and the control's training year contains a recording outage |
| The data means the same thing in every year | A recording change started at go-live and ended in December 2025 |
| Outside zones are an untreated comparison | Outside zones carried most of the 2025 change, through recording, not through the toll |
| Zone-hour targets are fine enough | We worked with zone-days; hourly data is 57% empty at zone level |
| The 2025 change is a stable new regime | It ended in December 2025, with the recording problem |
| Standard block bootstrap intervals are trustworthy | Not for frozen level models (Section 6.3) |

### 6.5 Process: what we did well and what we did not

- **Done well:** a written protocol with the decision rule and margin; a log of what had been seen when; every gate's
  code and tests committed before running on real data; the September prediction committed before the month was read;
  the whole pipeline reproduces from a fresh clone (tables to 10^-11, Section 7).
- **Not done well:** the protocol required all three members to sign before H1/H2 were computed; Gate 4 ran under one
  member's override without signatures. Calibration and the LightGBM-only family were proposed before the run but
  adopted after it, so we report them as sensitivity checks and keep the decisions of record. Gates 5 and 6 were
  designed after Gate 4 results were seen.

## 7. Challenges and mitigation

- **Confounding by recording changes** (the main one): four count rules, a channel split, and a pre-registered holdout.
- **Weak power for a small fee:** one transition per comparison; we report detectable effect sizes (a 3 pp H1 shift
  is found 95-97% of the time with LightGBM; weekday mean finds a 10 pp shift only 21-32% of the time).
- **Leakage:** origin-safe fitting enforced by tests that perturb future demand; two leaks in the checkpoint code
  (training past the first origin in E0 and E1) were found and fixed.
- **Scale:** 207.7M raw rows aggregated month by month in DuckDB; the processed panels are 43 MB.
- **Parallel work:** two teammates built overlapping Gate 4 code; independent tests now check that both give the same
  windows and forecasts, and the two tunings agree to 10^-12.
- **Reproducibility:** a fresh clone with the locked Python 3.12 environment passes all test files; `run_all.sh`
  reproduces the checkpoint tables to 6·10^-14, and every Gate 4-6 output reproduces to 4·10^-11 or exactly. The sweep
  found and fixed two Windows-only bugs (text encoding and line endings breaking a hash check).

## 8. What we learned

1. **Audit the measurement before modelling the shift.** The largest "policy effect" in our data was a recording
   change on the policy date. Count rules that bound the recording problem turned an ambiguous result into a clear one.
2. **The same error size can have different causes.** H1 matched an ordinary year in size but was a level error in
   2025 and a pattern error in 2024; only the decomposition showed it.
3. **Level-normalized lags make daily demand models robust to level shifts**; calendar-only models are where policy
   shifts hurt.
4. **Retraining is cheap insurance, short windows are not.** Weekly or 52-week retraining never hurt; 4-26 week windows
   always did.
5. **Do not trust a bootstrap interval you have not tested.** Ours covered 44% instead of 95% for one primary model.
6. **Write predictions down before looking.** The September test is the strongest evidence in this report because it
   was fixed in advance.

## 9. Future directions

- **High-volume FHV (Uber, Lyft) and green taxis.** The toll's fee is twice as large for rideshare, and their records
  may not share the Flex Fare problem; the proposal planned them and we cut them for time.
- **Hourly targets** in busy zones, where a toll effect on timing could show.
- **Find out why Flex Fare rows had negative fares in 2025** (with the TLC or the vendors): refunds, fee adjustments or
  a reporting change.
- **Calibrated drift thresholds and online evaluation** that replays 2025 as a stream and compares adaptation by cost.
- **Other policy shocks** (London, Stockholm, NYC fare changes) with the same recording audit first.

## References

1. Cook, C., et al. (2025, revised 2026). The network-wide effects of congestion pricing: Evidence from New York City. NBER Working Paper 33584.
2. Pandey, A., Guler, I., & Gayah, V. (2026). The effect of the New York City congestion toll on trips served by transportation network companies. Findings.
3. Zhang, Y., Sang, Y., & Wu, M. (2026). Congestion pricing in New York City: Effects on ride-hailing and transit. Transportation Research Part A, 208.
4. Li, D., et al. (2026). Public transit gains and spatially uneven travel demand changes after NYC congestion pricing. arXiv:2606.17530.
5. Moreira-Matias, L., et al. (2013). Predicting taxi-passenger demand using streaming data. IEEE Transactions on Intelligent Transportation Systems, 14(3).
6. Yao, H., et al. (2018). Deep multi-view spatial-temporal network for taxi demand prediction. AAAI.
7. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. ACM Computing Surveys, 46(4).
8. Rabanser, S., Günnemann, S., & Lipton, Z. (2019). Failing loudly: An empirical study of methods for detecting dataset shift. NeurIPS.
9. Koh, P. W., et al. (2021). WILDS: A benchmark of in-the-wild distribution shifts. ICML.
10. NYC Taxi and Limousine Commission (2025). Data Dictionary – Yellow Taxi Trip Records, March 18, 2025.

---

## Appendix A. Changes from the proposal

| Proposal | What we did | Why |
|---|---|---|
| Zone-hour panel, horizons 1/6/24 hours | Zone-day panel, horizons 1/7/28 days | Hourly zone data is 57% empty; daily work came first and time ran out |
| Yellow, green and high-volume FHV | Yellow only | Time; the yellow audit alone changed the study |
| XGBoost | LightGBM | Same model family; already in the pipeline at the MVP |
| LSTM / TCN | Not done | Time; cut first |
| NOAA weather, zone error maps, Diebold-Mariano | Not done | Time; block bootstrap used for all comparisons |
| Tuning on the last two months of each training year | Tuning once on October 2023, shared by all arms | Leak-free and identical across arms |
| Train 2023 / test 2024 control | 364-day arms aligned on Sundays, plus a 2022→2023 transition and pseudo-cutoffs | Weekday alignment; more than one reference transition |
| Not planned | Four count rules, data audit, outage repair | The audit found recording problems |
| Not planned | Interval calibration by simulation | Plain intervals failed a coverage test |
| Not planned | Level vs pattern decomposition (proposal's error analysis, done at zone level) | To explain H1 |
| Not planned | September 2026 holdout with a pre-registered prediction | One clean test of the explanation |
| Fine-tuning a deep model | Fine-tuning LightGBM by adding trees | No deep model |
| Stretch goals (graph model, conformal, synthetic control, crossing-trip targets) | Not done | Time |

## Appendix B. What was seen when

| Date (2026) | Event |
|---|---|
| Oct 28, Nov 11 | Checkpoints: legacy daily-segment results, including 2025 errors |
| Nov 23 | Data audit, zone panels, exposure groups; draft protocol (unsigned) |
| Nov 24, 18:48 EST | Calibration factors committed, before any H1/H2 estimate |
| Nov 24, 19:59 EST | Gate 4 H1/H2 estimates committed under a sign-off override |
| Nov 29 | Gate 5 and Gate 6 designed and committed before running; results after |
| Nov 29, 18:39 UTC | September 2026 prediction pushed; then scored once |

## Appendix C. Reproducing

```bash
pip install -r requirements-lock.txt               # Python 3.12
for t in tests/test_*.py; do python "$t"; done      # no raw data needed
bash run_all.sh                                     # checkpoint experiments
python src/ingest_tlc.py download --service yellow --start 2021-10 --end 2026-08
python src/ingest_tlc.py build && python src/validate_panel.py
bash run_gate4.sh                                   # see docs/g4_frozen_arms.md
python src/g4_calibration.py apply
python src/g5_error_causes.py
python src/g6_drift.py && python src/g6_adaptation.py summarize
python src/report_figures.py
```
Details per gate: `docs/protocol.md`, `docs/g4_interpretation.md`, `docs/g5_error_causes.md`, `docs/g6_results.md`,
`docs/g8_september_results.md`.
