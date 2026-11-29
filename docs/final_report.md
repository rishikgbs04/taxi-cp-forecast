<div class="titleblock">
<p class="course">Machine Learning · NYU Tandon School of Engineering · Fall 2026 · Final Project Report</p>
<h1>Toll or Bookkeeping? Stress-Testing Taxi Demand Forecasts Across NYC Congestion Pricing</h1>
<p class="authors">Rishik Gannavarapu (bg2960) · Nitin Mohan (nm5029) · Akarsh Malik (am15764)</p>
<p class="date">December 1, 2026 · Code: github.com/rishikgbs04/taxi-cp-forecast</p>
</div>

<div class="abstract" markdown="1">

**Abstract.** New York started charging a congestion toll on January 5, 2025. We asked whether taxi demand
models trained before the toll would lose accuracy after it, whether the loss would be concentrated in the
zones the toll affects, and which ways of updating a model would recover it. Working with 207.7 million
yellow-taxi trip records from October 2021 to August 2026, we compared each model's drop in accuracy across
go-live with its drop across an ordinary year. On the trips as recorded, frozen models did get worse in 2025
and retraining helped more than usual, but the extra error showed up outside the toll zone, not inside it. When
we traced where it came from, almost all of it lined up with a change in how app-booked "Flex Fare" trips were
recorded: from go-live until December 2025, many of these trips carried negative fares and were removed by
standard data cleaning. With Flex Fare trips set aside, the effects we measured are close to zero. Before
looking at September 2026, a month we had kept aside, we wrote down what we expected to see if this
explanation was right, and the result matched. The main takeaway is that a forecasting "failure" at a policy
date can come from the data pipeline rather than from people changing their behavior.

</div>

## 1. Problem Statement and Motivation

Congestion pricing in Manhattan below 60th Street is the first program of its kind in the United States. Since
January 5, 2025, every taxi trip into the zone pays $0.75, and rideshare trips pay $1.50. Taxi companies, ride-hail
platforms and the city all rely on demand forecasts for dispatch, driver positioning and planning. Those models
learn from history, so a policy like this one could quietly make them wrong.

From a machine learning point of view the toll is also a useful test case. Most research on distribution shift uses
synthetic corruptions or benchmark splits. Here the shift has an exact start date and a clear geographic boundary,
so we can compare the year that crosses the start date with an ordinary year, and compare zones that are exposed
to the toll with zones that are not.

Our guiding question was: **do demand models trained before the toll lose more accuracy after it than they
would in an ordinary year, where does it happen, and what fixes it?** In the proposal we stated four hypotheses:

- **H1 (excess degradation):** models trained on 2024 and tested on 2025 degrade more than models trained on 2023
  and tested on 2024.
- **H2 (exposure):** the extra degradation is larger in zones inside and next to the toll zone than outside it.
- **H3 (implicit adaptation):** models that use recent demand as input degrade less than calendar-only models.
- **H4 (explicit adaptation):** retraining with post-policy data recovers accuracy, with sliding-window or
  policy-aware retraining recovering fastest.

We also planned to test whether standard drift detectors notice the change, and how often they raise false alarms.
The answer was not obvious in advance. The fee is small, and at our November checkpoint we had found no
degradation at all when looking at three city-wide trip segments.

## 2. Related Work

Several studies have measured how behavior changed after the toll started. Cook et al. [1] found that speeds
inside the zone rose by about 11%. Two studies of ride-hail data found rideshare trips fell by up to about 6% [2, 3], and
Li et al. [4] used forecasting models to estimate what demand would have been without the policy, finding uneven
changes across the city. These papers measure the effect of the policy on travel; none of them asks how well an
operational forecasting model holds up across the change.

Taxi demand forecasting has a long literature, from time-series ensembles on streaming data [5] to deep
spatio-temporal networks [6], but these models are evaluated within a stable period. The concept drift literature
describes retraining, windowing and drift detection strategies [7], and Rabanser et al. [8] compare methods for
detecting dataset shift. WILDS [9] shows that real-world shifts can cause large drops in accuracy. Our project
applies these ideas to a real, dated shift. What we found adds one point that these literatures rarely show on
real data: the "shift" a model sees at a policy date can be a change in how the data is recorded.

## 3. System Design and Scope

**Core goal.** Our minimum commitment in the proposal was a reproducible comparison of models in a control setting
(2023 to 2024) and a treatment setting (2024 to 2025), with results by zone group, plus at least three adaptation
strategies and two drift detectors. We delivered all of these. Appendix A lists everything that changed from the
proposal, including what we cut.

**Pipeline.** Figure 1 shows the system. We download the raw monthly TLC trip files and aggregate them month by
month with DuckDB, so memory use stays flat. Each month is counted under four "count rules" (Section 4.2). The
daily counts are checked against published aggregates, turned into a panel of daily pickups per zone, and passed
to a single evaluation harness that every model goes through. The same harness produces forecasts for the
adaptation and drift experiments.

<div class="diagram">
raw TLC files (59 months) → monthly aggregation under 4 count rules → validation against published totals →
daily zone panel (60 units) + zone exposure groups → frozen yearly models → contrasts, bootstrap, Holm →
error decomposition · adaptation strategies · drift detectors → one-time holdout check
</div>
<p class="caption">Figure 1. Data and evaluation pipeline. Every model and experiment uses the same panel and harness.</p>

**Units.** We forecast daily pickups for 60 units: every taxi zone with at least 100 trips a day in 2022, plus one
pooled unit per exposure group for the smaller zones, so no trips are lost. We chose the zones using 2022 data only,
before any evaluation year.

**Exposure groups.** We overlaid the TLC taxi-zone map on the official MTA congestion zone boundary. Zones with at
least 60% of their area inside are *inside* (37 zones), zones that partly overlap or touch them are *adjacent*
(7), and the rest are *outside* (219). Our inside list matches the MTA's own list on 37 of 38 zones.

**Models.** We used a ladder from simple to learned: seasonal naive (same weekday last week), weekday mean (the
training-year average for each unit and weekday), Ridge regression on calendar features only, Ridge and LightGBM
with lagged demand, and "level-normalized" versions of the last two, where lags and target are measured relative to
the most recent observed week. We forecast 1, 7 and 28 days ahead. Hyperparameters were tuned once on October 2023
and shared by every experiment (Ridge alpha 10; LightGBM with 31 leaves and 400 trees).

## 4. Evaluation Pipeline

### 4.1 Yearly comparisons

Each experiment compares "arms". An arm trains a model on 364 days of data and then scores it, without updating
it, on the next 364 days. Arms start on Sundays so that weekdays line up across years:

| Arm | First forecast day | Role |
|---|---|---|
| 2022→2023 | January 8, 2023 | Extra reference year |
| 2023→2024 | January 7, 2024 | Control (no toll) |
| 2024→2025 | January 5, 2025 | Treatment (toll starts) |
| 2025→2026 | January 4, 2026 | After the toll, 240 days to August 31 |

<p class="caption">Table 1. Yearly arms.</p>

Lag features can use any demand observed before the forecast is made, but model parameters never see a label from
after the first forecast day. Our tests check this directly: changing all demand after the cutoff must not change
any forecast made before it.

We measure error with WAPE (total absolute error divided by total trips) and report bias (signed error divided by
total trips) next to it. **H1** is the WAPE of the treatment arm minus the WAPE of the control arm. **H2** is the H1
value for inside zones minus the H1 value for outside zones. Both are in percentage points (pp).

### 4.2 Count rules

While rebuilding the data we found that the usual cleaning step drops very different shares of trips in different
years (Section 5.1). Instead of picking one version of the data, we counted trips four ways and ran everything on
all four:

| Rule | What it counts | Why |
|---|---|---|
| published | trips with fare ≥ 0, as in public aggregates | matches earlier work |
| corrected | published, plus Flex Fare trips recorded with a negative fare | undoes the 2025 recording loss |
| inclusive (main) | corrected, plus Flex Fare trips with a missing distance | undoes a second, uneven loss |
| nonflex | published, without Flex Fare trips | shows what happens without them |

<p class="caption">Table 2. The four count rules, applied the same way in every month.</p>

### 4.3 Uncertainty and decisions

We built 95% intervals with a block bootstrap over days (28-day blocks, 2,000 draws), resampling all zones together
on the same days and the two arms independently. For the main results we used a Holm correction across four
primary cells (H1 and H2, for weekday mean and lagged LightGBM, inclusive rule, 1 day ahead) and a ±2 pp margin for
"no meaningful difference". Because a single yearly comparison cannot show how much these numbers vary from year to
year, we also report the 2022→2023 transition and two pre-policy "pseudo-cutoffs" (December 24 and 31, 2023) next
to every estimate. In Section 6.3 we test whether the intervals themselves can be trusted.

## 5. Experiments and Results

### 5.1 Data audit: does the data mean the same thing every year?

At the checkpoint we worked with a published daily aggregate. To get to zone level and add more years, we rebuilt the
data from the raw files. Our rebuild reproduced the published numbers to within 14 trips out of 110.4 million, so the
pipeline itself was fine. But when we broke the cleaning step down by payment type, three problems came up
(Figure 2).

**Flex Fare trips grew fast.** Flex Fare (payment type 0 in the TLC data dictionary) is the upfront fare for trips
booked through an app. It went from 2-5% of records in 2023 to about 12% by March 2024 and 25% by September 2025. In
2025, all of the growth in recorded trips came from Flex Fare: from January 5 to August 31, total trips grew 13.0%,
but without Flex Fare they fell 0.1%.

**Many Flex Fare trips had negative fares, starting at go-live.** About 3% of Flex Fare records had a negative fare in
late 2024. In January 2025 this jumped to 16%, stayed at 15-21% for most of the year, peaked at 34% in November 2025,
and dropped to zero in December 2025. The standard filter `fare_amount >= 0` removes these trips without any
warning. We do not know why the negative fares appear, and the timing lines up with the start of the toll.

**Some days are missing.** On September 17-18, 2022 and September 21-24, 2023, almost all non-Flex trips are missing.
We never train or score on these days, and when they appear as inputs we replace them with the median of the four
previous same weekdays.

![Figure 2](../results/figures/report_flex_recording.png)
<p class="caption">Figure 2. Share of yellow-taxi records that are Flex Fare (red), and share of Flex Fare records with a
negative fare (blue). The stars are September 2026, which we only opened at the very end (Section 5.6).</p>

### 5.2 E1 and E2: did models get worse across go-live, and where? (H1, H2)

Table 3 shows the four primary cells, exactly as we ran them, next to the same quantities in years without a toll.

| Cell | 2024→2025 | Decision | 2023→2024 | Pseudo-cutoffs |
|---|---|---|---|---|
| LightGBM, H1 | +1.09 | cannot tell | +1.07 | +1.08, +1.14 |
| LightGBM, H2 | -5.09 | not supported | -0.30 | -0.32, -0.28 |
| Weekday mean, H1 | +5.15 | supported* | +1.91 | +2.09, +1.95 |
| Weekday mean, H2 | -8.36 | not supported | -2.64 | -2.43, -2.56 |

<p class="caption">Table 3. Primary results in pp (inclusive rule, 1 day ahead). *Becomes "cannot tell" once the
intervals are corrected (Section 6.3).</p>

A few things stand out:

- **For LightGBM, 2025 looks like an ordinary year.** Its error grows by about 1 pp every year (8.1% in the 2023 arm,
  9.2% in 2024, 10.3% in 2025), so an H1 of +1.09 is not unusual.
- **H2 points the wrong way.** Forecasts got worse *outside* the toll zone, not inside it.
- **Both numbers depend on how we count trips** (Figure 3). The more Flex Fare records we include, the bigger the
  effect; without them, H1 is -0.52 and H2 is -0.34. The pattern also reverses in 2026 (H2 = +4.62 for 2025→2026).
- **No setting changes the picture** (Figure 4). Across all 84 combinations of count rule, horizon and model, H2 is
  never clearly positive (the largest estimate is +0.42 pp), and every clearly positive H1 comes from a rule that
  counts Flex Fare trips. The largest H1 without them is +0.12 pp.

![Figure 3](../results/figures/report_by_rule.png)
<p class="caption">Figure 3. H1 and H2 for LightGBM by count rule (red), next to transitions without a toll (grey).</p>

![Figure 4](../results/figures/report_spec_curve.png)
<p class="caption">Figure 4. H1 and H2 for all 84 settings, sorted, with 95% bootstrap intervals, colored by count rule.</p>

### 5.3 E1 continued: do models with recent demand handle it better? (H3)

Our proposal planned to test H3 by comparing models with and without lagged demand. Table 4 shows H1 for every model.

| Model | H1 (2024→2025) | 2023→2024 | H1 without Flex Fare |
|---|---|---|---|
| Ridge, calendar only | +6.13 [+3.77, +8.17] | -0.48 | +0.05 |
| Weekday mean | +5.15 [+2.39, +8.34] | +1.91 | -0.16 |
| Ridge with lags | +0.93 [-0.07, +1.83] | +0.63 | -0.21 |
| LightGBM with lags | +1.09 [+0.00, +2.04] | +1.07 | -0.52 |
| Ridge, level-normalized | -0.30 [-1.23, +0.47] | +0.43 | -0.30 |
| LightGBM, level-normalized | -0.24 [-1.10, +0.52] | +1.09 | -0.26 |

<p class="caption">Table 4. H1 by model in pp, inclusive rule, 1 day ahead, with 95% intervals.</p>

H3 holds. Models that only know the calendar degrade 5-6 pp more in 2025, while models that see recent demand
barely move, and level-normalized models show no excess at all. This tells us the 2025 change behaves like a
**level shift**, which recent observations reveal right away. Once again, without Flex Fare trips there is no shift
for the lags to absorb.

### 5.4 Error analysis: what kind of error grew?

To understand why 2025 "looked ordinary" for LightGBM, we split each model's error into two parts, as planned in the
proposal. The *level* part is the error from forecasting a zone too high or too low over a whole month. The *pattern*
part is what is left after rescaling each zone's forecasts to match its actual monthly total. (The rescaling uses the
actual totals, so this describes the errors after the fact; it is not a forecast.)

- In the ordinary year (2023→2024), the +1.07 pp increase was almost all pattern (+1.01) and was spread evenly
  across zone groups.
- In 2024→2025, the +1.09 pp increase was mostly level (+0.74). Forecasts were 2.3 pp too low overall and
  **7.7 pp too low outside the toll zone**, where WAPE rose by 4.7 pp. Inside the zone, error went down slightly
  (-0.37 pp).
- Without Flex Fare trips there was no level change at all (-0.04 pp).

So the two years had the same amount of extra error, but for different reasons. In 2025 the models simply missed a
jump in recorded trips outside the zone (Figure 5).

![Figure 5](../results/figures/report_level_pattern.png)
<p class="caption">Figure 5. Change in WAPE split into level and pattern parts, by zone group (LightGBM, inclusive,
1 day ahead).</p>

### 5.5 E3 and E4: what recovers accuracy, and can drift detectors see it? (H4)

**Adaptation.** We ran eight LightGBM strategies through both the control year (2024) and the treatment year
(2025), refitting every Sunday using only data available at that point: frozen, weekly full retraining, sliding
windows of 4, 12, 26 and 52 weeks, policy-aware retraining (with a post-toll indicator), drift-triggered retraining,
and fine-tuning (adding 25 trees a week trained on the last four weeks). For each strategy we measured how much it
improved on the frozen model, and then how much more it improved in 2025 than in 2024 ("excess gain").

| Strategy | Gain 2024 | Gain 2025 | Excess gain (95%) |
|---|---|---|---|
| Weekly full retrain | +0.09 | +1.50 | +1.42 [+0.97, +1.89] |
| Sliding 52 weeks | -0.13 | +1.46 | +1.59 [+1.12, +2.10] |
| Policy-aware | +0.09 | +1.44 | +1.36 [+0.91, +1.84] |
| Drift-triggered | 0.00 | +0.98 | +0.98 [+0.62, +1.31] |
| Sliding 4 / 12 / 26 weeks | -3.6 / -2.8 / -2.4 | -2.5 / -1.7 / -1.0 | not different from 0 |
| Fine-tuned | -2.14 | 0.00 | +2.14 (it just hurts less) |

<p class="caption">Table 5. Gain over the frozen model in pp, inclusive rule, 1 day ahead, first 52 weeks of each period.</p>

Retraining made no difference in 2024 and helped by about 1.5 pp in 2025, so H4 holds on the recorded data. The
post-toll indicator added nothing beyond plain retraining. Short windows were worse in both years because a few
weeks of data are not enough to learn weekly and yearly patterns. Without Flex Fare trips, the excess gain of
retraining drops to +0.19 pp [-0.20, +0.50]. We had also planned to measure how fast each strategy recovers, but
every strategy, including the frozen one, was back within 1 pp of its 2024 level four to seven weeks after go-live;
the gap that retraining closes opens later in the year (Figure 6).

![Figure 6](../results/figures/g6_recovery.png)
<p class="caption">Figure 6. Four-week rolling WAPE for five strategies from January 5, 2025 (solid) and from
January 7, 2024 (dotted).</p>

**Drift detection.** We ran four detectors forward through each year: Page-Hinkley and ADWIN on the daily forecast
error, a KS test on the weekday-adjusted daily trip total, and MMD on the share of trips in each zone. We set each
threshold to the most sensitive value that raised no alarm in 2023, then counted false alarms in 2024 and measured
the delay after go-live.

| Detector | False alarms in 2024 | First alarm after go-live | Without Flex Fare |
|---|---|---|---|
| Page-Hinkley (error) | 0 | 100 days | no alarm in 2025 |
| ADWIN (error) | 0 | never | never |
| KS (trip level) | 5 | 128 days | no alarm in 2025 |
| MMD (zone shares) | 2 | 48 days | 235 days |

<p class="caption">Table 6. Drift detectors at 1 day ahead, inclusive rule.</p>

None of the detectors caught the change quickly, and the two input-based tests raised about as many alarms in the
ordinary year as in 2025. Part of the problem is that 2023 itself had a lot of drift, which pushed the thresholds up.
When we set the thresholds on 2024 instead (a check we added after seeing these results), the delays were still
about two months.

### 5.6 Holdout test: September 2026

By the end of the project we had a clear explanation, so we wanted to test it on data nobody had looked at. We had
kept September 2026 aside the whole time. Before opening it, we wrote down a prediction and a decision rule and
pushed them to our repository.

The prediction: if the 2025 effect came from the recording problem, which had ended by December 2025, then in
September 2026 retraining should help about equally whether or not Flex Fare trips are counted. We measured
D = (gain from retraining with Flex Fare) - (gain without). We decided in advance that D below 0.5 pp with an upper
bound below 1.0 pp would support the recording explanation, and a lower bound above 0.5 pp would point to a
lasting effect.

| September | Gain with Flex Fare | Gain without | D |
|---|---|---|---|
| 2024 | -0.19 | +0.18 | -0.37 |
| 2025 | +1.97 | -0.09 | +2.06 |
| 2026 | +0.50 | +0.61 | **-0.11** [-0.25, +0.21] |

<p class="caption">Table 7. Retraining gain in September of each year (pp, 1 day ahead, weekly full retrain).</p>

The result matched the prediction, and so did all three secondary checks. The raw data agreed too: negative-fare
Flex Fare records were 16.4% in September 2025 and 0.01% in September 2026, even though Flex Fare kept growing
(25.1% to 30.7% of records). The 2025 effect follows the recording problem, not Flex Fare growth and not a lasting
change in demand. One month is a small sample, so the intervals are wide, but this is the only test in the project
where the prediction came first.

## 6. Investigation and Iteration

### 6.1 How our understanding changed

1. **Checkpoint (November 11).** With three city-wide segments, error actually went *down* after go-live, and fake
   cutoffs on other dates did the same. The 65-day window before go-live covered Thanksgiving and Christmas, so the
   comparison mostly measured how hard holidays are to forecast. We switched to comparing whole years.
2. **Rebuilding the data.** To get zone-level data and an extra control year, we rebuilt everything from the raw
   files. That is when we found the Flex Fare recording problem, and we added the four count rules so we could see
   whether our conclusions depended on it.
3. **Yearly comparison (E1, E2).** H2 came out with the wrong sign, and both H1 and H2 changed with the count rule.
4. **Error analysis.** The extra error was a level error outside the toll zone, and it disappeared without Flex Fare.
5. **Adaptation and drift (E3, E4).** Retraining helped only when Flex Fare trips were counted, and the detectors
   mostly reacted to Flex Fare too.
6. **Holdout test.** The prediction we wrote down before opening September 2026 held.

### 6.2 What did not work

| What we tried | What happened |
|---|---|
| 65-day before/after comparison | Measured holiday difficulty, not the toll; intervals 4-14 pp wide |
| Removing unusual days (storms, holidays) from lag inputs | Worse at 1 day ahead (+0.34 pp), because a low lag after a storm is real information |
| Forecasting Flex Fare and other trips separately, then adding them | Worse in all six cases we tried, by 0.2-1.1 pp |
| Post-toll indicator in the model | Added nothing over plain retraining |
| Short training windows (4-26 weeks) | Worse in both years; not enough data to learn seasonality |
| Fine-tuning a frozen LightGBM a little each week | Hurt in the ordinary year (-2.1 pp) |
| ADWIN | Never raised an alarm; a few extreme days make its threshold very wide |
| Standard bootstrap intervals | Too narrow (Section 6.3) |
| Our first correction of those intervals | Still too narrow; we had to correct a bias in how we simulated the errors |

<p class="caption">Table 8. Things that did not work.</p>

### 6.3 Checking our own uncertainty

We wanted to know whether our bootstrap intervals could be trusted, so we simulated many "years with no change"
from the error patterns of pre-policy data and checked how often the 95% intervals covered zero. For the weekday
mean model they covered zero only **44-48%** of the time, and for LightGBM 82-92%. Longer blocks did not fix it. The
problem is that a frozen model's error drifts slowly over a year, and 28-day blocks cannot capture that. (A
teammate's separate check, which reshuffled 28-day pieces of 2024, found 88-93%, but reshuffling removes exactly that
slow drift.) We fixed this by widening each interval by a factor estimated from the simulations: about 3.0 for the
weekday mean and 1.2 for LightGBM on H1. With the wider intervals, coverage is back to 92-99%, and the only primary
result that changes is weekday mean H1, which goes from "supported" to "cannot tell". Even these intervals cannot
account for differences between whole years: if entire years differed at random by 10% in error level, LightGBM H1
intervals would cover zero only 65-74% of the time.

### 6.4 Assumptions that turned out wrong

| What we assumed in the proposal | What we found |
|---|---|
| 2023→2024 is a quiet year without changes | Flex Fare grew from about 5% to 12% of records in early 2024, and the control year has missing days |
| The data means the same thing every year | A recording change started at go-live and ended in December 2025 |
| Zones outside the toll area are a clean comparison | They carried most of the 2025 change, through the recording problem |
| Zone-hour data is detailed enough | We used zone-days; at zone level, 57% of hours have no trips |
| 2025 is a stable new regime | It ended in December 2025, along with the recording problem |
| Standard bootstrap intervals are reliable | Not for frozen models whose errors drift (Section 6.3) |

<p class="caption">Table 9. Assumptions we had to revise.</p>

### 6.5 Reflections on our process

Some things went well. We wrote an evaluation plan with a decision rule before running the main comparison, kept a
log of which results we had seen and when, committed the code and tests for each experiment before running it on
real data, and wrote down the September prediction before opening the data. The whole pipeline reproduces from a
fresh copy of the repository.

Some things did not. Our plan said all three of us would sign off on it before computing the main results, but the
main comparison was run before everyone had signed. The interval correction and the idea of using LightGBM as the
only primary model were written up before that run but adopted after it, so we report them as checks and keep the
original decisions as the results of record. The error analysis and the adaptation and drift experiments were
designed after we had seen the main results.

## 7. Challenges and Mitigation

- **Confounding from recording changes.** This turned out to be the main challenge. We handled it with four count
  rules, a Flex Fare split, and a holdout prediction.
- **Detecting a small effect.** With one yearly comparison per test, power is limited. In simulations, LightGBM
  finds a 3 pp change in H1 95-97% of the time, while the weekday mean finds even a 10 pp change only 21-32% of the
  time.
- **Data leakage.** We found and fixed two places in our checkpoint code where training data ran past the first
  forecast date. Our tests now change all future demand and check that past forecasts stay the same.
- **Scale.** We processed 207.7 million raw records by aggregating one month at a time; the daily panels take 43 MB.
- **Coordinating parallel work.** Two of us built overlapping versions of the yearly comparison. We added tests that
  check both versions use the same windows and produce the same forecasts.
- **Reproducibility.** A fresh clone with our locked Python 3.12 environment passes every test. Rerunning the full
  pipeline reproduces our saved results to rounding error.

## 8. What We Learned

1. **Check how the data was recorded before blaming the policy.** The biggest "policy effect" in our data was a
   change in record keeping that started on the same day as the policy. Counting trips several ways is what made
   this visible.
2. **The same amount of error can have different causes.** 2024 and 2025 had the same extra error, but one was a
   pattern error and the other a level error. Only the decomposition showed the difference.
3. **Recent demand protects against level shifts.** Calendar-only models are the ones a policy change hurts.
   Level-normalized lags removed the 2025 excess entirely.
4. **Retraining is cheap insurance, but short windows are not.** Weekly or 52-week retraining never hurt us, while
   windows of 4 to 26 weeks always did.
5. **Test your confidence intervals.** Ours covered the truth less than half the time for one of our main models
   before we corrected them.
6. **Write predictions down before looking.** The September test is the most convincing result in the project
   because the prediction came first.

## 9. Future Directions

- **Rideshare and green taxis.** The toll is twice as high for Uber and Lyft trips, and their records may not have
  the Flex Fare problem. We planned to include them and ran out of time.
- **Hourly forecasts** for busy zones, where the toll could change the timing of trips even if daily totals stay
  the same.
- **Find out why the negative fares appeared**, for example by asking the TLC whether they are refunds, fee
  adjustments or a reporting change.
- **Better drift thresholds and streaming evaluation**, replaying 2025 day by day and comparing strategies by
  their total cost.
- **Other policies**, such as the London and Stockholm congestion charges, with the same data audit done first.

## References

1. Cook, C., Kreidieh, A., Vasserman, S., Allcott, H., Arora, N., van Sambeek, F., Tomkins, A., & Turkel, E. (2025, revised 2026). The network-wide effects of congestion pricing: Evidence from New York City. NBER Working Paper 33584.
2. Pandey, A., Guler, I., & Gayah, V. (2026). The effect of the New York City congestion toll on trips served by transportation network companies. *Findings*.
3. Zhang, Y., Sang, Y., & Wu, M. (2026). Congestion pricing in New York City: Effects on ride-hailing and transit. *Transportation Research Part A*, 208.
4. Li, D., Zhuang, D., Li, Y., Shen, C., Cao, N., Zheng, Y., Wang, S., & Zhao, J. (2026). Public transit gains and spatially uneven travel demand changes after NYC congestion pricing. arXiv:2606.17530.
5. Moreira-Matias, L., Gama, J., Ferreira, M., Mendes-Moreira, J., & Damas, L. (2013). Predicting taxi-passenger demand using streaming data. *IEEE Transactions on Intelligent Transportation Systems*, 14(3).
6. Yao, H., Wu, F., Ke, J., Tang, X., Jia, Y., Lu, S., Gong, P., Ye, J., & Li, Z. (2018). Deep multi-view spatial-temporal network for taxi demand prediction. AAAI.
7. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4).
8. Rabanser, S., Günnemann, S., & Lipton, Z. (2019). Failing loudly: An empirical study of methods for detecting dataset shift. NeurIPS.
9. Koh, P. W., et al. (2021). WILDS: A benchmark of in-the-wild distribution shifts. ICML.
10. NYC Taxi and Limousine Commission (2025). *Data Dictionary – Yellow Taxi Trip Records*, March 18, 2025.

<div class="pagebreak"></div>

## Appendix A. Changes from the Proposal

| Proposal | What we did | Why |
|---|---|---|
| Zone-hour data, forecasts 1, 6 and 24 hours ahead | Zone-day data, forecasts 1, 7 and 28 days ahead | Hourly zone data is very sparse; we started daily and ran out of time for hourly |
| Yellow, green and rideshare (FHV) trips | Yellow taxis only | Time; the yellow-taxi audit alone changed the project |
| XGBoost | LightGBM | Same kind of model; already in our pipeline at the MVP |
| LSTM or TCN | Not done | Cut first for time |
| Weather data, zone error maps, Diebold-Mariano tests | Not done | Time; we used block bootstrap intervals for all comparisons |
| Tuning on the last two months of each training year | Tuning once on October 2023 for all experiments | No leakage, and identical settings in every year |
| One control year (2023→2024) | Also the 2022→2023 transition and two pseudo-cutoffs | One reference year was not enough |
| Not planned | Data audit, four count rules, handling of missing days | The audit found the recording problems |
| Not planned | Correcting the bootstrap intervals by simulation | The standard intervals failed our coverage test |
| Not planned | September 2026 holdout with a prediction written in advance | A clean test of our explanation |
| Fine-tuning a deep model | Fine-tuning LightGBM by adding trees | No deep model |
| Stretch goals (graph model, conformal prediction, synthetic control, boundary-crossing trips) | Not done | Time |

## Appendix B. Timeline of What We Saw

| Date (2026) | Event |
|---|---|
| Oct 28 and Nov 11 | Checkpoints with daily city-wide results, including 2025 errors |
| Nov 23 | Data audit, zone panel and exposure groups done; evaluation plan drafted |
| Nov 24 | Interval correction factors computed; main yearly comparison run about an hour later |
| Nov 29 | Error analysis, adaptation and drift experiments designed, committed, then run |
| Nov 29 | September 2026 prediction pushed to the repository (commit 4ecde87), then the month scored once |

## Appendix C. Reproducing the Results

Everything runs from the repository with Python 3.12 and `requirements-lock.txt`. The tests need no raw data. The
main steps are:

```bash
pip install -r requirements-lock.txt
for t in tests/test_*.py; do python "$t"; done
bash run_all.sh
python src/ingest_tlc.py download --service yellow --start 2021-10 --end 2026-08
python src/ingest_tlc.py build
python src/validate_panel.py
bash run_gate4.sh
python src/g4_calibration.py apply
python src/g5_error_causes.py
python src/g6_drift.py
python src/g6_adaptation.py summarize
python src/report_figures.py
```

More detail for each experiment is in the `docs/` folder of the repository.
