# Investigation & Iteration Checkpoint

> Historical checkpoint narrative. For the subsequent E0/E1 temporal-protocol
> correction, see [evaluation_protocol.md](evaluation_protocol.md). Legacy tables
> retain the source main's checkpoint settings. Independent E1 diagnostics are
> saved separately as `e1_fixed_baseline_*`. The matched historical control
> under the draft team protocol remains pending.

**Project:** Taxi demand forecasting across NYC congestion pricing
**Team:** Rishik Gannavarapu, Nitin Mohan, Akarsh Malik
**Question:** Can daily taxi-demand models trained before congestion pricing (go-live 5 Jan 2025) still predict demand after it, and what does it take to keep them accurate?

All numbers come from `bash run_all.sh`. They are on daily yellow-taxi trips in three segments (inside the zone / crossing the boundary / outside), Jan 2024 – Aug 2026.
WAPE is the primary metric; bias is signed (negative means under-forecasting). CIs are 95% moving-block bootstrap intervals (7-day blocks). They are paired whenever two models are compared on the same days.

---

## 1. Experiments completed so far

| ID | Experiment | Status | Main result |
|---|---|---|---|
| E0 | Hyper-parameter selection on Oct 2024 (pre-policy) | done | Ridge α and LightGBM size fixed for all later runs (`e0_selected_hparams.json`) |
| E1 | Models frozen before go-live, 65 days before vs. after the cutoff, h = 1/7/28 | done | No model degrades after go-live. Post-window WAPE is *lower* than pre-window WAPE (see §4) |
| E1b | Placebo cutoffs (Sep 2024, Oct 2024, Jan 2026) | done | The placebos show the same pre→post pattern, so E1's change is not a policy effect |
| E2 | Walk-forward Jan 2025 – Aug 2026: frozen vs. monthly retrain vs. retrain + post-policy flag | done | Monthly-retrained LightGBM (level-normalized): WAPE 5.6 / 7.3 / 8.6% at h = 1 / 7 / 28, vs. 10.5 / 10.5 / 13.7% for seasonal naive |
| E3 | Segment breakdown | done | Level-dependent frozen models under-forecast most *inside* the zone in 2025 H1 (LightGBM bias −3.7%). Level-normalization brings that to −0.8% |
| **E4** | **Leave-one-feature-group-out ablation** (new) | done | §2 |
| **E5** | **Error analysis of walk-forward residuals** (new) | done | §3 |
| **E6** | **Fixes driven by E5 + training-window length** (new) | done | §5–6 |

New code: `src/ablations.py` (E4), `src/error_analysis.py` (E5), `src/iterate.py` (E6).
New feature options in `src/features.py` (`robust=`, `HOLIDAY_V2`, `FEATURE_GROUPS`). They are off by default, so E0–E3 reproduce exactly.

## 2. Ablations (E4)

Setup: the recommended configuration from E2 (monthly retrain, walk-forward). We remove one feature group at a time from the two level-normalized models and compare against the full model on the same days.
Table: `results/tables/e4_ablation.csv`. Figure: `results/figures/fig6_ablation.png`.

| Group removed | Ridge-norm h=1 / 7 / 28 (ΔWAPE, pp) | LightGBM-norm h=1 / 7 / 28 (ΔWAPE, pp) |
|---|---|---|
| Recent lags (last observed week) | **+1.41** / +0.01 / −0.02 | **+0.81** / +0.01 / +0.03 |
| Same-weekday lags (4 wk) | −0.05 / +0.02 / +0.07 | +0.09 / **+0.30** / −0.12 |
| 28-day rolling mean | 0.00 / +0.12 / **+0.31** | +0.01 / −0.08 / −0.06 |
| Holiday flags | **+0.31** / **+0.90** / **+0.66** | **+0.17** / +0.12 / +0.04 |
| Seasonality (day-of-year, month) | +0.15 / **+0.56** / **+1.88** | **+0.22** / **+1.05** / **+2.34** |
| Weekday | **+1.30** / **+0.17** / **+0.28** | **+0.28** / 0.00 / +0.01 |
| Segment id + weekday×segment | **+0.73** / **+0.15** / **+0.17** | +0.04 / −0.01 / −0.04 |

Bold = 95% CI excludes 0. Full-model WAPE: Ridge-norm 5.77 / 8.66 / 9.19, LightGBM-norm 5.55 / 7.34 / 8.56.

What we learned:
- **Which features matter depends on the horizon.** At h = 1 almost all the skill comes from the most recent week of lags. From h = 7 on, the recent lags add nothing, and yearly seasonality becomes the most important group (+2.3 pp at h = 28 for LightGBM).
- **The 28-day rolling mean and the 4-week same-weekday lags are mostly redundant** once level-normalization is on. These are candidates to drop.
- **LightGBM learns weekday × segment structure on its own**; Ridge needs the explicit interaction terms (+0.73 pp at h = 1 without them).
- **Holiday flags matter most for Ridge at h = 7.** This, together with E5, is why we tried richer holiday features.

## 3. Failure / error analysis (E5)

Scope: monthly-retrained LightGBM (level-normalized), with errors measured on city-wide daily totals. Tables: `e5_worst_days.csv`, `e5_error_by_daytype.csv`, `e5_weekday_and_acf.csv`. Figure: `fig5_error_timeline.png`.

**The error is concentrated in a few days.** At h = 1, the worst 5% of days carry 18% of all absolute error. The worst days are:

| Date | Day | Actual | Forecast | Error | What happened |
|---|---|---|---|---|---|
| 2026-02-23 | Mon | 21.8k | 80.1k | +267% | Blizzard of 2026; travel ban (trips −76% vs. weekday norm) |
| 2026-01-25 | Sun | 43.0k | 112.1k | +161% | Winter storm, ~1 ft of snow (−57%) |
| 2026-02-22 | Sun | 82.0k | 107.0k | +31% | Blizzard start |
| 2025-12-06 | Sat | 160.5k | 137.1k | −15% | Its lag-7 value is the Thanksgiving Saturday |
| 2026-01-26 / 27 | Mon/Tue | — | — | +32% / −16% | Storm recovery; the lags carry the storm day forward |
| 2025-05-23 / 24 | Fri/Sat | — | — | +16% / +19% | Memorial Day weekend, not covered by the one-day `pre_holiday` flag |
| 2025-11-26 | Wed | — | — | +18% | Day before Thanksgiving, not flagged at all |

**Error by day type (h = 7).** Anomaly days are those where total trips are more than 30% off the median of the same weekday over the previous 4 weeks.

| Day type | % of days | % of abs. error | WAPE | Bias |
|---|---|---|---|---|
| Anomaly day (storms, Thanksgiving, Christmas, July 4) | 3.6 | 9.4 | 24.8% | +20.1% |
| Holiday / long weekend | 9.8 | 10.4 | 7.4% | +0.6% |
| Lag window contains an anomaly | 37.3 | 37.1 | 6.4% | −2.0% |
| Ordinary day | 49.3 | 43.1 | 5.6% | 0.0% |

Other observations:
- **Weekday:** Monday and Saturday are the hardest days (h = 1 WAPE 5.9% and 5.5%, vs. 3.8% on Wednesday). Monday is biased high (+2.1%) and Saturday biased low (−2.9%).
- **Residual autocorrelation** is small at h = 1 (lag-1 ACF 0.12) but grows with horizon (0.27 at h = 7, 0.33 at h = 28). Errors at longer horizons come in multi-day runs, which is consistent with level misses rather than random noise.
- **The policy is not where the error is.** After level-normalization, bias is within ±1.2% in every segment and window (E3). The largest remaining errors are weather and the calendar.

From this we formed two hypotheses to test in E6:
- **H1 (lag contamination):** cleaning anomalous days out of the lag inputs should help the 37% of days whose lag window contains one.
- **H2 (calendar):** flags for full long weekends and the Thanksgiving Wed–Sun window should fix the systematic holiday misses.

## 4. Unexpected findings

1. **Error goes *down* after congestion pricing, at the real cutoff and at the placebos.** The 65-day pre-window (Nov–Dec 2024) contains Thanksgiving and Christmas, so it is much harder than the post-window. Seasonal-naive WAPE is 17.7% before vs. 8.8% after. The placebo cutoffs show the same direction. A simple before/after comparison therefore measures holiday difficulty, not policy impact. This changed our design (§6).
2. **Frozen pre-policy models stay competitive for 20 months.** Frozen LightGBM (level-normalized) has walk-forward WAPE 5.8% vs. 5.6% for monthly retraining (h = 1). The post-policy flag adds nothing once the model is level-normalized. Within the error of a daily model, the policy acted like a level shift that the lags absorb.
3. **Cleaning anomalies from the lags (H1) made h = 1 forecasts worse.** Details are in §5. Storms and holidays last several days, so a raw low lag is real information about tomorrow. Replacing it with the "normal" value throws that information away.
4. **Forgetting old data hurts.** A 180-day sliding window is far worse than an expanding window: +2.2 pp at h = 1 and +6.1 pp at h = 7 for LightGBM-norm. A 365-day window is about the same as expanding. Pre-policy data is still useful because the model needs at least one full year to learn seasonality and holidays (this matches the seasonality ablation).

## 5. Iteration on the evidence (E6)

All variants use monthly retraining over the walk-forward period and are compared with the current configuration on the same days. Table: `e6_feature_fixes.csv`. Figure: `fig7_iteration.png`.

| Change | Model | h = 1 | h = 7 | h = 28 |
|---|---|---|---|---|
| + robust (anomaly-cleaned) lags | LightGBM-norm | **+0.34** [0.09, 0.62] | +0.02 | 0.00 |
| | Ridge-norm | **+1.03** | −0.29 | +0.07 |
| + holiday v2 (long weekend, Thanksgiving) | LightGBM-norm | −0.05 [−0.11, 0.01] | **−0.34** [−0.58, −0.12] | **−0.25** [−0.52, −0.04] |
| | Ridge-norm | −0.05 | **−0.23** | −0.18 [−0.50, 0.00] |
| | LightGBM | −0.06 | **−0.48** | **−0.30** |
| both | LightGBM-norm | +0.15 | −0.29 | −0.10 |

- **H1 rejected.** At h = 1, robust lags raise error on anomaly days by 7.7 pp (LightGBM-norm) and 11.6 pp (Ridge-norm). The lag-window days we meant to help improve by only 0.05 pp. The approach also strips out the low Thanksgiving signal, which hurts the day after.
- **H2 accepted.** Holiday v2 helps at every horizon. The gain sits where we expected: on holiday / long-weekend days, WAPE falls by 0.8–1.0 pp at h = 7 across the three models.
- **Adopted configuration:** monthly retrain, expanding window, level-normalized LightGBM + holiday v2. WAPE is **5.50 / 7.00 / 8.31%** at h = 1 / 7 / 28, down from 5.55 / 7.34 / 8.56.

## 6. Challenges and changes to the original design

| Original plan | Problem found | Change |
|---|---|---|
| Score frozen models on the 65 days before vs. after go-live | Holiday-heavy pre-window confounds the comparison (§4.1) | Added placebo cutoffs (incl. same-season Jan 2026) and a holiday-excluded variant; the **20-month walk-forward (E2) is now the primary evaluation** |
| Raw log-lag features | Frozen level-dependent models keep under-forecasting after a level shift | **Level-normalized** targets/lags (relative to the last observed week) |
| Add a post-policy indicator to absorb the shift | No benefit once the model is level-normalized | Kept only as a reported variant |
| One-day holiday flags | Long weekends and the day before Thanksgiving missed systematically (E5) | **Holiday v2** features adopted (E6) |
| Clean anomalies from lags | Hurts short horizons (E6) | Rejected; keep raw lags |
| Retrain on recent data only after the policy | Loses seasonality (E6b) | Keep an expanding window |
| Raw TLC trip records | ~110M trips across 32 monthly files is heavy for iteration | Work from daily segment aggregates; `ingest_tlc.py` + test kept for scaling up |

Other challenges: storms are unpredictable from calendar and lag features alone. Bootstrap CIs on 65-day windows are wide (often ±5 pp), so we rely on the longer walk-forward for model comparisons.

## 7. Next experiments

1. **Weather covariates.** Add daily NOAA Central Park snowfall, snow depth, precipitation and temperature. Use observed values at h = 1 and test forecast-like noisy versions at h = 7. Storm days are the largest single source of error (E5).
2. **Anomaly *indicators* instead of anomaly *cleaning*.** Keep the raw lags and add a "lag k was an anomaly" flag, so the model can decide when persistence applies. This is our proposed fix for H1's failure mode.
3. **Event calendar.** Add UN General Assembly week, NYC Marathon, Pride and New Year's Eve, which E5 points to (e.g. a Tuesday in UNGA week, 23 Sep 2025, over-forecast by 21%).
4. **Monday / Saturday bias.** Check whether a weekday × season interaction fixes the opposing weekday biases.
5. **Prediction intervals.** Train quantile LightGBM and check 80/95% coverage before and after go-live. Is the forecast *uncertainty* stable across the policy change even though the point accuracy is?
6. **Scale up.** Rebuild from raw TLC files back to 2022 (`src/ingest_tlc.py`). This gives two more years of holidays for the seasonality features, and lets us test zone-level and hourly targets, where a policy effect is more likely to be visible than in city-wide daily totals.
