# Gate 4: preliminary bootstrap coverage diagnostic

Historical diagnostic: the three-segment results below are preserved unchanged.
The subsequent zone-panel calibration is implemented by `src/g4_complete.py`
and saved as `g4_zone_coverage*`. See the completion section in
[`g4_frozen_arms.md`](g4_frozen_arms.md#gate-4-completion-inference-and-diagnostics)
for the current scope and limitations. Statements below about locally missing
data and pending work describe the earlier preliminary run.

This completes a first implementation of Gate 4 step 1 in the team handoff.
It measures interval coverage on a known-zero synthetic contrast. It does not
compute real H1/H2 estimates, change the draft protocol, or access the holdout.
Several intervals under-cover; the results do not establish that the coverage
gate has been satisfied for the planned zone-panel study.

## Reproduction

From the project environment:

```bash
python src/coverage_simulation.py --simulations 500 --resamples 2000 --seed 20261124
python -m unittest discover -s tests -v
```

The implementation requires only NumPy, pandas and the saved fixed-baseline
forecasts. It does not refit models or require raw TLC downloads. Outputs:

- `results/tables/g4_bootstrap_coverage.csv`: measured coverage and Monte Carlo intervals.
- `results/tables/g4_bootstrap_coverage_runs.csv`: synthetic contrasts and interval bounds for every trial.
- `results/tables/g4_bootstrap_coverage_metadata.json`: source hash, dates, settings and environment.

The current local environment is Python 3.13; the team's locked Python 3.12
environment has not been verified for this feature. The full legacy experiment
pipeline was not rerun, and existing result files are unchanged.

## Design

Calibration uses the fixed-baseline, unnormalized LightGBM at h = 1 from the
September 2024 placebo: June 28 through November 4, 2024, 130 consecutive dates.
The source is `e1_fixed_baseline_predictions.parquet`; the implementation rejects
post-policy dates, missing units, missing days, duplicate keys and invalid counts
in its calibration slice. The already-tested source forecasts use origin-safe
training and fixed settings independent of E0.

Each of 500 trials creates two independent synthetic 364-day arms. Both draw
28-day circular blocks from the same empirical population of daily actuals and
forecast errors. Circular sampling makes every source date equally likely at
each synthetic position. This preserves the joint three-segment observations
and within-block dependence, while both arms have the same population law.
Therefore all four population contrasts are exactly zero, despite finite-sample
contrasts varying between trials. This is an empirical null generator, not a
simulation of the policy mechanism or a fitted forecasting model.

Inference uses the existing `_block_idx` moving-block sampler: noncircular
blocks, 2,000 draws, 28 days primary and 7 days as sensitivity. The two arms
are resampled independently; all units and metric components of a day share
one draw within an arm. Prefix sums reproduce the sampler's totals exactly,
including its final partial block. Percentile intervals are two-sided 95% and
unadjusted. Generator and inference streams are independent and reproducible;
changing the inference block list does not change the simulated arms.

The metrics are treatment-minus-control pooled WAPE and bias, plus the
inside-minus-outside difference of those contrasts. Absolute errors are computed
per segment before pooling. Crossing trips contribute to pooled metrics and
are not relabeled as the new adjacent exposure group.

## Measured coverage

These percentages come directly from `g4_bootstrap_coverage.csv`. Monte Carlo
bounds are 95% Wilson binomial intervals across the 500 independent trials;
they describe simulation uncertainty, not uncertainty about real policy effects.

| Metric | 28-day coverage (MC interval) | 7-day coverage (MC interval) |
|---|---|---|
| Pooled WAPE contrast | 92.6% (89.97-94.58%) | 91.8% (89.06-93.90%) |
| Pooled bias contrast | 91.8% (89.06-93.90%) | 89.2% (86.17-91.63%) |
| Inside-minus-outside WAPE contrast | 95.8% (93.66-97.24%) | 98.6% (97.14-99.32%) |
| Inside-minus-outside bias contrast | 90.6% (87.72-92.86%) | 81.2% (77.54-84.38%) |

For this fixed generator, nominal 95% lies above the Monte Carlo interval for
pooled WAPE and both bias contrasts with 28-day inference blocks. The group
WAPE contrast is consistent with nominal coverage. Seven-day results vary
further, with overcoverage of the group WAPE contrast and undercoverage of bias.
No block length, interval method or protocol choice was altered in response.

## Limits and next work

Only three legacy segments and one model/horizon calibrate this diagnostic.
The 60-zone raw panel is absent locally. The new geofence exposure groups,
four count rules, primary model cells and full range of temporal dependence
are not represented. The source is short and contains its observed calendar
and level variation; circular blocks also introduce synthetic joins. Coverage
depends on that generator, so neither the favorable nor unfavorable rates are
universal statements about the planned study.

Review these results and repeat calibration on appropriate pre-policy zone
panels before relying on nominal intervals in that study. Gate 4's transition
window tests remain a separate next feature. The sign-off table in
`docs/protocol.md` remains blank, so real H1/H2 point estimation is still pending.

## Verification

All 36 tests pass, including eight new checks for pre-policy calibration,
complete coverage, noncancelling pooled errors, equivalence to the existing
bootstrap sampler, independent-arm draws, a known synthetic shift, reproducibility,
invalid inputs and Monte Carlo uncertainty. The source checksum is recorded
in metadata. No legacy tables or figures are overwritten.
