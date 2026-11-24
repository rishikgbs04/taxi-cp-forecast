# E0/E1 temporal evaluation protocol

This implements the training and selection correction requested in Section 12
of the November 11 checkpoint PDF. It completes the E0/E1 protocol correction;
the historical-control and finer spatial analyses remain open.

For target date `t` and horizon `h`, labels and demand inputs must be observable
by `t - h`. Observations on the origin date are assumed available, consistently
with the existing daily forecasting task.

## E0 selection

October 1-31, 2024 remains the validation window, with the same candidate grid
and average-WAPE selection rule. Each horizon has its own frozen training end:

| Horizon | Last training label | First validation target |
|---|---|---|
| 1 | September 30, 2024 | October 1, 2024 |
| 7 | September 24, 2024 | October 1, 2024 |
| 28 | September 3, 2024 | October 1, 2024 |

These boundaries are exported to `results/tables/e0_protocol.csv`. E0-selected
settings remain available for the later walk-forward experiments, whose first
origins follow the validation period.

## E1 and diagnostic placebos

Each cutoff retains the existing 65-day pre and post windows and one frozen fit
shared by both windows. Training ends at `pre_start - h`, rather than
`pre_start - 1`. Per-target demand inputs still advance to that target's origin.
The 2026 diagnostic retains its March 2025 training start.

E1 now explicitly uses the existing model defaults: Ridge alpha 1, LightGBM
15 leaves and 400 trees, with the other model defaults unchanged. These fixed
baseline settings bypass E0 for every cutoff and horizon. October tuning
overlaps or follows the early placebo evaluations, so E0 cannot legitimately
select their settings. Choosing a fixed diagnostic baseline now does not create
an untouched holdout or establish that it was registered before inspecting data.
The selected settings and all window boundaries are exported to
`results/tables/e1_protocol.csv`.

The rerun preserves holiday-excluded sensitivity estimates and block-bootstrap
comparisons. January 2026 is a same-season post-policy diagnostic, not an
untreated control. No causal policy conclusion follows from these comparisons;
the matched 2023-to-2024 control requires additional history.

## Reproduction and checks

Activate the project environment and run `bash run_all.sh` to regenerate E0,
E1 and dependent outputs. Run `python -m unittest discover -s tests -v` for
regression checks. The origin tests cover every E0 candidate and every E1
cutoff/horizon, verify 65-day evaluation coverage, and deliberately replace the
global E0 settings to check that E1 does not consume them.

The original checkpoint PDF is a historical artifact and has not been edited.
Its E1 numbers and statements about the pending protocol correction are
superseded by this implementation and the regenerated result tables.
The corrected E0 run also changes the selected hyperparameters, so downstream
tables and figures are regenerated together; old checkpoint numbers for those
experiments must not be combined with the new selection.

## Rerun observations

E0 now selects Ridge alpha 1000 and LightGBM 7 leaves / 400 trees (previously
300 and 15 / 200). The h = 1 tuning scores reproduce the prior results to
numerical precision; the h = 7 and 28 training boundaries change.

Of the 21 model/horizon cells per cutoff, raw post-window WAPE exceeds
pre-window WAPE in 3 cells at the real cutoff, 8 at September 2024, 9 at
October 2024, and 7 at January 2026. These counts describe direction only;
they do not establish statistical significance or a policy effect. E1 changes
both training boundaries and settings, so its new versus old scores cannot be
attributed solely to the origin correction.

The E1 output contains 32,760 predictions: four cutoffs, seven models, three
horizons, two 65-day windows and three segments. All predictions are finite
and positive, with unique keys and complete daily coverage.

## Verification

The full `run_all.sh` pipeline passes, including 18 regression tests and the
3,970-trip synthetic ingestion smoke test. Across all five saved forecast
Parquet files, 277,380 predictions are finite and positive with unique keys.
The adopted monthly LightGBM baseline reproduces in the anomaly-indicator
experiment to numerical precision. CSV outputs contain no infinities, and
estimated confidence intervals have no missing bounds. Short-window intervals
remain intentionally unavailable where `ci_status` is `insufficient_days`.

The local NumPy/scikit-learn backend emitted matrix-multiplication runtime
warnings during the runs; the checks above found no nonfinite forecast outputs.
The h = 1 tuning scores also reproduce the previously committed results.
