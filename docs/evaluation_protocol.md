# E0/E1 temporal evaluation diagnostics

This documents the checkpoint's 65-day diagnostic, distinct from the draft
core H1/H2 design in [protocol.md](protocol.md). The team protocol and
[handoff](LLM_HANDOFF.md) govern future experiments. No protocol choices,
sign-off entries or holdout data were changed during merge resolution.

## Origin boundaries

For target `t` and horizon `h`, demand features use observations at or before
`t - h`. E0 fits end on September 30 / September 24 / September 3, 2024 for
October 1 validation at h = 1 / 7 / 28. `e0_protocol.csv` records the boundaries.
Origin-safe tuning selects Ridge alpha 1000 and LightGBM 7 leaves / 400 trees;
results are saved in `e0_tuning_origin_safe.csv` and `e0_selected_origin_safe.json`.
Tuning neither mutates the active legacy settings nor overwrites their files.

Both E1 diagnostics freeze fitting at `pre_start - h` for the 65-day pre-window
and share that fit with the 65-day post-window. Demand inputs advance with each
target's origin. January 2026 is a post-policy diagnostic, not an untreated control.

## Separate outputs

The source main's legacy artifacts and settings (Ridge 300, LightGBM 15 leaves /
200 trees) are retained for report comparability. `bash run_all.sh` follows that
legacy convention and records corrected E0 selection separately. Legacy E1 uses
those settings and remains diagnostic because October selection overlaps or
follows the earlier placebo windows.

The independent fixed-baseline E1 diagnostic uses Ridge alpha 1 and LightGBM
15 leaves / 400 trees, bypassing E0 at every cutoff. Reproduce it with:

```bash
python src/experiments.py --fixed-e1
PYTHONPATH=src python -c 'from figures import fig3_placebo; fig3_placebo(fixed_baseline=True)'
```

Outputs are `results/tables/e1_fixed_baseline_{predictions.parquet,metrics.csv,
degradation.csv,segment_metrics.csv,protocol.csv}` and
`results/figures/fig3_fixed_baseline_bias_shift.png`. Running this command does
not tune E0 or regenerate the legacy E1/E2 outputs. The fixed settings are a
present-day diagnostic choice, not a registered holdout design.

Among the 21 model/horizon cells at each cutoff, raw WAPE increases after the
cutoff in 3 real-cutoff cells, 8 September 2024 cells, 9 October 2024 cells and
7 January 2026 cells. These counts describe direction, not significance or a
policy effect. The 32,760 saved fixed-baseline forecasts are finite and positive
with complete 65-day windows and unique keys.

## Merge reconciliation

Source main `1c55b8b` independently corrected E0/E1 origins and introduced panel,
ingestion and exposure infrastructure. Its handoff preserves legacy artifacts.
The merge therefore retains those legacy files, keeps the independent E1
baseline under separate filenames, and retains the origin regression tests and
protocol metadata. The broad downstream retuning from the earlier fork commit
is superseded by the source main's preserved legacy outputs.

The earlier full pipeline and its 18 tests passed before merging. After merging,
all available tests are rerun against the combined code; the full expensive
experiment pipeline is not rerun for conflict resolution. The local environment
is Python 3.13; the team reproducibility target is the Python 3.12 lockfile.
