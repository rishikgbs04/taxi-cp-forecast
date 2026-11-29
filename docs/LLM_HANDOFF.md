# Handoff guide for teammates and their coding assistants

Last updated: 2026-11-29 (Gate 4 has been run; calibration and interpretation added).

Read this before changing code. Part 1 says what changed after the Nov 11 checkpoint (commit `52d259f`).
Part 2 is what an LLM assistant must follow. Part 3 is the remaining work.

**How to use it:** start the assistant in the repository root and say:
> Read docs/LLM_HANDOFF.md, docs/protocol.md and README.md fully. Follow the rules in Part 2. Then do Gate N, step X only.

If this file and `docs/protocol.md` disagree, the protocol wins. If the code disagrees with either, stop and tell the team.

---

## Part 1. What changed and why

The research question and H1-H4 are as proposed. The raw data showed problems that break a simple
"2024 vs 2025" comparison, so data and evaluation were fixed first.

### Findings
| Finding | Consequence |
|---|---|
| Flex Fare trips (`payment_type = 0`) grew from about 2% of published-rule trips in 2023 to about 20% in 2025. Growth over Jan 5 - Aug 31, 2025 is +13.0% with them and -0.1% without | Report results with and without them |
| `fare_amount >= 0` removes Flex Fare rows recorded with negative fares: 16-19% of Flex Fare rows per quarter in 2025, about 3% in 2024, none in 2026. Cause unknown. The rise starts around Dec 30, 2024 | `corrected` rule |
| Flex Fare rows with missing distance: 29-36% in 2023 Q3-Q4, about 10% from 2025. They look like real trips | `inclusive` rule |
| Recording outages on 2022-09-17/18 and 2023-09-21 to 24 | Never fitted or scored; repaired only as lag inputs |
| 2024 is not a quiet control: Flex Fare share rose from about 4% to 15% by early April 2024 | Show several transitions |
| E0 and E1 trained past the first forecast origin | Fixed; E1 tables changed |
| The old 65-day before/after design has 95% half-widths of 4-14 pp | Diagnostic only |
| Forecasting Flex Fare and other trips separately was worse in all six cells tested | Dropped; do not retry |

### Code
| File | Change |
|---|---|
| `src/ingest_tlc.py` | Builds one month at a time; four count rules; zone, hour and segment outputs; manifest |
| `src/validate_panel.py` (new) | Raw panel against published aggregates: 14 trips off in 110.4M |
| `src/audit_filters.py` (new) | Which cleaning filter drops which rows, by month and payment type |
| `src/panel.py` (new) | `load_panel(rule, unit)`, outage repair, zone pooling (60 units) |
| `src/exposure.py` (new) | Zone groups: 37 inside, 7 adjacent, 219 outside |
| `src/features.py`, `src/models.py` | Any set of units; `log1p` option for zones with zero days; calendars from 2021 |
| `src/evaluate.py` | Bootstrap accepts zero actuals |
| `src/experiments.py` | Origin-safe E0 and E1 |
| `tests/test_panel.py` (new), `tests/test_ingest.py` | Leakage, zeros, pooling, outages, exposure, origin checks |
| `requirements-lock.txt` (new) | Exact versions, Python 3.12. Use this, not the loose file |

### Results that differ from the Nov 11 report
- Changed by the E1 training-end fix: `e1_*` tables, `e3_segment_metrics_real_cutoff.csv`, and figure 3.
- `e5_error_by_daytype.csv` was stale in the checkpoint commit and was refreshed.
- Other legacy tables reproduce to rounding error.
- Origin-safe E0 selects Ridge 1000 and LightGBM 7 leaves / 400 trees (`e0_selected_origin_safe.json`). Legacy tables
  keep Ridge 300 and 15 / 200 so they stay comparable with the reports. Gate 4 tunes again.

### Status
Gates 0-3 (lock, data, panels, exposure) are built. Gate 4 step 1 now has a
preliminary three-segment coverage simulation: `src/coverage_simulation.py` and
`docs/g4_bootstrap_coverage.md`. It flags undercoverage in several metrics;
zone-panel calibration is now implemented in `src/g4_complete.py` and reports
actual rates and Monte Carlo uncertainty. Gate 4 step 2 is implemented in
`src/e1_transitions.py` and `tests/test_transitions.py`: protocol windows,
outage-safe frozen arm fitting and synthetic null/injected-shift checks.
See `docs/g4_transition_validation.md`. Gate 4 step 4 is now implemented in
`src/g4_tuning.py` and has run on the inclusive 60-unit zone panel, validating
on October 2023 only. Scores, split dates and the shared selection are in
`g4_tuning.csv`, `g4_tuning_protocol.csv` and `g4_selected_hparams.json`.
Human signatures remain blank, but Akarsh has explicitly authorized proceeding
without them (see the protocol log). Real transition fitting is now implemented
in `src/g4_transitions.py` and has run: all four rules, three horizons, seven models and
four yearly arms, with annual and matched 240-day descriptive metrics. See
`docs/g4_frozen_arms.md`. Gate 4 completion now computes contrasts, inference,
primary Holm decisions and pre-policy pseudo-cutoffs via `bash run_gate4.sh`.
**H1/H2 point estimates are now computed. Do not describe them as unseen.**
Read [`docs/g4_interpretation.md`](g4_interpretation.md) before writing about them: with calibrated intervals (`src/g4_calibration.py`)
weekday mean H1 becomes "cannot tell"; LightGBM H1 equals the ordinary yearly change; H2 tracks Flex Fare, not toll exposure.
Coverage diagnostics and retrospective/overlapping pseudo-cutoff limitations
qualify the nominal results; completing the code does not guarantee 95% coverage.
The measured primary marginal coverages are below nominal 95%, so the coverage
validation criterion is not satisfied. Keep this qualification in later reports;
do not describe Gate 4 as having passed calibration.

---

## Part 2. Rules for LLM assistants

### Stop and ask a human first
1. **Gate 4 results are fixed.** They were run on 2026-11-24 from an unsigned draft (see the protocol status). Do not
   rerun Gate 4 with other settings, rules, models or blocks to get different decisions. Any new analysis of 2025 data
   is post-hoc: label it so, and log it in the protocol with the date. Never fill in the sign-off table for anyone.
2. **The September 2026 holdout.** Do not download, open or score it before Gate 8, and score it only once then.
   Use `--end 2026-08` in every command that writes to `data/raw`: a September file there would silently enter the panel.
3. **Anything in the protocol**: count rules, windows, units, primary cells, margin, tuning grid. Changes need team
   agreement and a dated line in the protocol log. Never change them because a result looks weak.
4. Overwriting a committed table or figure for a reason other than the task you were given.

### Always
- **No leakage.** For horizon `h`, training ends at first target - `h`. Features use only days up to the origin. For the
  new design, tune on October 2023 only, once, with the same setting for both arms. Every new experiment needs a test for this.
- **Outages.** `load_panel` repairs them as lag inputs. Call `drop_outages(...)` before fitting and scoring, because
  `build_features` does not do it.
- **Log.** Zone panels need `build_features(..., log1p=True)`. The three-segment panel keeps plain log.
- **Same units across rules.** Zones are selected on 2022 published trips. Do not reselect on evaluation years.
- **Four rules.** `inclusive` is the draft primary; report `published`, `corrected` and `nonflex` beside it. If conclusions
  differ, report the difference.
- **Claims.** Predictive, not causal. Outside zones are a comparator, not an untreated control. Report bias next to WAPE.
  "Cannot tell" is a valid result. Keep what was planned apart from what was added after seeing data.
- **Numbers.** Take every number from a committed table. If you have not run something, say so.
- **Outputs.** Keep legacy files. New experiments write new names with the gate in them (for example `g4_*`).
- **Reuse:** `fit_predict`, `_rows`, `_clean`, `model_zoo`, `walkforward_retrain`
  (`experiments.py`); `metrics`, `_block_idx` (`evaluate.py`); `event_windows` (`event_time.py`).

### Never
- Commit `data/raw`, `data/processed`, `data/holdout` or `data/geo/taxi_zones.zip` (all gitignored).
- Use `zones.parquet:in_cbd` as exposure. It was derived from post-toll fees and is a cross-check only.
- Use realized weather as a forecast input, or call any comparison zone "untreated".
- List an AI tool as commit author or co-author. Commits carry team members' names only. Disclose AI use wherever the
  course requires it.
- Push to `main`, force-push a shared branch, or merge a PR. Work on a branch and open a PR.

### Setup
Python 3.12. Use Bash (Git Bash on Windows).
```bash
python -m venv .venv
source .venv/bin/activate            # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements-lock.txt
for t in tests/test_*.py; do python "$t" || break; done     # no raw data needed
```
Raw data (about 3.3 GB, 59 files) is needed for Gate 4 and later:
```bash
python src/ingest_tlc.py download --service yellow --start 2021-10 --end 2026-08
python src/ingest_tlc.py build
python src/validate_panel.py         # must print PASS
python src/audit_filters.py
```
`zone_exposure.csv` is committed. Rebuilding it with `src/exposure.py` also needs `data/geo/taxi_zones.zip`
from the [TLC trip-data page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).

`bash run_all.sh` regenerates the checkpoint tables. Afterwards `git diff --stat` may show small floating-point changes.
Do not commit those.

### Done means
All test files pass, new code has a test, the output comes from one documented command, the README layout is updated,
and the PR lists what was not verified.

---

## Part 3. Remaining work

| Gate | Work | New files |
|---|---|---|
| 4 | Done: tuning, frozen arms, contrasts, Holm decisions, pseudo-cutoffs, coverage, calibration, interpretation | `g4_*.py` |
| 5 | Error causes: level vs pattern (bias removed), by channel, count rule and exposure. Descriptive | `src/error_causes.py` |
| 6 | E3 adaptation: frozen, weekly full retrain, sliding 4/12/26/52 weeks, policy-aware, drift-triggered, fine-tuning; recovery curve on later unseen weeks | `src/adaptation.py` |
| 6 | E4 drift: KS, MMD, Page-Hinkley, ADWIN. Thresholds from 2023 only; 2024 false alarms; delay after Jan 5, 2025. Report alarms around Dec 30 - Jan 1 apart, since recording changed then | `src/drift.py` |
| 7 | XGBoost; one small TCN; hourly 1/6/24 h (fallback: 3-hour bins); green, then HVFHV; lagged NOAA weather; ablations; Diebold-Mariano; zone error maps | per item |
| 8 | Score September 2026 once; "changes from the proposal" table; final report (due Dec 1, 2026) | report |

### Gate 4, in order
1. **Coverage simulation** on pre-policy data with no shift: 95% intervals should cover near 95%. Report the actual rate.
   Preliminary legacy-segment implementation and measured rates are in `docs/g4_bootstrap_coverage.md`.
   Review its undercoverage and limited panel scope before treating coverage as validated.
   Zone-panel diagnostics now run for both primary models, all rules and horizons;
   see `g4_zone_coverage.csv`. Report measured rates, including undercoverage.
2. **Tests with synthetic data:** windows start on Sunday, match by weekday and have 364 target days; training ends at
   first target - `h` and spans 364 days; the contrast recovers an injected shift and is near zero without one.
   Implemented; run `python src/e1_transitions.py --synthetic-check` and `python tests/test_transitions.py`.
3. **Check sign-off.** Not done: Akarsh overrode it on 2026-11-24; Rishik and Nitin had not signed.
4. **Tune** on October 2023 with the protocol grid; save the selection.
   Complete: `python src/g4_tuning.py` produced `g4_selected_hparams.json`.
   Reuse that selection for all arms; the command refuses to overwrite existing tuning outputs.
5. **Fit and score** control (first target 2024-01-07) and treatment (2025-01-05), then the 2022 to 2023 sensitivity and
   2025 to 2026 descriptive transitions, for all rules and horizons 1, 7 and 28.
   Implemented: `python src/g4_transitions.py`; outputs are `g4_transition_predictions.parquet`,
   `g4_transition_metrics.csv`, `g4_transition_fit_protocol.csv` and `g4_transition_fit_metadata.json`.
   Reuse those forecasts for inference instead of refitting. The 2023 sensitivity
   must be labeled retrospective because October 2023 tuning overlaps its evaluation.
6. **Estimate** H1 and H2 with a 28-day block bootstrap, 2,000 draws, all units resampled together, arms independent;
   7-day blocks as a check. Apply Holm to the four primary cells only, then the protocol decision rule.
   Implemented by `src/g4_complete.py`; `g4_contrasts.csv` retains bias and short-window point estimates;
   `g4_primary_decisions.csv` records four cells per block sensitivity, including open-zero Holm bounds.
7. **Show** pre-policy pseudo-cutoffs next to the intervals.
   Implemented: two feasible matched annual cutoffs for both primary models, all
   four rules and horizons. They are retrospective and highly overlapping.
   `g4_primary_and_pseudo.png` displays primary estimates/intervals alongside them.
8. **Calibrate and interpret.** `python src/g4_calibration.py apply` widens the saved intervals by the zone-panel factors
   (fixed before the run) and writes `g4_calibrated_*.csv` and `g4_interpretation.csv`. See `docs/g4_interpretation.md`.

Minimal pattern (one model, one arm):
```python
wide, group = load_panel("inclusive", "zone")            # group: unit -> inside / adjacent / outside
df = drop_outages(build_features(wide, h, use_lags=True, log1p=True))
end = first_target - pd.Timedelta(days=h)
train = _clean(_rows(df, end - pd.Timedelta(days=363), end))
test = _rows(df, first_target, first_target + pd.Timedelta(days=363))
model.fit(train)
yhat = model.predict(test, wide)
```

### Open items for people
- Decide how the report presents Gate 4: decisions of record as run, calibrated intervals beside them, and the
  comparison with years without a toll. Say that the protocol was not signed before the run.
- `g4_transition_predictions.parquet` is 64 MB, above GitHub's 50 MB warning size. Consider Git LFS or regenerating it.
- Open the [TLC data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf)
  and confirm that `payment_type = 0` is Flex Fare. This was taken from a search result only.
- Nobody knows why some Flex Fare rows have negative fares. Use the rules to bound it; do not invent a reason.
- Before using HVFHV, repeat the Flex Fare overlap check on at least six separate weeks. So far it covers about 1.5 days.
