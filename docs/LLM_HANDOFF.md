# Handoff guide for teammates and their coding assistants

Last updated: 2026-11-24 (Gate 4 code, calibration, LightGBM as the only primary model).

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
| Plain block-bootstrap intervals are too narrow. On simulated years without any change, 95% intervals cover zero 44-48% of the time for weekday mean and 82-92% for LightGBM | Calibrated intervals (`g4_calibration.csv`) |
| Weekday mean has calibrated half-widths of 12-18 pp and, as a primary cell, found a 10 pp shift only 21-32% of the time (`g4_power.csv` at commit `bc37a41`) | Secondary reference only |
| Least squares understates how long errors persist, so a first calibration was still too narrow | Bias correction added, results rerun |

### Code
| File | Change |
|---|---|
| `src/ingest_tlc.py` | Builds one month at a time; four count rules; zone, hour and segment outputs; manifest |
| `src/validate_panel.py` (new) | Raw panel against published aggregates: 14 trips off in 110.4M |
| `src/audit_filters.py` (new) | Which cleaning filter drops which rows, by month and payment type |
| `src/panel.py` (new) | `load_panel(rule, unit)`, outage repair, zone pooling (60 units); `groups="mta"` for the official zone list |
| `src/exposure.py` (new) | Zone groups: 37 inside, 7 adjacent, 219 outside |
| `src/features.py`, `src/models.py` | Any set of units; `log1p` option for zones with zero days; calendars from 2021 |
| `src/evaluate.py` | Bootstrap accepts zero actuals |
| `src/experiments.py` | Origin-safe E0 and E1 |
| `src/e1_transitions.py`, `src/coverage_simulation.py` (new, Akarsh) | Transition windows, checked arm fitting, synthetic shifts; three-segment coverage simulation |
| `src/g4_estimate.py` (new) | Gate 4: `tune`, `coverage`, `power`, and the locked `estimate` command |
| `tests/test_g4_estimate.py` (new) | 25 tests: windows, leakage, H1/H2 math, Holm, calibration, sign-off lock, full `estimate` run on synthetic demand |
| `tests/test_panel.py` (new), `tests/test_ingest.py` | Leakage, zeros, pooling, outages, exposure, origin checks |
| `requirements-lock.txt` (new) | Exact versions, Python 3.12. Use this, not the loose file |

### Results that differ from the Nov 11 report
- Changed by the E1 training-end fix: `e1_*` tables, `e3_segment_metrics_real_cutoff.csv`, and figure 3.
- `e5_error_by_daytype.csv` was stale in the checkpoint commit and was refreshed.
- Other legacy tables reproduce to rounding error.
- Origin-safe E0 selects Ridge 1000 and LightGBM 7 leaves / 400 trees (`e0_selected_origin_safe.json`). Legacy tables
  keep Ridge 300 and 15 / 200 so they stay comparable with the reports. Gate 4 tunes again.

### Gate 4 design and what it can detect
Primary test: **lagged LightGBM, H1 and H2, 1 day ahead, zone panel, inclusive rule** (two cells, Holm-adjusted). Weekday
mean and all other models, horizons and rules are secondary. Tuned on October 2023: Ridge 10, LightGBM 31 leaves / 400 trees.

| LightGBM, 1 day ahead (simulated) | H1 | H2 |
|---|---|---|
| Calibrated 95% half-width | 1.3-1.5 pp | 2.2-2.3 pp |
| Coverage after calibration | 94-95% | 94-99% |
| Finds a 2 pp shift | 64-79% | 30-35% |
| Finds a 3 pp shift | 95-97% | 70-71% |
| Finds a 5 pp shift | 100% | 99% |
| Says "not supported" when nothing changed | 41-58% | 3-8% |

- Any false "supported" in the two cells: 2-4%.
- H2 can be supported or undecided, but hardly ever shown to be within the 2 pp margin.
- Not fixable: if whole years differ at random by 10% in error level, H1 coverage falls to 65-74%. H2 is hardly affected
  when that effect is common to all zones.

Sources: `g4_coverage.csv`, `g4_power.csv`, `g4_tuning.csv`. Ranges cover the two pre-policy years used. H1 shifts are added to
all zones, H2 shifts to inside zones only.

### Status
- **Gates 0-3** (lock, data, panels, exposure): built.
- **Gate 4:** code, tests, tuning, coverage and power done. `estimate` stays locked until sign-off. Two pieces:
  - Akarsh: `src/e1_transitions.py` (windows, arm fitting, synthetic checks) and `src/coverage_simulation.py` (preliminary
    coverage on three segments). See `docs/g4_transition_validation.md` and `docs/g4_bootstrap_coverage.md`. These found
    undercoverage and asked for a repeat on the zone panel.
  - Nitin: `src/g4_estimate.py` does that repeat on the 60-unit zone panel, calibrates the intervals, and holds the locked
    estimator. Use its coverage numbers for the zone-panel study.
  - Tests check that both use the same training and target windows, and give the same LightGBM forecasts.
- **Gate 5 onward:** not started.

**Under the new design, no excess-degradation (H1) or exposure-contrast (H2) estimate has been computed.** The
checkpoint results for 2025 had been seen earlier; the protocol lists everything that was looked at.

---

## Part 2. Rules for LLM assistants

### Stop and ask a human first
1. **Gate 4 before sign-off.** If any row of the sign-off table in `docs/protocol.md` has no date, do not compute, print or
   plot H1 or H2 point estimates. `g4_estimate.py estimate` refuses to run. Do not bypass it: no edits to the lock, no
   calling `excess` on real 2024 and 2025 arms, no scoring both arms in a notebook. Never fill in the table for anyone.
   Interval widths and simulated data are fine.
2. **The September 2026 holdout.** Do not download, open or score it before Gate 8, and score it only once then.
   Use `--end 2026-08` in every command that writes to `data/raw`: a September file there would silently enter the panel.
3. **Anything in the protocol**: count rules, windows, units, primary cells, margin, tuning grid, calibration factors. Once
   signed it is frozen. Changes need team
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
- **Intervals.** Use calibrated intervals for 364-day comparisons. `g4_excess.csv` and `g4_sensitivity.csv` will mark them
  `calibrated`; event windows, 240-day and 7-day-block rows are not calibrated and must be described as such. Never quote
  the plain bootstrap as the main interval, or compute factors from 2025 data.
- **Numbers.** Take every number from a committed table. If you have not run something, say so.
- **Outputs.** Keep legacy files. New experiments write new names with the gate in them (for example `g4_*`).
- **Reuse:** `predict_arm`, `frames`, `zoo`, `excess`, `holm` (`g4_estimate.py`); `_rows`, `_clean`,
  `walkforward_retrain` (`experiments.py`); `metrics`, `_block_idx` (`evaluate.py`); `event_windows` (`event_time.py`).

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
for t in tests/test_*.py; do python "$t" || break; done     # nine files, no raw data needed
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

Gate 4 commands (raw build needed; run from the repository root):
```bash
python src/g4_estimate.py tune        # 1-2 min; writes g4_tuning.csv, g4_selected_hparams.json
python src/g4_estimate.py coverage    # about 12 min; writes g4_calibration.csv, g4_coverage.csv
python src/g4_estimate.py power       # about 3 min; writes g4_power.csv
python src/g4_estimate.py estimate    # after sign-off only
```
The first three are already run and committed. Do not rerun `tune` or `coverage` after sign-off to get different settings.

`bash run_all.sh` regenerates the checkpoint tables. Afterwards `git diff --stat` may show small floating-point changes.
Do not commit those.

### Done means
All test files pass, new code has a test, the output comes from one documented command, the README layout is updated,
and the PR lists what was not verified.

---

## Part 3. Remaining work

| Gate | Work | New files |
|---|---|---|
| 4 | E1 and E2 core: H1, H2 (code done, estimates locked until sign-off) | exists |
| 5 | Error causes: level vs pattern (bias removed), by channel, count rule and exposure. Descriptive | `src/error_causes.py` |
| 6 | E3 adaptation: frozen, weekly full retrain, sliding 4/12/26/52 weeks, policy-aware, drift-triggered, fine-tuning; recovery curve on later unseen weeks | `src/adaptation.py` |
| 6 | E4 drift: KS, MMD, Page-Hinkley, ADWIN. Thresholds from 2023 only; 2024 false alarms; delay after Jan 5, 2025. Report alarms around Dec 30 - Jan 1 apart, since recording changed then | `src/drift.py` |
| 7 | XGBoost; one small TCN; hourly 1/6/24 h (fallback: 3-hour bins); green, then HVFHV; lagged NOAA weather; ablations; Diebold-Mariano; zone error maps | per item |
| 8 | Score September 2026 once; "changes from the proposal" table; final report (due Dec 1, 2026) | report |

### Suggested split
Separate files keep merge conflicts small. Gates 5-7 may be built and tested on synthetic or pre-policy data before
sign-off. They must not show 2025 against 2024 errors before then.

| Who | Work |
|---|---|
| Nitin | Gate 4 estimates, then Gate 5 |
| Rishik | Gate 6, E3 adaptation |
| Akarsh | Gate 6, E4 drift |
| Whoever is free | Gate 7: weather, XGBoost, Diebold-Mariano, zone error maps first |

If time runs short, cut in this order: TCN, HVFHV, hourly, green taxis, and say so in the report. Keep Gate 4, E3, E4 and
the September check.

### Finishing Gate 4
Done: coverage simulation, calibration, power, synthetic tests, tuning.
1. **Check sign-off.** Stop here if the table is not complete.
2. **Run** `python src/g4_estimate.py estimate`. It scores all four arms (2022-23 to 2025-26) for every rule and
   horizon, and writes:

| Output | Content |
|---|---|
| `g4_primary.csv` | The two primary cells: estimate, 95% and Holm intervals, decision |
| `g4_excess.csv` | All models, rules, horizons and comparisons |
| `g4_metrics.csv` | WAPE and bias by arm, model and group |
| `g4_event_windows.csv` | Days 1-7, 8-28, 29-90, 91-364. Descriptive |
| `g4_unit_excess.csv` | Change by zone, with the 2024 touch share |
| `g4_sensitivity.csv` | Holiday-v2 features; official MTA zone list |
| `g4_pseudo_cutoffs.csv` | Pre-policy pseudo arms |
| `g4_primary_predictions.parquet` | Forecasts behind the primary cells |

3. **Read the decision as written** in `g4_primary.csv`. Do not rerun with other settings because of it.
4. **Report** pseudo arms beside the intervals, bias beside WAPE, all four count rules, and the limits listed in the protocol.

Minimal pattern for later gates (one model, one arm):
```python
wide, group = load_panel("inclusive", "zone")            # group: unit -> inside / adjacent / outside
fr = frames(wide, h)                                     # log1p features, outage days dropped
pred = predict_arm(fr, wide, first_target, h, zoo(h, load_tuned()))
```
`predict_arm` trains on the 364 days ending at first target - `h` and raises an error if an arm runs out of data.

### Open items for people
- Agree on `inclusive` as primary, the 2 pp margin, interval calibration and LightGBM as the only primary
  model, then sign `docs/protocol.md` with a YYYY-MM-DD date. Each member signs their own row. Sign the version that
  contains calibration and LightGBM as the only primary model; earlier versions are outdated.
- In the report, state that weekday mean was moved to secondary before any H1 or H2 estimate, but after checkpoint results
  for 2025 had been seen.
- Gate 4 now has two arm-fitting paths (`fit_arm` and `predict_arm`). They agree; decide whether to keep both.
- Open the [TLC data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf)
  and confirm that `payment_type = 0` is Flex Fare. This was taken from a search result only.
- Nobody knows why some Flex Fare rows have negative fares. Use the rules to bound it; do not invent a reason.
- Before using HVFHV, repeat the Flex Fare overlap check on at least six separate weeks. So far it covers about 1.5 days.
