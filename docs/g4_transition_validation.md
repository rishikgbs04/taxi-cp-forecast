# Gate 4: transition windows and synthetic validation

This implements step 2 of the team handoff. It adds reusable date plans and
in-memory fit/split helpers, plus a synthetic-only command that checks known
null and injected-shift cases. The draft protocol is unchanged. No real H1/H2
point estimates, new tuning, downloads or holdout access are part of this feature.

## Reproduction

```bash
python src/e1_transitions.py --synthetic-check
python -m unittest discover -s tests -v
```

The command uses toy data only; there is no real-data CLI mode. It writes:

- `results/tables/g4_transition_windows.csv`: 24 arm/horizon/matching plans.
- `results/tables/g4_transition_synthetic_checks.csv`: six known-answer cases.
- `results/tables/g4_transition_synthetic_metadata.json`: generator and environment.

All 47 tests pass, including 11 new transition tests and the existing ingestion
smoke check. The full legacy experiment pipeline is not rerun, and existing
result files are unchanged. Local verification uses Python 3.13; the locked
Python 3.12 environment remains unverified.

## Calendar rules

`ArmWindow` stores inclusive date boundaries. Every first target is a Sunday;
training spans 364 calendar days ending at `first_target - h`, for h = 1, 7, 28.
The horizon gap is excluded from fitting. Full evaluation spans are also 364
days, rather than 365 or a calendar-year offset, so leap years preserve weekday
alignment. The primary 2024 arm ends January 4, 2025; the 2025 arm ends January
3, 2026.

`protocol_windows` includes the January 8, 2023 sensitivity arm and the January
4-August 31, 2026 descriptive arm. The latter has 240 target days. With
`matched_descriptive=True`, every earlier arm is truncated to 240 target days
too. No plan extends into September 2026.

`aligned_targets` pairs the same numbered target day and verifies weekday
agreement, retaining outage positions for alignment. `arm_event_windows`
partitions each arm into days 1-7, 8-28, 29-90 and 91-364, cropping the final
window for descriptive arms. There is no extra day 365.

## Fit/split behavior

`prepare_arm` accepts a caller-supplied daily panel with fixed unit names. It
repairs known outages causally as lag inputs before building features and then
removes outage rows from both training and scoring. A 364-day calendar span
can therefore have fewer eligible label days. Missing dates, duplicate units,
invalid counts and insufficient warm-up history raise errors instead of silently
shortening an arm.

Zone-style panels default to log1p, permitting zero-count units. Plain log is
available explicitly for positive-count segment panels. Normalization follows
the supplied model. `fit_arm` fits one model once and forecasts every eligible
target/unit row; seasonal naive also receives the repaired lag-input series.
Frozen parameters do not freeze the observation stream: later targets can use
demand that has become available at their own origins.

These utilities support future implementation; they do not grant permission
to fit real study arms before the protocol sign-off. Unit selection and count
rules remain the panel loader's responsibility. Real-data bootstrap estimation
must retain calendar outage positions with zero contributions as specified by
the protocol; no such estimator is added here.

## Known-answer results

The command builds three toy units with daily demand proportional to weekday:
inside 100, adjacent 200 and outside 300, all multiplied by weekday number 1-7.
It fits a frozen weekday-mean baseline separately for the two primary arms.
There is no random seed because the generator is deterministic.

With no shift, both arms are predicted exactly and all contrasts are zero.
With a 25% inside-demand increase beginning on the treatment arm's first target,
the model still predicts the original level. Per weekday factor, total demand
is 625 and absolute error is 25, so the pooled WAPE contrast is 25/625 = 4 pp.
Inside WAPE is 25/125 = 20 pp and outside WAPE remains zero. Bias contrasts
have the opposite sign because the frozen baseline under-forecasts.

`g4_transition_synthetic_checks.csv` confirms these values at all three horizons:

| Toy scenario | Pooled WAPE contrast | Pooled bias contrast | Inside-minus-outside WAPE contrast | Inside-minus-outside bias contrast |
|---|---|---|---|---|
| No shift | 0 pp | 0 pp | 0 pp | 0 pp |
| Inside demand +25% | +4 pp | -4 pp | +20 pp | -20 pp |

These are synthetic arithmetic and forecasting checks, not policy findings or
an interval-coverage validation. The undercoverage identified by the previous
coverage simulation remains unresolved. The sign-off table remains blank.

## Checks and limits

Tests verify leap-year weekday matching, exact calendar lengths, descriptive
truncation, disjoint event windows, one frozen fit, training cutoffs, outage
repair/exclusion, zero-count units and known contrast recovery. An integration
test changes all demand after the first origin and verifies unchanged training
rows, first-target design matrices and first forecasts for normalized Ridge.

The synthetic cases do not validate actual zone counts, exposure assignments,
trip-count rules, October 2023 tuning, inference, multiplicity adjustment or
real transition estimates. Those remain later Gate 4 work after coverage review
and team sign-off.
