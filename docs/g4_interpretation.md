# Gate 4: how to read the H1 and H2 results

This note adds two things to the Gate 4 results in [`g4_frozen_arms.md`](g4_frozen_arms.md) and
`results/tables/g4_findings.txt`. It changes no estimate.

1. **Calibrated intervals.** The same bootstrap draws as `g4_complete.py`, widened by the zone-panel calibration factors.
2. **Comparisons with years without a toll.** These say whether 2025 differs from an ordinary year.

Reproduce with `python src/g4_calibration.py apply`. It reads the saved forecasts, first checks that it reproduces
`g4_contrasts.csv` and `g4_primary_decisions.csv` exactly, then writes `g4_calibrated_contrasts.csv`,
`g4_calibrated_primary.csv` and `g4_interpretation.csv`. All numbers below come from those files.

## Timing, stated plainly
- Calibration factors (`g4_calibration.csv`) were committed on 2026-11-24 at 18:48 EST and published in PR 8 at 19:19.
- Gate 4 estimates were first committed at 19:59, without team sign-off.
- The factors therefore did not depend on the results. Choosing to report calibrated intervals was decided after the
  results were seen, so they are a sensitivity check, not the registered analysis.
- The decisions of record are those in `g4_primary_decisions.csv`.

## Primary cells: as run, and calibrated
Inclusive zones, 1 day ahead, 28-day blocks, four-cell Holm-compatible bounds. pp = percentage points of WAPE.

| Cell | Estimate | Decision as run | Calibration factor | Calibrated Holm bounds | Calibrated decision |
|---|---|---|---|---|---|
| Weekday mean, H1 | +5.15 pp | supported | 3.02 | -5.75 to +16.57 | cannot tell |
| Weekday mean, H2 | -8.36 pp | not supported | 3.15 | -16.95 to 0 (open) | not supported |
| LightGBM, H1 | +1.09 pp | cannot tell | 1.19 | -0.53 to +2.35 | cannot tell |
| LightGBM, H2 | -5.09 pp | not supported | 1.45 | -8.08 to 0 (open) | not supported |

Only weekday mean H1 changes. Its "supported" relies on intervals that, in simulated years without any change, covered
zero only 44-48% of the time. The coverage check in `g4_zone_coverage.csv` reports 88-93% because it resamples 28-day
pieces of 2024, which removes the slow drift that a frozen weekday mean accumulates.

Across all 336 unadjusted 364-day contrasts (four rules, three horizons, seven models, two comparisons), calibration
moves 89 from a decided outcome to "cannot tell" and none the other way.

## H1 looks like an ordinary year
WAPE change in pp, 1 day ahead. Columns 2-4 contain no toll: the 2023-to-2024 transition and the two pre-policy
pseudo-cutoffs.

| Model, rule | 2024 to 2025 (H1) | 2023 to 2024 | Pseudo 2023-12-24 | Pseudo 2023-12-31 | 2025 to 2026 (240 days) |
|---|---|---|---|---|---|
| LightGBM, inclusive | +1.09 | +1.07 | +1.08 | +1.14 | -1.04 |
| LightGBM, published | +0.46 | +1.06 | +1.03 | +1.00 | -0.25 |
| LightGBM, nonflex | -0.52 | -0.03 | -0.01 | +0.04 | +1.65 |
| Weekday mean, inclusive | +5.15 | +1.91 | +2.09 | +1.95 | -4.96 |
| Weekday mean, nonflex | -0.16 | -0.99 | -0.76 | -0.92 | +4.59 |

- **LightGBM:** error grows by about 1 pp every year, and 2025 matches that in size. Gate 5
  ([`g5_error_causes.md`](g5_error_causes.md)) shows it differs in kind: in 2025 it is mostly a level error (forecasts
  too low), outside the toll zone, and absent without Flex Fare. H1 measures 2025 against 2024, so it is
  near the ordinary yearly change, not near zero by chance.
- **Weekday mean:** a frozen level model degrades more in 2025 (+5.2 against about +2 in other years). Its intervals
  are too wide to call this, and the extra loss disappears without Flex Fare trips.
- **Bias:** 2025 forecasts are lower than actual demand (H1 bias -2.3 pp for LightGBM, -9.2 for weekday mean). That fits
  the growth in recorded Flex Fare trips.

## H2 is a Flex Fare effect, not a toll-exposure effect
| Model, rule | 2024 to 2025 (H2) | 2023 to 2024 | Pseudo 2023-12-24 | Pseudo 2023-12-31 | 2025 to 2026 (240 days) |
|---|---|---|---|---|---|
| LightGBM, inclusive | -5.09 | -0.30 | -0.32 | -0.28 | +4.62 |
| LightGBM, corrected | -4.27 | -0.40 | -0.32 | -0.35 | +3.73 |
| LightGBM, published | -3.16 | -0.44 | -0.35 | -0.32 | +2.88 |
| LightGBM, nonflex | -0.34 | -0.22 | -0.21 | -0.27 | -0.53 |
| Weekday mean, inclusive | -8.36 | -2.64 | -2.43 | -2.56 | +10.93 |
| Weekday mean, nonflex | -1.74 | -0.19 | -0.12 | -0.14 | -0.72 |

- **Wrong direction.** H2 is negative, so forecasts degraded more *outside* the toll zone, not inside.
- **Specific to 2025.** The years without a toll are near zero.
- **Tracks the count rule.** The effect grows as more Flex Fare rows are counted (published, corrected, inclusive), and
  almost vanishes when Flex Fare is removed (nonflex).
- **Reverses in 2026.**
- **Bias.** H2 bias is +7.6 pp for LightGBM: outside zones were under-forecast more than inside zones in 2025.

The most likely reading: Flex Fare trips grew, and were recorded unevenly in 2025, mostly outside the toll zone. This is
a data and channel effect. The report should not describe H2 as evidence that toll exposure concentrated or reduced
forecast errors.

## Limits
- One yearly transition per comparison; the pseudo-cutoffs overlap each other and the 2023-to-2024 arm.
- Calibration factors come from a model of daily errors fitted to one year at a time. A factor learned on one year gave
  85-99% LightGBM coverage on the other.
- The TLC yellow-taxi data dictionary dated March 18, 2025 lists `payment_type` 0 = Flex Fare trip (checked
  2026-11-29). It does not say what code 0 meant in earlier years' records.
