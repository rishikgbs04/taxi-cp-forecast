# Gate 5: what kind of error grew in 2025?

Code: `src/g5_error_causes.py`; tests: `tests/test_g5.py`. Run `python src/g5_error_causes.py` (needs the saved Gate 4
forecasts; under a minute). Outputs: `g5_error_parts.csv` (each arm) and `g5_error_changes.csv` (changes).

## Method
The frozen Gate 4 forecasts (1 day ahead) are split into two parts:
- **Level:** error from forecasting a zone unit too high or too low over a calendar month.
- **Pattern:** the error left after rescaling each unit's forecasts to match its actual total in that month.

The rescaling uses the actuals, so this describes errors after the fact; the parts are not causal shares. A
whole-year rescaling ("unit-year") is also in the tables. Designed and tested (`253dbc1`) after the Gate 4 results were
seen, before this split was run.

## Result
Change in WAPE (pp), LightGBM, unit-month split. Source: `g5_error_changes.csv`.

| Change | Rule | Zones | WAPE | Level | Pattern | Bias |
|---|---|---|---|---|---|---|
| 2024 to 2025 (H1) | inclusive | all | +1.09 | +0.74 | +0.35 | -2.29 |
| | | inside | -0.37 | -0.04 | -0.33 | -0.09 |
| | | outside | +4.71 | +2.61 | +2.10 | -7.69 |
| | nonflex | all | -0.52 | -0.04 | -0.48 | +0.59 |
| 2023 to 2024 | inclusive | all | +1.07 | +0.06 | +1.01 | -0.94 |
| | | inside | +1.02 | +0.09 | +0.93 | -0.96 |
| | | outside | +1.32 | +0.02 | +1.30 | -0.84 |

- **Same size, different kind.** The 2025 change (+1.09 pp) matches the ordinary 2024 change (+1.07). In 2024 it was almost all
  pattern, spread evenly across zones. In 2025 it is mostly level (+0.74 of +1.09): forecasts too low.
- **The 2025 change is outside the toll zone.** Outside zones worsen by 4.7 pp with forecasts 7.7 pp too low. Inside
  zones get slightly better (-0.37).
- **Without Flex Fare there is no level change** (nonflex: level -0.04, WAPE -0.52).
- **Weekday mean shows the same, more strongly.** Inclusive H1 +5.15 pp, of which +5.59 is level, and +11.67 level
  outside. In 2023 to 2024: +0.83 level.

So the 2025 degradation is an under-forecast of trips outside the toll zone, and only appears when Flex Fare trips are
counted. Together with Gate 4 (H2 negative, near zero without Flex Fare) and Gate 6 (retraining helps only with Flex
Fare), this points to growth in recorded Flex Fare trips outside the zone, not to the toll.

## Limits
- One transition each; descriptive, no intervals.
- Month boundaries are arbitrary; the unit-year split in the tables gives the same direction.
- The TLC yellow-taxi data dictionary dated March 18, 2025 lists `payment_type` 0 = Flex Fare trip (checked
  2026-11-29). It does not say what code 0 meant in earlier years' records.
