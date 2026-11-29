"""Gate 5: what kind of forecast error grew in 2025, level or pattern? Descriptive.

    python src/g5_error_causes.py

Uses the saved frozen Gate 4 forecasts (1 day ahead; LightGBM and weekday mean; all four count rules).
Each forecast is split into two parts:
  pattern  WAPE left after each zone unit's forecasts are rescaled to match that unit's actual total, separately for
           each calendar month ("unit-month"), or once for the whole arm ("unit-year")
  level    WAPE minus pattern: error from forecasts that are too high or too low for a unit over that period
The rescaling uses the actuals, so it is an after-the-fact description, not a forecast. The two parts are not causal
shares. Changes are shown for 2024 to 2025 (H1) and, as an ordinary year, 2023 to 2024, overall and by exposure group.
"""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data import RESULTS
from ingest_tlc import RULES
from panel import GROUPS

TABLES = RESULTS / "tables"
MODELS = ("LightGBM", "Weekday mean")
SCALES = {"unit-month": "M", "unit-year": None}
COMPARISONS = {"2024 to 2025 (H1)": (2024, 2025), "2023 to 2024": (2023, 2024)}


def level_corrected(pred, scale):
    """Forecasts rescaled so each unit's total matches its actual total within each period."""
    keys = ["segment"] + (["period"] if scale else [])
    p = pred.assign(period=pred.date.dt.to_period(scale)) if scale else pred
    totals = p.groupby(keys)[["y", "yhat"]].transform("sum")
    factor = np.where(totals.yhat > 0, totals.y / totals.yhat.where(totals.yhat > 0, 1.0), 1.0)
    return pred.yhat.to_numpy() * factor


def split(pred, scale):
    """WAPE, pattern and level parts and bias, pooled overall and per exposure group."""
    p = pred.assign(adj=level_corrected(pred, scale))
    rows = []
    for group in ("all", *GROUPS):
        q = p if group == "all" else p[p.exposure == group]
        y = q.y.sum()
        wape = (q.yhat - q.y).abs().sum() / y
        pattern = (q.adj - q.y).abs().sum() / y
        rows.append({"group": group, "WAPE": wape, "pattern": pattern, "level": wape - pattern,
                     "Bias": (q.yhat - q.y).sum() / y})
    return rows


def changes(parts):
    """Change in WAPE and its two parts between consecutive arms."""
    rows = []
    idx = ["rule", "model", "scale", "group"]
    p = parts.set_index(idx + ["arm_year"])
    for name, (a, b) in COMPARISONS.items():
        d = p.xs(b, level="arm_year") - p.xs(a, level="arm_year")
        d = d.reset_index().assign(comparison=name)
        d["level_share"] = np.where(d.WAPE.abs() > 1e-9, d.level / d.WAPE, np.nan)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def main():
    pred = pq.read_table(TABLES / "g4_transition_predictions.parquet",
                         filters=[("h", "=", 1), ("model", "in", list(MODELS)), ("arm_year", "in", [2023, 2024, 2025])],
                         columns=["date", "segment", "y", "yhat", "model", "rule", "arm_year", "exposure"]).to_pandas()
    rows = []
    for (rule, model, year), q in pred.groupby(["rule", "model", "arm_year"]):
        for scale, freq in SCALES.items():
            rows += [{"rule": rule, "model": model, "arm_year": year, "scale": scale, **r} for r in split(q, freq)]
    parts = pd.DataFrame(rows)
    parts.to_csv(TABLES / "g5_error_parts.csv", index=False)
    delta = changes(parts)
    delta.to_csv(TABLES / "g5_error_changes.csv", index=False)
    show = delta[(delta.scale == "unit-month")].set_index(["comparison", "model", "rule", "group"])
    show = show.reindex(RULES, level="rule")[["WAPE", "level", "pattern", "Bias"]] * 100
    pd.set_option("display.width", 200)
    print(show.round(2).to_string())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    main()
