"""Headline numbers quoted in the checkpoint report (reads results/tables, writes e2_overall.csv)."""
import pandas as pd
from data import RESULTS
from evaluate import metrics, bootstrap_wape_diff

T = RESULTS / "tables"
p = pd.read_parquet(T / "e2_predictions.parquet")
rows = []
for (s, m, h), g in p.groupby(["strategy", "model", "h"]):
    base = p[(p.strategy == "frozen") & (p.model == "Seasonal naive") & (p.h == h)]
    d, lo, hi = bootstrap_wape_diff(base, g)
    rows.append({"strategy": s, "model": m, "h": h, **metrics(g.y, g.yhat), "dWAPE_vs_snaive": d, "lo": lo, "hi": hi})
o = pd.DataFrame(rows).sort_values(["h", "strategy", "WAPE"])
o.to_csv(T / "e2_overall.csv", index=False)
pd.set_option("display.width", 200)
o2 = o.copy()
for c in ["WAPE", "Bias", "dWAPE_vs_snaive", "lo", "hi"]:
    o2[c] = (o2[c] * 100).round(1)
print(o2[["h", "strategy", "model", "WAPE", "Bias", "dWAPE_vs_snaive", "lo", "hi"]].to_string(index=False))
