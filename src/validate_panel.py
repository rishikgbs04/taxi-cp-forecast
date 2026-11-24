"""Validate the raw-built daily panel against the published aggregates.

Compares data/processed/daily_segment.parquet (built by ingest_tlc.py from raw TLC
files) with data/external/daily.parquet on every overlapping date x segment.
Acceptance (set before looking at the comparison):
  * total trips over the overlap differ by less than 0.1%
  * at least 99% of date x segment cells differ by less than 0.5%
Also reports the kept share of raw rows per month (a schema change or truncated
download shows up as a jump) and whether the raw panel is gap-free.

Outputs: results/tables/data_validation_cells.csv, data_validation_monthly.csv
"""
import sys

import pandas as pd

from data import EXTERNAL, RESULTS, ROOT, load_daily

PROCESSED = ROOT / "data" / "processed"
TABLES = RESULTS / "tables"
TOTAL_TOL, CELL_TOL, CELL_SHARE = 0.001, 0.005, 0.99


def main():
    raw = load_daily(PROCESSED / "daily_segment.parquet")  # raises if any day is missing
    pub = load_daily(EXTERNAL / "daily.parquet")
    overlap = raw.index.intersection(pub.index)
    if overlap.empty:
        sys.exit("no overlapping dates")
    r, p = raw.loc[overlap], pub.loc[overlap]
    cells = (pd.concat({"raw": r.stack(), "published": p.stack()}, axis=1)
             .rename_axis(["date", "segment"]).reset_index())
    cells["rel_diff"] = cells.raw / cells.published - 1
    cells.to_csv(TABLES / "data_validation_cells.csv", index=False)

    monthly = cells.assign(month=cells.date.dt.to_period("M").astype(str)).groupby("month")[["raw", "published"]].sum()
    monthly["rel_diff"] = monthly.raw / monthly.published - 1
    manifest = pd.read_csv(PROCESSED / "manifest.csv").set_index("month")
    manifest["kept_share"] = manifest.kept_trips / manifest.raw_rows
    monthly = manifest.join(monthly, how="left")
    monthly.to_csv(TABLES / "data_validation_monthly.csv")

    total = cells.raw.sum() / cells.published.sum() - 1
    within = (cells.rel_diff.abs() < CELL_TOL).mean()
    print(f"raw panel: {raw.index.min().date()} .. {raw.index.max().date()} ({len(raw)} days, gap-free)")
    print(f"overlap:   {overlap.min().date()} .. {overlap.max().date()} ({len(overlap)} days)")
    print(f"total trips raw {cells.raw.sum():,.0f} vs published {cells.published.sum():,.0f}: {total:+.4%}")
    print(f"cells within {CELL_TOL:.1%}: {within:.2%}; worst: "
          f"{cells.loc[cells.rel_diff.abs().idxmax(), ['date', 'segment', 'rel_diff']].to_dict()}")
    print(monthly.round(4).to_string())
    ok = abs(total) < TOTAL_TOL and within >= CELL_SHARE
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
