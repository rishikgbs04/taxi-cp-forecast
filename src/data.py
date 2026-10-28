"""Data loading and split definitions.

Primary series: daily yellow-taxi trip counts, Jan 2024 - Aug 2026, split into three
segments relative to the Manhattan Congestion Relief Zone (CBD):
  inside   - pickup and drop-off both in the zone
  crossing - exactly one end in the zone
  outside  - neither end in the zone
Source: data/external/daily.parquet (aggregated from TLC yellow trip records; see README).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "data" / "external"
RESULTS = ROOT / "results"

POLICY_START = pd.Timestamp("2025-01-05")   # congestion pricing go-live
SEGMENTS = ["inside", "crossing", "outside"]
_SEG_MAP = {"Inside zone": "inside", "Into / out of zone": "crossing", "Outside zone": "outside"}


def load_daily(path: Path | None = None) -> pd.DataFrame:
    """Wide frame: index=date (daily, gap-free), columns=SEGMENTS."""
    path = path or EXTERNAL / "daily.parquet"
    d = pd.read_parquet(path)
    d["date"] = pd.to_datetime(d["date"])
    d["segment"] = d["segment"].astype(str).map(_SEG_MAP)
    wide = d.pivot(index="date", columns="segment", values="trips")[SEGMENTS].astype(float)
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    missing = full.difference(wide.index)
    if len(missing):
        raise ValueError(f"{len(missing)} missing days, e.g. {missing[:3].tolist()}")
    wide.index.name = "date"
    return wide


def to_long(wide: pd.DataFrame) -> pd.DataFrame:
    return (wide.reset_index().melt(id_vars="date", var_name="segment", value_name="y")
            .sort_values(["segment", "date"]).reset_index(drop=True))


# ---- Splits ---------------------------------------------------------------------
# Main ("real") split around the policy date. A test window of WINDOW days on each
# side of the cutoff; the model is trained only on data ending before the pre window.
WINDOW = 65  # days; 2024-11-01 .. 2025-01-04 is exactly 65 days


def cutoff_split(cutoff: pd.Timestamp, window: int = WINDOW, train_start=None):
    """Return dict of (start, end) inclusive date ranges for a cutoff experiment."""
    cutoff = pd.Timestamp(cutoff)
    pre_start = cutoff - pd.Timedelta(days=window)
    return {
        "train": (pd.Timestamp(train_start) if train_start else None, pre_start - pd.Timedelta(days=1)),
        "pre": (pre_start, cutoff - pd.Timedelta(days=1)),
        "post": (cutoff, cutoff + pd.Timedelta(days=window - 1)),
    }
