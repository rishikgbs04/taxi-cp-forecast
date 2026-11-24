"""Daily demand panels for any spatial unit, under any trip-count rule.

Wide frames (index = gap-free days, one column per unit) that plug into
features.build_features. Rules are defined in ingest_tlc.RULES.
  segment  inside / crossing / outside by trip ends (the checkpoint panel)
  group    pickups by exposure group: inside / adjacent / outside
  zone     pickups by taxi zone; zones under MIN_TRIPS a day in SELECT_YEAR are pooled into
           one unit per exposure group, so totals are conserved
Zones are selected on a year before every evaluation window, never on evaluation data.
"""
import pandas as pd

from data import RESULTS, ROOT, SEGMENTS

PROCESSED = ROOT / "data" / "processed"
GROUPS = ["inside", "adjacent", "outside"]
MIN_TRIPS, SELECT_YEAR = 100.0, 2022

# Recording outages: non-Flex-Fare trips of both vendors almost vanish while Flex Fare stays
# normal, so these are missing records rather than low demand. Found in the raw files.
OUTAGES = pd.DatetimeIndex(["2022-09-17", "2022-09-18", "2023-09-21", "2023-09-22", "2023-09-23", "2023-09-24"])


def repair_outages(wide: pd.DataFrame) -> pd.DataFrame:
    """Replace outage days by the median of the four previous same weekdays (causal).

    Repaired values are lag inputs only: call drop_outages before fitting or scoring.
    """
    out = wide.copy()
    for day in OUTAGES.intersection(out.index):
        prior = [day - pd.Timedelta(days=7 * k) for k in range(1, 5)]
        out.loc[day] = out.reindex(prior).median()
    return out


def drop_outages(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["date"].isin(OUTAGES)]


def _wide(long: pd.DataFrame, unit: str, rule: str, columns) -> pd.DataFrame:
    """Pivot to days x units; a unit-day without trips is a zero, a day without any trips is an error."""
    days = pd.DatetimeIndex(pd.to_datetime(long["date"])).as_unit("ns")
    wide = (long.assign(date=days).pivot_table(index="date", columns=unit, values=rule, aggfunc="sum")
            .reindex(columns=columns).fillna(0.0).astype(float).sort_index())
    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    missing = full.difference(wide.index)
    if len(missing) or (wide.sum(axis=1) <= 0).any():
        raise ValueError(f"{len(missing)} missing days or days without trips")
    wide.columns.name = None
    return wide


def load_exposure(path=None) -> pd.DataFrame:
    return pd.read_csv(path or RESULTS / "tables" / "zone_exposure.csv").set_index("LocationID")


def zone_units(zone_day: pd.DataFrame, group: pd.Series, rule="published") -> pd.Series:
    """PULocationID -> unit name, from volumes in SELECT_YEAR only.

    Always selected on one rule, so every rule is evaluated on the same units.
    """
    year = zone_day[pd.to_datetime(zone_day.date).dt.year == SELECT_YEAR]
    mean = year.groupby("PULocationID")[rule].sum() / pd.to_datetime(year.date).nunique()
    return pd.Series({z: f"z{z}" if mean.get(z, 0.0) >= MIN_TRIPS else f"pooled_{g}" for z, g in group.items()})


def load_panel(rule="published", unit="segment", repair=True, groups="geofence"):
    """Return (wide, unit -> exposure group), outages repaired by default.

    groups="mta" uses the official MTA zone list as the inside group (sensitivity check).
    """
    wide, mapping = _load(rule, unit, groups)
    return (repair_outages(wide) if repair else wide), mapping


def _load(rule, unit, groups):
    if unit == "segment":
        long = pd.read_parquet(PROCESSED / "segment_day.parquet")
        return _wide(long, "segment", rule, SEGMENTS), {s: s for s in SEGMENTS}
    long = pd.read_parquet(PROCESSED / "zone_day.parquet")
    exposure = load_exposure()
    group = exposure["group"]
    if groups == "mta":
        group = group.mask(group.eq("inside"), "adjacent").mask(exposure["in_mta_list"], "inside")
    elif groups != "geofence":
        raise ValueError(f"unknown groups {groups}")
    # Zones without a polygon in the shapefile count as outside.
    group = group.reindex(sorted(set(group.index) | set(long.PULocationID))).fillna("outside")
    if unit == "group":
        return _wide(long.assign(unit=long.PULocationID.map(group)), "unit", rule, GROUPS), {g: g for g in GROUPS}
    if unit != "zone":
        raise ValueError(f"unknown unit {unit}")
    names = zone_units(long, group)
    mapping = {names[z]: group[z] for z in names.index}
    columns = sorted(mapping, key=lambda u: (u.startswith("pooled"), int(u[1:]) if u[1:].isdigit() else 0, u))
    return _wide(long.assign(unit=long.PULocationID.map(names)), "unit", rule, columns), mapping
