"""Scale-up pipeline: raw TLC trip Parquet -> model-ready aggregates.

Run locally (the raw files are ~60-120 MB per month):

    python src/ingest_tlc.py download --service yellow --start 2022-01 --end 2026-08
    python src/ingest_tlc.py build --raw data/raw --out data/processed

`build` writes
  data/processed/daily_segment.parquet   same schema as data/external/daily.parquet
                                         (date, segment, trips) -> drop-in for src/data.py
  data/processed/zone_hour.parquet       (pickup_hour, PULocationID, trips) for the
                                         zone x hour models planned for the final report
  data/processed/segment_day.parquet     (date, segment, published, corrected, nonflex)
  data/processed/zone_day.parquet        (date, PULocationID, same rules + *_touch: trips with
                                         either end in the CBD)
  data/processed/zone_hour_rules.parquet (pickup_hour, PULocationID, same rules)
  data/processed/manifest.csv            raw and kept rows per monthly file
Trip-count rules (applied identically in every month):
  published  fare >= 0, as in the published aggregates
  corrected  published, plus negative-fare Flex Fare rows (payment_type 0) that have no
             non-negative row with the same vendor, pickup/drop-off time and zones
  nonflex    published, excluding payment_type 0
  inclusive  corrected, plus Flex Fare rows whose distance is missing (< 0.1 mi) but whose
             duration and zones are valid, without duplicating another counted trip
Files are aggregated one month at a time, so memory use does not grow with history length.

Cleaning rules mirror the aggregates used at the checkpoint: 1-180 min, 0.1-60 mi,
1-70 mph, fare >= 0, known zones, pickup inside the file's month.
CBD membership comes from data/external/zones.parquet (column in_cbd, 38 zones).
"""
import argparse
import sys
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/{service}_tripdata_{ym}.parquet"
RULES = ["published", "corrected", "nonflex", "inclusive"]
COLS = {  # service -> (pickup ts, dropoff ts)
    "yellow": ("tpep_pickup_datetime", "tpep_dropoff_datetime"),
    "green": ("lpep_pickup_datetime", "lpep_dropoff_datetime"),
}


def download(service, start, end, raw_dir):
    raw_dir.mkdir(parents=True, exist_ok=True)
    for p in pd.period_range(start, end, freq="M"):
        dest = raw_dir / f"{service}_tripdata_{p}.parquet"
        if dest.exists():
            continue
        print("fetching", dest.name)
        try:
            urllib.request.urlretrieve(URL.format(service=service, ym=p), dest)
        except Exception as e:  # month not published yet, network error, ...
            print("  skipped:", e)
            dest.unlink(missing_ok=True)


def _month_of(path: Path) -> str:
    """'yellow_tripdata_2024-12.parquet' -> '2024-12'."""
    return path.stem.rsplit("_", 1)[-1]


def build(raw_dir: Path, out_dir: Path, zones_path: Path, service="yellow"):
    """Aggregate one monthly file at a time, so memory stays flat however many months there are.

    Also writes manifest.csv with raw and kept row counts per file, which is the first
    check against schema changes or truncated downloads.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pu, do = COLS[service]
    files = sorted(raw_dir.glob(f"{service}_tripdata_*.parquet"))
    if not files:
        sys.exit(f"no {service} files in {raw_dir}")
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute(f"CREATE TABLE cbd AS SELECT LocationID FROM read_parquet('{zones_path.as_posix()}') WHERE in_cbd")
    daily, zone_hour, manifest, seg_day, zone_day, hour_rules = [], [], [], [], [], []
    for f in files:
        ym = _month_of(f)
        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE clean AS
            SELECT VendorID AS vendor, {pu} AS pu_ts, {do} AS do_ts, PULocationID AS pu_zone, DOLocationID AS do_zone,
                   fare_amount >= 0 AS nonneg,
                   trip_distance BETWEEN 0.1 AND 60
                     AND trip_distance / (date_diff('second', {pu}, {do}) / 3600.0) BETWEEN 1 AND 70 AS std,
                   fare_amount >= 0 AND std AS published, COALESCE(payment_type = 0, false) AS flex,
                   PULocationID IN (SELECT * FROM cbd) AS pu_cbd, DOLocationID IN (SELECT * FROM cbd) AS do_cbd
            FROM read_parquet('{f.as_posix()}')
            WHERE date_diff('second', {pu}, {do}) BETWEEN 60 AND 180*60
              AND (std OR (flex AND trip_distance < 0.1))
              AND fare_amount IS NOT NULL
              AND PULocationID BETWEEN 1 AND 263 AND DOLocationID BETWEEN 1 AND 263
              AND strftime({pu}, '%Y-%m') = '{ym}'
        """)
        con.execute("CREATE OR REPLACE TEMP VIEW trips AS SELECT * FROM clean WHERE published")
        con.execute("""
            CREATE OR REPLACE TEMP TABLE ruled AS
            WITH keyed AS (
              SELECT *, bool_or(published) OVER w AS has_published, bool_or(nonneg) OVER w AS has_nonneg
              FROM clean WINDOW w AS (PARTITION BY vendor, pu_ts, do_ts, pu_zone, do_zone))
            SELECT *, published OR (flex AND std AND NOT nonneg AND NOT has_published) AS corrected,
                   published AND NOT flex AS nonflex,
                   corrected OR (flex AND NOT std AND NOT has_published AND (nonneg OR NOT has_nonneg)) AS inclusive
            FROM keyed""")
        sums = ", ".join(f"SUM({r}::INT)::BIGINT AS {r}" for r in RULES)
        touch = ", ".join(f"SUM(({r} AND (pu_cbd OR do_cbd))::INT)::BIGINT AS {r}_touch" for r in RULES)
        seg_day.append(con.execute(f"""
            SELECT CAST(pu_ts AS DATE) AS date, CASE WHEN pu_cbd AND do_cbd THEN 'inside'
                   WHEN pu_cbd OR do_cbd THEN 'crossing' ELSE 'outside' END AS segment, {sums}
            FROM ruled GROUP BY ALL""").df())
        zone_day.append(con.execute(f"""
            SELECT CAST(pu_ts AS DATE) AS date, pu_zone AS PULocationID, {sums}, {touch}
            FROM ruled GROUP BY ALL""").df())
        hour_rules.append(con.execute(f"""
            SELECT date_trunc('hour', pu_ts) AS pickup_hour, pu_zone AS PULocationID, {sums}
            FROM ruled GROUP BY ALL""").df())
        d = con.execute("""
            SELECT CAST(pu_ts AS DATE) AS date,
                   CASE WHEN pu_zone IN (SELECT * FROM cbd) AND do_zone IN (SELECT * FROM cbd) THEN 'Inside zone'
                        WHEN pu_zone IN (SELECT * FROM cbd) OR do_zone IN (SELECT * FROM cbd) THEN 'Into / out of zone'
                        ELSE 'Outside zone' END AS segment,
                   COUNT(*) AS trips
            FROM trips GROUP BY ALL""").df()
        z = con.execute("""
            SELECT date_trunc('hour', pu_ts) AS pickup_hour, pu_zone AS PULocationID, COUNT(*) AS trips
            FROM trips GROUP BY ALL""").df()
        raw_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{f.as_posix()}')").fetchone()[0]
        manifest.append({"month": ym, "file": f.name, "raw_rows": raw_rows, "kept_trips": int(d.trips.sum())})
        daily.append(d)
        zone_hour.append(z)
        print(f"{ym}: kept {d.trips.sum():,} of {raw_rows:,}", flush=True)
    daily = pd.concat(daily, ignore_index=True).sort_values(["date", "segment"]).reset_index(drop=True)
    daily["date"] = pd.to_datetime(daily["date"]).dt.date  # plain dates, as in data/external/daily.parquet
    zone_hour = pd.concat(zone_hour, ignore_index=True).sort_values(["pickup_hour", "PULocationID"])
    daily.to_parquet(out_dir / "daily_segment.parquet", index=False)
    zone_hour.reset_index(drop=True).to_parquet(out_dir / "zone_hour.parquet", index=False)
    for name, parts, key in [("segment_day", seg_day, ["date", "segment"]),
                             ("zone_day", zone_day, ["date", "PULocationID"]),
                             ("zone_hour_rules", hour_rules, ["pickup_hour", "PULocationID"])]:
        pd.concat(parts, ignore_index=True).sort_values(key).reset_index(drop=True).to_parquet(
            out_dir / f"{name}.parquet", index=False)
    pd.DataFrame(manifest).to_csv(out_dir / "manifest.csv", index=False)
    print(f"kept {daily.trips.sum():,} trips from {len(files)} files -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("--service", default="yellow")
    d.add_argument("--start", required=True); d.add_argument("--end", required=True)
    d.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    b = sub.add_parser("build"); b.add_argument("--service", default="yellow")
    b.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    b.add_argument("--out", default=str(ROOT / "data" / "processed"))
    b.add_argument("--zones", default=str(ROOT / "data" / "external" / "zones.parquet"))
    a = ap.parse_args()
    if a.cmd == "download":
        download(a.service, a.start, a.end, Path(a.raw))
    else:
        build(Path(a.raw), Path(a.out), Path(a.zones), a.service)
