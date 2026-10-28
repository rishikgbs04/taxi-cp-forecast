"""Scale-up pipeline: raw TLC trip Parquet -> model-ready aggregates.

Run locally (the raw files are ~60-120 MB per month):

    python src/ingest_tlc.py download --service yellow --start 2022-01 --end 2026-08
    python src/ingest_tlc.py build --raw data/raw --out data/processed

`build` writes
  data/processed/daily_segment.parquet   same schema as data/external/daily.parquet
                                         (date, segment, trips) -> drop-in for src/data.py
  data/processed/zone_hour.parquet       (pickup_hour, PULocationID, trips) for the
                                         zone x hour models planned for the final report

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


def build(raw_dir: Path, out_dir: Path, zones_path: Path, service="yellow"):
    out_dir.mkdir(parents=True, exist_ok=True)
    pu, do = COLS[service]
    files = sorted(raw_dir.glob(f"{service}_tripdata_*.parquet"))
    if not files:
        sys.exit(f"no {service} files in {raw_dir}")
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute(f"CREATE TABLE cbd AS SELECT LocationID FROM read_parquet('{zones_path}') WHERE in_cbd")
    file_list = ", ".join(f"'{f}'" for f in files)
    con.execute(f"""
        CREATE TABLE trips AS
        SELECT {pu} AS pu_ts, PULocationID AS pu_zone, DOLocationID AS do_zone
        FROM read_parquet([{file_list}], filename=true, union_by_name=true)
        WHERE date_diff('second', {pu}, {do}) BETWEEN 60 AND 180*60
          AND trip_distance BETWEEN 0.1 AND 60
          AND trip_distance / (date_diff('second', {pu}, {do}) / 3600.0) BETWEEN 1 AND 70
          AND fare_amount >= 0
          AND PULocationID BETWEEN 1 AND 263 AND DOLocationID BETWEEN 1 AND 263
          AND strftime({pu}, '%Y-%m') = regexp_extract(filename, '(\\d{{4}}-\\d{{2}})\\.parquet$', 1)
    """)
    con.execute(f"""
        COPY (
          SELECT CAST(pu_ts AS DATE) AS date,
                 CASE WHEN pu_zone IN (SELECT * FROM cbd) AND do_zone IN (SELECT * FROM cbd) THEN 'Inside zone'
                      WHEN pu_zone IN (SELECT * FROM cbd) OR do_zone IN (SELECT * FROM cbd) THEN 'Into / out of zone'
                      ELSE 'Outside zone' END AS segment,
                 COUNT(*) AS trips
          FROM trips GROUP BY ALL ORDER BY date, segment
        ) TO '{out_dir / "daily_segment.parquet"}' (FORMAT parquet)""")
    con.execute(f"""
        COPY (SELECT date_trunc('hour', pu_ts) AS pickup_hour, pu_zone AS PULocationID, COUNT(*) AS trips
              FROM trips GROUP BY ALL ORDER BY pickup_hour, PULocationID)
        TO '{out_dir / "zone_hour.parquet"}' (FORMAT parquet)""")
    n = con.execute("SELECT COUNT(*) FROM trips").fetchone()[0]
    print(f"kept {n:,} trips from {len(files)} files -> {out_dir}")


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
