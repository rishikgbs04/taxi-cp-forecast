"""Smoke test for src/ingest_tlc.py on synthetic files with the TLC yellow schema."""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def make_month(path, ym, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(ym + "-01")
    pu = start + pd.to_timedelta(rng.integers(0, 27 * 86400, n), unit="s")
    dur = rng.integers(2 * 60, 40 * 60, n)
    df = pd.DataFrame({
        "tpep_pickup_datetime": pu, "tpep_dropoff_datetime": pu + pd.to_timedelta(dur, unit="s"),
        "PULocationID": rng.integers(1, 264, n).astype("int32"), "DOLocationID": rng.integers(1, 264, n).astype("int32"),
        "trip_distance": dur / 3600 * 10.0, "fare_amount": 15.0, "VendorID": 2, "payment_type": 1})
    df.loc[:9, "trip_distance"] = 0.0                                        # 10 invalid distances
    df.loc[10:14, "tpep_pickup_datetime"] = start - pd.Timedelta(days=3)     # 5 outside file month
    df.loc[10:14, "tpep_dropoff_datetime"] = start - pd.Timedelta(days=3) + pd.Timedelta(minutes=10)
    df.loc[20:29, ["fare_amount", "payment_type"]] = [-5.0, 0]               # 10 unpaired negative flex fares
    twin = df.loc[30:33].assign(fare_amount=-15.0, payment_type=0)           # 4 paired reversals
    refund = df.loc[40:42].assign(fare_amount=-15.0, payment_type=4)         # 3 ordinary refunds
    df.loc[50:55, "payment_type"] = 0                                        # 6 positive flex fares
    df.loc[60:67, ["payment_type", "trip_distance"]] = [0, 0.0]              # 8 flex fares, distance missing
    shadow = df.loc[70:71].assign(payment_type=0, trip_distance=0.0)         # 2 duplicates of counted trips
    reversal = df.loc[60:61].assign(fare_amount=-15.0)                       # 2 reversals of those
    pd.concat([df, twin, refund, shadow, reversal]).to_parquet(path)
    return n - 33

with tempfile.TemporaryDirectory() as t:
    raw, out = Path(t) / "raw", Path(t) / "out"; raw.mkdir()
    expected = make_month(raw / "yellow_tripdata_2024-12.parquet", "2024-12", seed=1) + \
               make_month(raw / "yellow_tripdata_2025-01.parquet", "2025-01", seed=2)
    subprocess.run([sys.executable, str(ROOT / "src/ingest_tlc.py"), "build", "--raw", str(raw), "--out", str(out)], check=True)
    d = pd.read_parquet(out / "daily_segment.parquet"); zh = pd.read_parquet(out / "zone_hour.parquet")
    assert d.trips.sum() == expected == zh.trips.sum(), (d.trips.sum(), zh.trips.sum(), expected)
    for name in ("segment_day", "zone_day", "zone_hour_rules"):
        r = pd.read_parquet(out / f"{name}.parquet")[["published", "corrected", "nonflex", "inclusive"]].sum()
        assert r.tolist() == [expected, expected + 20, expected - 12, expected + 36], (name, r.tolist())
    assert set(d.segment) == {"Inside zone", "Into / out of zone", "Outside zone"}
    sys.path.insert(0, str(ROOT / "src"))
    from data import load_daily
    # drop-in check: data.load_daily accepts the output (needs gap-free days -> restrict to covered range)
    d = d[(d.date >= pd.Timestamp("2024-12-01").date()) & (d.date <= pd.Timestamp("2024-12-27").date())]
    d.to_parquet(Path(t) / "dd.parquet"); w = load_daily(Path(t) / "dd.parquet")
    print("OK", expected, "trips;", w.shape)
