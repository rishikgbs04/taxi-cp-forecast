"""Audit which cleaning filter drops raw yellow-taxi rows, by month and payment type.

Counts are per rule and not exclusive: one row can fail several filters. Payment type -1
means missing. Output: results/tables/data_filter_audit.csv
"""
import duckdb
import pandas as pd

from data import RESULTS, ROOT

Q = """
WITH t AS (SELECT *, date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) AS s FROM read_parquet('{f}'))
SELECT '{m}' AS month, COALESCE(payment_type, -1)::INT AS payment_type, COUNT(*) AS n,
  SUM((s < 60)::INT)::BIGINT AS dur_short, SUM((s > 10800)::INT)::BIGINT AS dur_long,
  SUM((trip_distance < 0.1)::INT)::BIGINT AS dist_short, SUM((trip_distance > 60)::INT)::BIGINT AS dist_long,
  SUM((s > 0 AND trip_distance >= 0.1 AND trip_distance / (s / 3600.0) > 70)::INT)::BIGINT AS too_fast,
  SUM((s > 0 AND trip_distance >= 0.1 AND trip_distance / (s / 3600.0) < 1)::INT)::BIGINT AS too_slow,
  SUM((fare_amount < 0)::INT)::BIGINT AS fare_neg,
  SUM((NOT (PULocationID BETWEEN 1 AND 263 AND DOLocationID BETWEEN 1 AND 263))::INT)::BIGINT AS bad_zone,
  SUM((strftime(tpep_pickup_datetime, '%Y-%m') <> '{m}')::INT)::BIGINT AS wrong_month
FROM t GROUP BY ALL"""


def main():
    con = duckdb.connect()
    files = sorted((ROOT / "data" / "raw").glob("yellow_tripdata_*.parquet"))
    out = pd.concat([con.execute(Q.format(f=f.as_posix(), m=f.stem[-7:])).df() for f in files], ignore_index=True)
    out = out.sort_values(["month", "payment_type"])
    out.to_csv(RESULTS / "tables" / "data_filter_audit.csv", index=False)
    out["kind"] = out.payment_type.eq(0).map({True: "flex", False: "other"})
    q = out.assign(quarter=pd.PeriodIndex(out.month, freq="M").asfreq("Q").astype(str))
    g = q.groupby(["quarter", "kind"]).sum(numeric_only=True).drop(columns="payment_type")
    share = g.div(g.n, axis=0).drop(columns="n") * 100
    print(share.round(2).to_string())


if __name__ == "__main__":
    main()
