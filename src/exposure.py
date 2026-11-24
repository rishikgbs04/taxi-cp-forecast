"""Classify taxi zones by exposure to the Congestion Relief Zone.

Primary groups follow the proposal: spatial overlap of the TLC zone shapefile with the
official MTA geofence (data.ny.gov srxy-5nxn), with boundary/adjacent zones kept apart.
  inside    at least INSIDE_MIN of the zone's area lies in the geofence
  adjacent  a partial overlap, or within ADJACENT_FT of an inside zone
  outside   everything else
Secondary: each zone's pre-toll share of trips with either end in the CBD (2024-01-01 to
2024-12-28, before the fare-recording change). The MTA zone list (yfdc-w5jh) and the
published in_cbd flag are cross-checks only; in_cbd was derived from post-toll fees.

Output: results/tables/zone_exposure.csv
"""
import json

import pandas as pd
import shapefile
from pyproj import Transformer
from shapely.geometry import shape
from shapely import transform
from shapely.ops import unary_union

from data import EXTERNAL, RESULTS, ROOT

GEO = ROOT / "data" / "geo"
INSIDE_MIN, OUTSIDE_MAX, ADJACENT_FT = 0.60, 0.02, 100.0
SHARE_START, SHARE_END = "2024-01-01", "2024-12-28"


def classify(overlap: dict, zones: dict) -> dict:
    """LocationID -> inside / adjacent / outside, from area overlap and distance in feet."""
    inside = {z for z, share in overlap.items() if share >= INSIDE_MIN}
    core = unary_union([zones[z] for z in inside])
    return {z: "inside" if z in inside else
            "adjacent" if overlap[z] > OUTSIDE_MAX or zones[z].distance(core) <= ADJACENT_FT else "outside"
            for z in zones}


def load_geometry():
    zones = {}
    reader = shapefile.Reader(str(GEO / "taxi_zones.zip"))
    for item in reader.iterShapeRecords():
        geom = shape(item.shape.__geo_interface__).buffer(0)
        z = int(item.record["LocationID"])
        zones[z] = zones[z].union(geom) if z in zones else geom
    to_feet = Transformer.from_crs("EPSG:4326", "EPSG:2263", always_xy=True).transform
    features = json.load(open(GEO / "mta_cbd_geofence.geojson"))["features"]
    fence = unary_union([transform(shape(f["geometry"]).buffer(0), to_feet, interleaved=False) for f in features])
    return zones, fence


def main():
    zones, fence = load_geometry()
    overlap = {z: g.intersection(fence).area / g.area for z, g in zones.items()}
    group = classify(overlap, zones)
    out = pd.DataFrame({"LocationID": list(zones), "overlap": [overlap[z] for z in zones],
                        "group": [group[z] for z in zones]}).sort_values("LocationID")
    mta = {int(r["taxi_zone"]) for r in json.load(open(GEO / "mta_cbd_taxi_zones.json"))}
    out["in_mta_list"] = out.LocationID.isin(mta)
    meta = pd.read_parquet(EXTERNAL / "zones.parquet")[["LocationID", "Borough", "Zone", "in_cbd"]]
    out = out.merge(meta, on="LocationID", how="left")
    day = pd.read_parquet(ROOT / "data" / "processed" / "zone_day.parquet")
    day = day[pd.to_datetime(day.date).between(SHARE_START, SHARE_END)]
    total = day.groupby("PULocationID")[["corrected", "corrected_touch"]].sum()
    out["touch_share_2024"] = out.LocationID.map(total.corrected_touch / total.corrected)
    out.to_csv(RESULTS / "tables" / "zone_exposure.csv", index=False)

    print(out.groupby("group").agg(zones=("LocationID", "size"), mta=("in_mta_list", "sum"),
                                   published=("in_cbd", "sum"), touch=("touch_share_2024", "median")).round(2))
    odd = out[(out.in_mta_list != (out.group == "inside")) | (out.in_mta_list != out.in_cbd.astype(bool))]
    print("disagreements:\n", odd[["LocationID", "Zone", "overlap", "group", "in_mta_list", "in_cbd"]].round(3).to_string())
    print("adjacent:", out[out.group == "adjacent"][["Zone", "overlap"]].round(3).to_string())


if __name__ == "__main__":
    main()
