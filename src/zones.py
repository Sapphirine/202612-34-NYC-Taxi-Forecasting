"""Taxi zone reference data: zone info (borough, airport, CRZ flag), adjacency list and a simplified GeoJSON.

The Congestion Relief Zone (CRZ, Manhattan south of 60th St, from 2025-01-05) is inferred from the data: a zone is in
the CRZ when most of its intra-zone trips after the policy date carry a cbd_congestion_fee (needs data/processed/hourly).

Usage: python src/zones.py
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import geopandas as gpd
import pandas as pd
import pyarrow.dataset as ds

import config as C

ZDIR = os.path.join(C.RAW, "zones")


def load_shapes():
    shp = glob.glob(os.path.join(ZDIR, "**", "taxi_zones.shp"), recursive=True)[0]
    g = gpd.read_file(shp)
    g["LocationID"] = g["LocationID"].astype(int)
    # a few LocationIDs have several polygons (e.g. 56, 103): merge them
    return g.dissolve(by="LocationID", as_index=False, aggfunc="first")


def adjacency(g, buffer_ft=50):
    """Zones whose boundaries touch (a small buffer closes slivers between polygons; CRS is EPSG:2263, feet)."""
    b = g[["LocationID", "geometry"]].copy()
    b["geometry"] = b.geometry.buffer(buffer_ft)
    j = gpd.sjoin(b, b, predicate="intersects")
    j = j[j["LocationID_left"] != j["LocationID_right"]]
    return (j[["LocationID_left", "LocationID_right"]]
            .rename(columns={"LocationID_left": "zone", "LocationID_right": "nbr"})
            .drop_duplicates().sort_values(["zone", "nbr"]))


def crz_from_data(min_trips=200, min_share=0.5):
    t = ds.dataset(os.path.join(C.PROC, "hourly"), format="parquet", partitioning="hive")
    df = t.to_table(columns=["zone", "intra_n", "intra_fee_n"], filter=ds.field("year") == 2025).to_pandas()
    agg = df.groupby("zone")[["intra_n", "intra_fee_n"]].sum()
    agg["fee_share"] = agg["intra_fee_n"] / agg["intra_n"].clip(lower=1)
    agg["is_crz"] = (agg["intra_n"] >= min_trips) & (agg["fee_share"] >= min_share)
    return agg


def main():
    os.makedirs(C.PROC, exist_ok=True)
    lookup = pd.read_csv(os.path.join(ZDIR, "taxi_zone_lookup.csv"))
    lookup = lookup[lookup["LocationID"] <= C.N_ZONES].rename(
        columns={"LocationID": "zone", "Borough": "borough", "Zone": "zone_name", "service_zone": "service_zone"})
    crz = crz_from_data()
    info = lookup.merge(crz[["intra_n", "fee_share", "is_crz"]], left_on="zone", right_index=True, how="left")
    info["is_crz"] = info["is_crz"].fillna(False).astype(bool)
    info["is_airport"] = info["zone"].isin(C.AIRPORT_ZONES)
    info["area"] = "Outer boroughs"
    info.loc[info["borough"] == "Manhattan", "area"] = "Manhattan (non-CRZ)"
    info.loc[info["is_crz"], "area"] = "CRZ"
    info.loc[info["is_airport"], "area"] = "Airports"
    info.to_csv(os.path.join(C.PROC, "zone_info.csv"), index=False)

    g = load_shapes()
    adjacency(g).to_csv(os.path.join(C.PROC, "zone_adjacency.csv"), index=False)
    gw = g.to_crs(4326)
    gw["geometry"] = gw.geometry.simplify(0.0003, preserve_topology=True)
    gw = gw[["LocationID", "geometry"]].merge(info[["zone", "zone_name", "borough", "is_crz", "area"]],
                                              left_on="LocationID", right_on="zone")
    feats = json.loads(gw[["LocationID", "zone_name", "borough", "area", "geometry"]].to_json())
    for f in feats["features"]:
        f["id"] = int(f["properties"]["LocationID"])
    with open(os.path.join(C.PROC, "taxi_zones.geojson"), "w") as fh:
        json.dump(feats, fh)

    n = info["is_crz"].sum()
    print(f"zones: {len(info)}  CRZ zones: {n}  boroughs of CRZ zones: {info[info.is_crz].borough.value_counts().to_dict()}")
    print(info[info.is_crz][["zone", "zone_name", "fee_share", "intra_n"]].to_string(index=False))


if __name__ == "__main__":
    main()
