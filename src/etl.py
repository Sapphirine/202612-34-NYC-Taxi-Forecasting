"""ETL: raw TLC trip records (Yellow + High-Volume FHV) -> cleaned hourly pickup counts per (service, zone, hour).

One pass over the raw files:
  1. read each monthly file, keep only the needed columns, map both schemas onto one common schema
  2. tag every trip with the first cleaning rule it fails (or "ok")
  3. aggregate by (service, pickup zone, pickup hour, reason): trips, HVFHV wait-time sums, intra-zone CBD-fee counts
Then:
  - cleaning statistics per (service, month, reason)  -> outputs/metrics/cleaning_stats.csv
  - "ok" rows joined onto the complete zone x hour x service grid (missing hours = 0) -> data/processed/hourly

Usage: python src/etl.py [--months 2024-01,2024-02 | --n-months 12] [--out DIR] [--no-grid]
"""
import argparse
import json
import os
import sys
import time
from functools import reduce

sys.path.insert(0, os.path.dirname(__file__))
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

import config as C
from spark_utils import get_spark, ts_lit

COMMON = ["service", "req_ts", "pu_ts", "do_ts", "pu_zone", "do_zone", "dist", "amount", "cbd_fee", "src_month"]


def month_bounds(ym):
    y, m = map(int, ym.split("-"))
    start = f"{y}-{m:02d}-01 00:00:00"
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return start, f"{ny}-{nm:02d}-01 00:00:00"


def read_yellow(spark, ym):
    p = os.path.join(C.RAW, "yellow", f"yellow_tripdata_{ym}.parquet")
    df = spark.read.parquet(p)
    cbd = F.col("cbd_congestion_fee").cast("double") if "cbd_congestion_fee" in df.columns else F.lit(None).cast("double")
    return df.select(
        F.lit("yellow").alias("service"),
        F.lit(None).cast("timestamp").alias("req_ts"),
        F.col("tpep_pickup_datetime").cast("timestamp").alias("pu_ts"),
        F.col("tpep_dropoff_datetime").cast("timestamp").alias("do_ts"),
        F.col("PULocationID").cast("int").alias("pu_zone"),
        F.col("DOLocationID").cast("int").alias("do_zone"),
        F.col("trip_distance").cast("double").alias("dist"),
        F.col("total_amount").cast("double").alias("amount"),
        cbd.alias("cbd_fee"),
        F.lit(ym).alias("src_month"),
    )


def read_fhvhv(spark, ym):
    p = os.path.join(C.RAW, "fhvhv", f"fhvhv_tripdata_{ym}.parquet")
    df = spark.read.parquet(p)
    cbd = F.col("cbd_congestion_fee").cast("double") if "cbd_congestion_fee" in df.columns else F.lit(None).cast("double")
    svc = F.lit(None).cast("string")
    for lic, name in C.HVFHS.items():
        svc = F.when(F.col("hvfhs_license_num") == lic, F.lit(name)).otherwise(svc)
    return df.select(
        F.coalesce(svc, F.lit("other_hv")).alias("service"),
        F.col("request_datetime").cast("timestamp").alias("req_ts"),
        F.col("pickup_datetime").cast("timestamp").alias("pu_ts"),
        F.col("dropoff_datetime").cast("timestamp").alias("do_ts"),
        F.col("PULocationID").cast("int").alias("pu_zone"),
        F.col("DOLocationID").cast("int").alias("do_zone"),
        F.col("trip_miles").cast("double").alias("dist"),
        F.col("base_passenger_fare").cast("double").alias("amount"),
        cbd.alias("cbd_fee"),
        F.lit(ym).alias("src_month"),
    )


def load_trips(spark, months):
    parts = []
    for ym in months:
        parts.append(read_yellow(spark, ym))
        parts.append(read_fhvhv(spark, ym))
    return reduce(DataFrame.unionByName, parts)


def tag_reason(df):
    """First failing cleaning rule, in order; 'ok' if the trip passes all of them."""
    start = F.to_timestamp(F.concat(F.col("src_month"), F.lit("-01 00:00:00")))
    end = F.add_months(start, 1).cast("timestamp")
    dur_h = (F.unix_timestamp("do_ts") - F.unix_timestamp("pu_ts")) / 3600.0
    reason = (
        F.when(F.col("service") == "other_hv", "other_hvfhs")
        .when(F.col("pu_ts").isNull() | (F.col("pu_ts") < start) | (F.col("pu_ts") >= end), "pickup_outside_month")
        .when(F.col("pu_zone").isNull() | (F.col("pu_zone") < 1) | (F.col("pu_zone") > C.N_ZONES), "unknown_zone")
        .when(F.col("do_ts").isNull() | (dur_h <= 0), "nonpositive_duration")
        .when(dur_h > C.MAX_TRIP_HOURS, "duration_over_6h")
        .when(F.col("dist").isNull() | (F.col("dist") < 0), "negative_distance")
        .when(F.col("amount").isNull() | (F.col("amount") < 0), "negative_amount")
        .otherwise("ok")
    )
    return df.withColumn("reason", reason)


def aggregate(df):
    wait_min = (F.unix_timestamp("pu_ts") - F.unix_timestamp("req_ts")) / 60.0
    valid_wait = F.col("req_ts").isNotNull() & (wait_min >= 0) & (wait_min <= 120)
    intra = (F.col("pu_zone") == F.col("do_zone")) & (F.col("pu_ts") >= ts_lit(C.POLICY_DATE))
    return (
        df.withColumn("hour_ts", F.date_trunc("hour", "pu_ts"))
        .groupBy("service", "src_month", "reason", F.col("pu_zone").alias("zone"), "hour_ts")
        .agg(
            F.count(F.lit(1)).alias("trips"),
            F.sum(F.when(valid_wait, wait_min)).alias("wait_sum"),
            F.sum(F.when(valid_wait, 1).otherwise(0)).alias("wait_n"),
            F.sum(F.when(intra, 1).otherwise(0)).alias("intra_n"),
            F.sum(F.when(intra & (F.col("cbd_fee") > 0), 1).otherwise(0)).alias("intra_fee_n"),
        )
    )


def complete_grid(spark, counts, months):
    """Cross join zones x services x hours for the covered months; missing hours get 0 pickups."""
    start, _ = month_bounds(months[0])
    _, end = month_bounds(months[-1])
    hours = spark.sql(
        f"SELECT explode(sequence(to_timestamp('{start}'), to_timestamp('{end}') - INTERVAL 1 HOUR, INTERVAL 1 HOUR)) AS ts"
    )
    zones = spark.range(1, C.N_ZONES + 1).select(F.col("id").cast("int").alias("zone"))
    svcs = spark.createDataFrame([(s,) for s in C.SERVICES], ["service"])
    grid = svcs.crossJoin(zones).crossJoin(hours)
    agg = counts.groupBy("service", "zone", F.col("hour_ts").alias("ts")).agg(
        F.sum("trips").cast("int").alias("pickups"),
        F.sum("wait_sum").alias("wait_sum"),
        F.sum("wait_n").cast("int").alias("wait_n"),
        F.sum("intra_n").cast("int").alias("intra_n"),
        F.sum("intra_fee_n").cast("int").alias("intra_fee_n"),
    )
    out = grid.join(agg, ["service", "zone", "ts"], "left").fillna(0, ["pickups", "wait_n", "intra_n", "intra_fee_n"])
    return out.withColumn("year", F.year("ts"))


def run(months, out_dir, write_grid=True, stats_path=None, cores=None):
    spark = get_spark("taxi-etl", cores=cores)
    t0 = time.time()
    trips = tag_reason(load_trips(spark, months))
    agg = aggregate(trips).cache()
    stats = agg.groupBy("service", "src_month", "reason").agg(F.sum("trips").alias("trips")).toPandas()
    t_agg = time.time() - t0
    ok = agg.filter(F.col("reason") == "ok")
    n_out = None
    if write_grid:
        grid = complete_grid(spark, ok, months)
        (grid.repartition("year").sortWithinPartitions("service", "zone", "ts")
         .write.mode("overwrite").partitionBy("year").parquet(out_dir))
        n_out = spark.read.parquet(out_dir).count()
    elapsed = time.time() - t0
    agg.unpersist()
    if stats_path:
        os.makedirs(os.path.dirname(stats_path), exist_ok=True)
        stats.sort_values(["service", "src_month", "reason"]).to_csv(stats_path, index=False)
    n_in = int(stats["trips"].sum())
    spark.stop()
    return {"months": len(months), "input_trips": n_in, "grid_rows": n_out, "agg_seconds": t_agg,
            "total_seconds": elapsed}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", default=None, help="comma-separated YYYY-MM list")
    ap.add_argument("--n-months", type=int, default=None, help="first N months of config.MONTHS")
    ap.add_argument("--out", default=os.path.join(C.PROC, "hourly"))
    ap.add_argument("--stats", default=os.path.join(C.OUT, "metrics", "cleaning_stats.csv"))
    ap.add_argument("--no-grid", action="store_true")
    a = ap.parse_args()
    months = a.months.split(",") if a.months else C.MONTHS[: a.n_months] if a.n_months else C.MONTHS
    res = run(months, a.out, write_grid=not a.no_grid, stats_path=a.stats)
    print("RESULT " + json.dumps(res), flush=True)
