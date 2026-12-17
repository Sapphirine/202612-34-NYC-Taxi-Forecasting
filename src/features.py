"""Feature engineering on the complete hourly grid (training-window-independent features only).

One row per (zone, ts) with the three targets side by side (y_yellow, y_uber, y_lyft), so cross-platform features are
just the other services' columns. Every feature at hour t uses observations up to t-1 only:
  own / cross   lags 1,2,3,24,168,169,336,504,672 h, rolling means over the past 3/24/168 h, rolling std over 24 h
  seasonal      same-hour mean over the last 2 / 4 weeks; level ratio = last 24 h vs the same 24 h a week earlier;
                trend-adjusted naive = lag168 x level ratio; shock = (lag1 - lag169) / (roll168 + 1)
  market share  the service's share of all for-hire pickups in the zone over the last 24 h
  wait          mean Uber / Lyft request->pickup wait in the zone during t-1 (-1 when no trips)
  spatial       sum of pickups in adjacent zones at t-1, t-24, t-168, per service
  weather       temperature / precipitation / snowfall at t-1, precipitation over the past 3 h
  calendar      hour, day of week, weekend, federal holiday, special day (known in advance)
Zone profiles (training-period means, also the B1 baseline) depend on the training window and are added in models.py.

Usage: python src/features.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from pyspark.sql import Window
from pyspark.sql import functions as F

import config as C
from spark_utils import get_spark, ts_lit

LAGS = [1, 2, 3, 24, 168, 169, 336, 504, 672]
ROLLS = [3, 24, 168]
NB_LAGS = [1, 24, 168]


def build(spark):
    hourly = spark.read.parquet(os.path.join(C.PROC, "hourly"))
    wide = (hourly.groupBy("zone", "ts").pivot("service", C.SERVICES)
            .agg(F.first("pickups").alias("y"), (F.first("wait_sum") / F.first("wait_n")).alias("wait")))
    # pivot names: <service>_y, <service>_wait
    for s in C.SERVICES:
        wide = wide.withColumnRenamed(f"{s}_y", f"y_{s}").withColumnRenamed(f"{s}_wait", f"wait_{s}")
    wide = wide.drop("wait_yellow")

    # spatial: per-hour sum over adjacent zones
    adj = spark.read.csv(os.path.join(C.PROC, "zone_adjacency.csv"), header=True, inferSchema=True)
    nb = (adj.join(wide.select(F.col("zone").alias("nbr"), "ts", *[f"y_{s}" for s in C.SERVICES]), "nbr")
          .groupBy("zone", "ts").agg(*[F.sum(f"y_{s}").alias(f"nb_{s}") for s in C.SERVICES]))
    wide = wide.join(nb, ["zone", "ts"], "left").fillna(0, [f"nb_{s}" for s in C.SERVICES])

    w = Window.partitionBy("zone").orderBy("ts")
    cols = []
    for s in C.SERVICES:
        y = F.col(f"y_{s}")
        cols += [F.lag(y, k).over(w).alias(f"lag{k}_{s}") for k in LAGS]
        cols += [F.avg(y).over(w.rowsBetween(-k, -1)).alias(f"roll{k}_{s}") for k in ROLLS]
        cols += [F.lag(f"nb_{s}", k).over(w).alias(f"nblag{k}_{s}") for k in NB_LAGS]
    for s in ("uber", "lyft"):
        cols.append(F.coalesce(F.lag(f"wait_{s}", 1).over(w), F.lit(-1.0)).alias(f"waitl1_{s}"))
    for s in C.SERVICES:
        cols.append(F.stddev_samp(f"y_{s}").over(w.rowsBetween(-24, -1)).alias(f"std24_{s}"))
    feats = wide.select("zone", "ts", *[f"y_{s}" for s in C.SERVICES], "wait_uber", "wait_lyft", *cols)

    # derived seasonal / shock / share features (second pass: windows over window outputs)
    tot24 = sum(F.col(f"roll24_{s}") for s in C.SERVICES)
    for s in C.SERVICES:
        feats = (feats
                 .withColumn(f"sw2_{s}", (F.col(f"lag168_{s}") + F.col(f"lag336_{s}")) / 2)
                 .withColumn(f"sw4_{s}", (F.col(f"lag168_{s}") + F.col(f"lag336_{s}") + F.col(f"lag504_{s}")
                                          + F.col(f"lag672_{s}")) / 4)
                 .withColumn(f"lvl_{s}", (F.col(f"roll24_{s}") + 1) / (F.lag(f"roll24_{s}", 168).over(w) + 1))
                 .withColumn(f"adjnaive_{s}", F.col(f"lag168_{s}") * F.col(f"lvl_{s}"))
                 .withColumn(f"dev1_{s}", (F.col(f"lag1_{s}") - F.col(f"lag169_{s}")) / (F.col(f"roll168_{s}") + 1))
                 .withColumn(f"share_{s}", F.col(f"roll24_{s}") / (tot24 + 1e-6)))

    # weather at t-1 (shift the weather table forward by one hour), precipitation over t-3..t-1
    wx = spark.read.csv(os.path.join(C.PROC, "weather.csv"), header=True, inferSchema=True) \
        .withColumn("ts", F.to_timestamp("ts"))
    ww = Window.orderBy("ts")
    wx = wx.select(
        (F.col("ts") + F.expr("INTERVAL 1 HOUR")).alias("ts"),
        F.col("temp_c").alias("wx_temp"), F.col("precip_mm").alias("wx_precip"), F.col("snow_cm").alias("wx_snow"),
        F.sum("precip_mm").over(ww.rowsBetween(-2, 0)).alias("wx_precip3h"),
    )
    feats = feats.join(F.broadcast(wx), "ts", "left")

    hol = F.array(*[F.lit(d) for d in C.HOLIDAYS])
    spec = F.array(*[F.lit(d) for d in C.SPECIAL_DAYS])
    day = F.date_format("ts", "yyyy-MM-dd")
    feats = (feats
             .withColumn("hour", F.hour("ts"))
             .withColumn("dow", F.dayofweek("ts"))  # 1 = Sunday .. 7 = Saturday
             .withColumn("is_weekend", F.col("dow").isin(1, 7).cast("int"))
             .withColumn("is_holiday", F.array_contains(hol, day).cast("int"))
             .withColumn("is_special", F.array_contains(spec, day).cast("int"))
             .withColumn("month", F.date_format("ts", "yyyy-MM")))
    # 2023 only serves as lag history
    return feats.filter(F.col("ts") >= ts_lit(C.TRAIN[0]))


def main():
    spark = get_spark("taxi-features")
    out = os.path.join(C.PROC, "features")
    feats = build(spark)
    feats.repartition("month").sortWithinPartitions("zone", "ts").write.mode("overwrite").partitionBy("month").parquet(out)
    df = spark.read.parquet(out)
    n = df.count()
    nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns if c not in ("wait_uber", "wait_lyft")]).toPandas().T
    print(f"feature rows: {n} (expected {C.N_ZONES} zones x {(C.GRID_END - C.TRAIN[0]).days * 24} hours)")
    print("columns with nulls:", nulls[nulls[0] > 0].to_dict())
    spark.stop()


if __name__ == "__main__":
    main()
