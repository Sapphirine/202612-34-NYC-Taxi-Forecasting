"""Forecasting models (Spark MLlib) for next-hour pickups per zone, one model set per service.

Baselines   B1 historical average (training-window zone x day-of-week x hour mean)
            B2 seasonal naive (same hour last week)
            B3 trend-adjusted seasonal naive (same hour last week x last-24h level vs the same 24 h a week earlier)
Models      LR   LinearRegression (+ zone/hour/dow one-hot), regParam chosen on VAL
            GBT  GBTRegressor; depth, number of trees (per-iteration VAL MAE) and target transform (raw vs log1p)
                 chosen on VAL
            ENS  w * GBT + (1 - w) * LR, w chosen on VAL
Tasks
  rq1   fit on TRAIN (Jan-Aug 2024), select on VAL (Sep-Oct), predict VAL + TEST (Nov-Dec); GBT feature-group
        ablations (no cross-platform / no spatial / no weather / own history + calendar only) with the chosen settings
  rq2   policy shock (2025): frozen RQ1 models on all of 2025, plus monthly expanding-window retraining of B1 and GBT
        for RETRAIN_MONTHS (train on everything before the month, predict the month)

Usage: python src/models.py rq1 --service yellow     (or --service all)
       python src/models.py rq2 --service yellow
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import OneHotEncoder, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.sql import functions as F

import config as C
from features import NB_LAGS
from spark_utils import get_spark, ts_lit

MODELS = os.path.join(C.OUT, "models")
PRED = os.path.join(C.OUT, "predictions")
CAL = ["hour", "dow", "is_weekend", "is_holiday", "is_special"]
WEATHER = ["wx_temp", "wx_precip", "wx_snow", "wx_precip3h"]
PROF = ["prof_zone", "prof_zdh"]
OWN_LAGS = [1, 2, 3, 24, 168, 336]
LR_GRID = [0.0, 0.1, 1.0]
GBT_DEPTHS = [6, 8]
GBT_MAX_ITER = 500


def groups(s):
    own = [f"lag{k}_{s}" for k in OWN_LAGS] + [f"roll{k}_{s}" for k in (3, 24, 168)] + \
          [f"{f}_{s}" for f in ("std24", "sw2", "sw4", "lvl", "adjnaive", "dev1")]
    if s != "yellow":
        own.append(f"waitl1_{s}")
    cross = [f"share_{s}"]
    for o in C.SERVICES:
        if o != s:
            cross += [f"{f}_{o}" for f in ("lag1", "lag168", "roll24", "dev1", "lvl")]
            if o != "yellow":
                cross.append(f"waitl1_{o}")
    spatial = [f"nblag{k}_{s}" for k in NB_LAGS]
    return {"own": own, "cal": CAL, "prof": PROF, "cross": cross, "spatial": spatial, "weather": WEATHER}


def feature_set(s, drop=()):
    g = groups(s)
    return [c for k in ("own", "cal", "prof", "cross", "spatial", "weather") if k not in drop for c in g[k]]


def between(col, rng):
    return (F.col(col) >= ts_lit(rng[0])) & (F.col(col) < ts_lit(rng[1]))


def with_profiles(df, s, train_rng):
    """Zone mean and zone x dow x hour mean of y_s over the training window (B1 = prof_zdh)."""
    tr = df.filter(between("ts", train_rng))
    pz = tr.groupBy("zone").agg(F.avg(f"y_{s}").alias("prof_zone"))
    pzdh = tr.groupBy("zone", "dow", "hour").agg(F.avg(f"y_{s}").alias("prof_zdh"))
    return df.join(F.broadcast(pz), "zone", "left").join(F.broadcast(pzdh), ["zone", "dow", "hour"], "left") \
        .fillna(0.0, PROF)


def base_frame(spark, s, rng):
    df = spark.read.parquet(os.path.join(C.PROC, "features")).filter(between("ts", rng))
    keep = {"zone", "ts", f"y_{s}"} | set(feature_set(s)) - set(PROF)
    return (df.select(*sorted(keep))
            .withColumn("label", F.col(f"y_{s}").cast("double"))
            .withColumn("label_log", F.log1p(F.col(f"y_{s}").cast("double"))))


def gbt(feats, depth, max_iter=GBT_MAX_ITER, log_target=False):
    va = VectorAssembler(inputCols=feats, outputCol="features", handleInvalid="keep")
    return Pipeline(stages=[va, GBTRegressor(labelCol="label_log" if log_target else "label", featuresCol="features",
                                             maxDepth=depth, maxIter=max_iter, stepSize=0.1, subsamplingRate=0.8,
                                             maxBins=64, seed=42)])


def lr(feats, reg):
    num = [c for c in feats if c not in ("hour", "dow")]
    ohe = OneHotEncoder(inputCols=["zone", "hour", "dow"], outputCols=["zone_oh", "hour_oh", "dow_oh"])
    va = VectorAssembler(inputCols=num + ["zone_oh", "hour_oh", "dow_oh"], outputCol="features", handleInvalid="keep")
    return Pipeline(stages=[ohe, va, LinearRegression(labelCol="label", featuresCol="features", regParam=reg,
                                                      elasticNetParam=0.0, standardization=True, maxIter=100)])


def predict(model, df, name, log_target=False):
    p = F.expm1(F.col("prediction")) if log_target else F.col("prediction")
    return model.transform(df).select("zone", "ts", F.greatest(p, F.lit(0.0)).alias(name))


def val_mae(model, val, log_target=False):
    v = predict(model, val, "p", log_target).join(val.select("zone", "ts", "label"), ["zone", "ts"]).toPandas()
    return float((v["label"] - v["p"]).abs().mean())


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def best_iter(model, val, label_col):
    """(best number of trees, its VAL absolute error) from per-iteration evaluation."""
    vv = model.stages[0].transform(val).withColumn("label", F.col(label_col))
    errs = model.stages[-1].evaluateEachIteration(vv, "absolute")
    k = int(np.argmin(errs)) + 1
    return k, errs


def rq1(spark, s):
    t0 = time.time()
    df = with_profiles(base_frame(spark, s, (C.TRAIN[0], C.TEST[1])), s, C.TRAIN)
    df = df.withColumn("split", F.when(between("ts", C.TRAIN), "train").when(between("ts", C.VAL), "val")
                       .otherwise("test")).cache()
    log(f"[{s}] rows {df.count()}")
    train, val, evalset = df.filter("split = 'train'"), df.filter("split = 'val'"), df.filter("split != 'train'")
    full = feature_set(s)
    report = {"service": s, "n_features": len(full)}

    # LR
    best = None
    for reg in LR_GRID:
        m = lr(full, reg).fit(train)
        e = val_mae(m, val)
        log(f"[{s}] LR reg={reg} val MAE {e:.3f}")
        if best is None or e < best[0]:
            best = (e, reg, m)
    report["lr"] = {"regParam": best[1], "val_mae": best[0]}
    lr_model = best[2]
    lr_model.write().overwrite().save(os.path.join(MODELS, f"lr_{s}"))

    # GBT, raw target: depth x number of trees
    cands = []
    for d in GBT_DEPTHS:
        m = gbt(full, d).fit(train)
        k, errs = best_iter(m, val, "label")
        log(f"[{s}] GBT raw depth={d} best trees={k}/{len(errs)} val MAE {errs[k - 1]:.3f} "
            f"(at 100: {errs[99]:.3f}, at 300: {errs[299]:.3f}, at {len(errs)}: {errs[-1]:.3f})")
        cands.append({"target": "raw", "depth": d, "trees": k, "val_mae": errs[k - 1], "model": m if k == len(errs) else None})
    braw = min(cands, key=lambda c: c["val_mae"])
    # GBT, log1p target at the best raw depth (trees chosen on log-scale error, compared on the original scale)
    m = gbt(full, braw["depth"], log_target=True).fit(train)
    k, errs = best_iter(m, val, "label_log")
    mlog = m if k == len(errs) else gbt(full, braw["depth"], max_iter=k, log_target=True).fit(train)
    e_log = val_mae(mlog, val, log_target=True)
    log(f"[{s}] GBT log1p depth={braw['depth']} trees={k} val MAE {e_log:.3f} (raw best {braw['val_mae']:.3f})")
    if e_log < braw["val_mae"]:
        choice = {"target": "log1p", "depth": braw["depth"], "trees": k, "val_mae": e_log}
        gbt_model = mlog
    else:
        choice = {k_: braw[k_] for k_ in ("target", "depth", "trees", "val_mae")}
        gbt_model = braw["model"] or gbt(full, braw["depth"], max_iter=braw["trees"]).fit(train)
    report["gbt"] = choice
    report["gbt_candidates"] = [{k_: c[k_] for k_ in ("target", "depth", "trees", "val_mae")} for c in cands] + \
                               [{"target": "log1p", "depth": braw["depth"], "trees": k, "val_mae": e_log}]
    LOG = choice["target"] == "log1p"
    depth, ntrees = choice["depth"], choice["trees"]
    gbt_model.write().overwrite().save(os.path.join(MODELS, f"gbt_{s}"))
    imp = gbt_model.stages[-1].featureImportances.toArray()
    pd.DataFrame({"feature": full, "importance": imp}).sort_values("importance", ascending=False) \
        .to_csv(os.path.join(C.OUT, "metrics", f"gbt_importance_{s}.csv"), index=False)

    # predictions on VAL + TEST
    out = evalset.select("zone", "ts", "split", F.col("label").alias("y"), F.col("prof_zdh").alias("b1"),
                         F.col(f"lag168_{s}").cast("double").alias("b2"), F.col(f"adjnaive_{s}").alias("b3"))
    out = out.join(predict(lr_model, evalset, "lr"), ["zone", "ts"]) \
             .join(predict(gbt_model, evalset, "gbt", LOG), ["zone", "ts"])

    abl = {"gbt_nocross": ("cross",), "gbt_nospatial": ("spatial",), "gbt_noweather": ("weather",),
           "gbt_owncal": ("prof", "cross", "spatial", "weather")}
    for name, drop in abl.items():
        m = gbt(feature_set(s, drop), depth, max_iter=ntrees, log_target=LOG).fit(train)
        out = out.join(predict(m, evalset, name, LOG), ["zone", "ts"])
        log(f"[{s}] ablation {name} done")

    pdf = out.toPandas()
    # ensemble weight on VAL
    v = pdf[pdf["split"] == "val"]
    ws = np.round(np.arange(0, 1.01, 0.1), 1)
    errs = [float((w * v["gbt"] + (1 - w) * v["lr"] - v["y"]).abs().mean()) for w in ws]
    w = float(ws[int(np.argmin(errs))])
    pdf["ens"] = w * pdf["gbt"] + (1 - w) * pdf["lr"]
    report["ensemble"] = {"w_gbt": w, "val_mae": min(errs)}
    pdf.insert(0, "service", s)
    os.makedirs(PRED, exist_ok=True)
    pdf.to_parquet(os.path.join(PRED, f"rq1_{s}.parquet"), index=False)
    report["minutes"] = (time.time() - t0) / 60
    json.dump(report, open(os.path.join(MODELS, f"rq1_{s}.json"), "w"), indent=1)
    df.unpersist()
    log(f"[{s}] RQ1 done: {report}")


def month_range(ym):
    y, m = map(int, ym.split("-"))
    return datetime(y, m, 1), datetime(y + (m == 12), m % 12 + 1, 1)


def rq2(spark, s):
    t0 = time.time()
    info = json.load(open(os.path.join(MODELS, f"rq1_{s}.json")))
    depth, ntrees, LOG = info["gbt"]["depth"], info["gbt"]["trees"], info["gbt"]["target"] == "log1p"
    w = info["ensemble"]["w_gbt"]
    base = base_frame(spark, s, (C.TRAIN[0], C.SHIFT_EVAL[1])).cache()
    # frozen: RQ1 models and Jan-Aug 2024 profiles, applied to all of 2025
    fz = with_profiles(base, s, C.TRAIN).filter(between("ts", C.SHIFT_EVAL))
    gbt_frozen = PipelineModel.load(os.path.join(MODELS, f"gbt_{s}"))
    lr_frozen = PipelineModel.load(os.path.join(MODELS, f"lr_{s}"))
    out = fz.select("zone", "ts", F.col("label").alias("y"), F.col("prof_zdh").alias("b1_frozen"),
                    F.col(f"lag168_{s}").cast("double").alias("b2"), F.col(f"adjnaive_{s}").alias("b3"))
    out = out.join(predict(gbt_frozen, fz, "gbt_frozen", LOG), ["zone", "ts"]) \
             .join(predict(lr_frozen, fz, "lr_frozen"), ["zone", "ts"])
    pdf = out.toPandas()
    pdf["ens_frozen"] = w * pdf["gbt_frozen"] + (1 - w) * pdf["lr_frozen"]
    log(f"[{s}] frozen predictions: {len(pdf)} rows")

    parts = []
    for ym in C.RETRAIN_MONTHS:
        ms, me = month_range(ym)
        tr_rng = (C.TRAIN[0], ms)
        d = with_profiles(base, s, tr_rng)
        train, test = d.filter(between("ts", tr_rng)), d.filter(between("ts", (ms, me)))
        m = gbt(feature_set(s), depth, max_iter=ntrees, log_target=LOG).fit(train)
        p = test.select("zone", "ts", F.col("prof_zdh").alias("b1_retrain")) \
                .join(predict(m, test, "gbt_retrain", LOG), ["zone", "ts"])
        parts.append(p.toPandas())
        log(f"[{s}] retrain {ym} done")
    pdf = pdf.merge(pd.concat(parts), on=["zone", "ts"], how="left")
    pdf.insert(0, "service", s)
    pdf.to_parquet(os.path.join(PRED, f"rq2_{s}.parquet"), index=False)
    base.unpersist()
    log(f"[{s}] RQ2 done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["rq1", "rq2"])
    ap.add_argument("--service", default="all")
    a = ap.parse_args()
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(os.path.join(C.OUT, "metrics"), exist_ok=True)
    spark = get_spark(f"taxi-{a.task}")
    for s in (C.SERVICES if a.service == "all" else [a.service]):
        (rq1 if a.task == "rq1" else rq2)(spark, s)
    spark.stop()
