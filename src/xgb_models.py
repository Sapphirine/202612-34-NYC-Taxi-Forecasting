"""Modern GBDT on Spark: distributed XGBoost (xgboost.spark.SparkXGBRegressor, histogram trees) with count-aware losses.

Same features, splits and training-window profiles as models.py. For each service the objective is chosen on VAL
among squared error, Poisson, Tweedie and absolute error; the number of trees by early stopping on VAL MAE.
Outputs: outputs/predictions/rq1_xgb_<s>.parquet (VAL + TEST), rq2_xgb_<s>.parquet (2025, frozen model),
         outputs/models/xgb_<s>.json, outputs/metrics/xgb_importance_<s>.csv

Usage: python src/xgb_models.py --service yellow   (or all)
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import functions as F
from xgboost.spark import SparkXGBRegressor

import config as C
from models import MODELS, PRED, base_frame, between, feature_set, log, with_profiles
from spark_utils import get_spark

OBJECTIVES = [("reg:squarederror", {}), ("count:poisson", {"max_delta_step": 0.7}),
              ("reg:tweedie", {"tweedie_variance_power": 1.2}), ("reg:absoluteerror", {})]


def xgb(objective, extra, workers):
    return SparkXGBRegressor(features_col="features", label_col="label", num_workers=workers, tree_method="hist",
                             objective=objective, max_depth=8, learning_rate=0.05, n_estimators=3000, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, max_bin=256, eval_metric="mae",
                             early_stopping_rounds=100, validation_indicator_col="is_val", random_state=42, **extra)


def run(spark, s, workers):
    t0 = time.time()
    feats = feature_set(s)
    va = VectorAssembler(inputCols=feats, outputCol="features", handleInvalid="keep")
    df = with_profiles(base_frame(spark, s, (C.TRAIN[0], C.TEST[1])), s, C.TRAIN)
    df = df.withColumn("split", F.when(between("ts", C.TRAIN), "train").when(between("ts", C.VAL), "val")
                       .otherwise("test")).withColumn("is_val", F.col("split") == "val")
    df = va.transform(df).select("zone", "ts", "split", "is_val", "label", "features").cache()
    log(f"[{s}] xgb rows {df.count()}, features {len(feats)}")
    trval, val, evalset = df.filter("split != 'test'"), df.filter("split = 'val'"), df.filter("split != 'train'")
    best, cands = None, []
    for obj, extra in OBJECTIVES:
        m = xgb(obj, extra, workers).fit(trval)
        v = m.transform(val).select("label", F.greatest("prediction", F.lit(0.0)).alias("p")).toPandas()
        e = float((v["label"] - v["p"]).abs().mean())
        nt = m.get_booster().best_iteration + 1
        log(f"[{s}] XGB {obj} trees={nt} val MAE {e:.3f}")
        cands.append({"objective": obj, "trees": nt, "val_mae": e})
        if best is None or e < best[0]:
            best = (e, obj, nt, m)
    e, obj, nt, model = best
    imp = model.get_booster().get_score(importance_type="gain")
    names = {f"f{i}": f for i, f in enumerate(feats)}
    pd.DataFrame({"feature": [names.get(k, k) for k in imp], "gain": list(imp.values())}) \
        .sort_values("gain", ascending=False).to_csv(os.path.join(C.OUT, "metrics", f"xgb_importance_{s}.csv"), index=False)
    p = model.transform(evalset).select("zone", "ts", F.greatest("prediction", F.lit(0.0)).alias("xgb")).toPandas()
    p.to_parquet(os.path.join(PRED, f"rq1_xgb_{s}.parquet"), index=False)
    df.unpersist()

    # frozen model on 2025 (same Jan-Aug 2024 profiles)
    d25 = with_profiles(base_frame(spark, s, (C.TRAIN[0], C.SHIFT_EVAL[1])), s, C.TRAIN).filter(between("ts", C.SHIFT_EVAL))
    d25 = va.transform(d25).select("zone", "ts", "features")
    p25 = model.transform(d25).select("zone", "ts", F.greatest("prediction", F.lit(0.0)).alias("xgb_frozen")).toPandas()
    p25.to_parquet(os.path.join(PRED, f"rq2_xgb_{s}.parquet"), index=False)
    rep = {"service": s, "objective": obj, "trees": nt, "val_mae": e, "candidates": cands,
           "minutes": (time.time() - t0) / 60}
    json.dump(rep, open(os.path.join(MODELS, f"xgb_{s}.json"), "w"), indent=1)
    log(f"[{s}] XGB done: {rep}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--service", default="all")
    a = ap.parse_args()
    spark = get_spark("taxi-xgb")
    workers = int(spark.sparkContext.defaultParallelism)
    for s in (C.SERVICES if a.service == "all" else [a.service]):
        run(spark, s, workers)
    spark.stop()
