"""Prediction intervals by split conformal prediction on top of the best point forecaster (chosen by VAL MAE).

Calibration set = VAL (Sep-Oct 2024), evaluation = TEST (Nov-Dec 2024) and 2025 (frozen model, policy shock).
Nonconformity scores
  absolute     |y - yhat|                                   -> same width everywhere
  scaled       |y - yhat| / sqrt(yhat + 1)                  -> wider where counts are larger (Poisson-like)
  scaled+tier  scaled score, quantile per zone-volume tier   (Mondrian / group-conditional conformal)
Interval: [max(0, yhat - q * scale), yhat + q * scale] with q the ceil((n+1)(1-alpha))/n score quantile.
Outputs: outputs/metrics/intervals_coverage.csv, outputs/predictions/intervals_<s>.parquet (TEST, 80% and 90%)
Usage: python src/intervals.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd

import config as C
from evaluate import add_segments

PRED = os.path.join(C.OUT, "predictions")
MET = os.path.join(C.OUT, "metrics")
LEVELS = [0.8, 0.9]


def load(s):
    d = pd.read_parquet(os.path.join(PRED, f"rq1_{s}.parquet"))
    for extra in ("xgb",):
        x = os.path.join(PRED, f"rq1_{extra}_{s}.parquet")
        if os.path.exists(x):
            d = d.merge(pd.read_parquet(x), on=["zone", "ts"], how="left")
    return d


def cq(scores, alpha):
    n = len(scores)
    return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))


def scale(yhat, method):
    return np.ones_like(yhat) if method == "absolute" else np.sqrt(np.maximum(yhat, 0) + 1)


def main():
    info = pd.read_csv(os.path.join(C.PROC, "zone_info.csv"))
    rows, keep, qexport = [], [], {}
    for s in C.SERVICES:
        d = add_segments(load(s), info)
        v = d[d["split"] == "val"]
        point = min([m for m in ("gbt", "xgb") if m in d], key=lambda m: (v[m] - v["y"]).abs().mean())
        d["yhat"] = d[point]
        cal, te = d[d["split"] == "val"], d[d["split"] == "test"].copy()
        r25 = os.path.join(PRED, f"rq2_xgb_{s}.parquet" if point == "xgb" else f"rq2_{s}.parquet")
        shift = None
        if os.path.exists(r25) and os.path.exists(os.path.join(PRED, f"rq2_{s}.parquet")):
            col = "xgb_frozen" if point == "xgb" else "gbt_frozen" if point == "gbt" else "ens_frozen"
            shift = pd.read_parquet(r25)
            if "y" not in shift:
                shift = shift.merge(pd.read_parquet(os.path.join(PRED, f"rq2_{s}.parquet"))[["zone", "ts", "y"]], on=["zone", "ts"])
            shift = shift.rename(columns={col: "yhat"}).merge(info[["zone", "area"]], on="zone")
            tiers = te.groupby("zone")["tier"].first()
            shift["tier"] = shift["zone"].map(tiers).fillna("inactive (<0.5/h)")
            shift["month"] = pd.to_datetime(shift["ts"]).dt.strftime("%Y-%m")
        for method in ("absolute", "scaled", "scaled+tier"):
            base = "absolute" if method == "absolute" else "scaled"
            sc_cal = (cal["y"] - cal["yhat"]).abs() / scale(cal["yhat"].values, base)
            for lvl in LEVELS:
                alpha = 1 - lvl
                if method == "scaled+tier":
                    q = sc_cal.groupby(cal["tier"]).apply(lambda x: cq(x.values, alpha)).to_dict()
                    qe = qexport.setdefault(s, {"point_model": point, "q": {},
                                                "zone_tier": te.groupby("zone")["tier"].first().astype(str).to_dict()})
                    qe["q"][str(lvl)] = {k: float(v) for k, v in q.items()}
                    qfun = lambda frame: frame["tier"].map(q).fillna(max(q.values())).values
                else:
                    qq = cq(sc_cal.values, alpha)
                    qfun = lambda frame, qq=qq: np.full(len(frame), qq)
                for name, frame in [("test", te)] + ([("2025", shift)] if shift is not None else []):
                    w = qfun(frame) * scale(frame["yhat"].values, base)
                    lo, hi = np.maximum(frame["yhat"].values - w, 0), frame["yhat"].values + w
                    cov = (frame["y"].values >= lo) & (frame["y"].values <= hi)
                    groups = [("all", "all", np.ones(len(frame), bool))]
                    dims = ["tier", "area"] + (["holiday", "peak"] if name == "test" else ["month"])
                    for dim in dims:
                        for val in frame[dim].dropna().unique():
                            groups.append((dim, val, (frame[dim] == val).values))
                    for dim, val, msk in groups:
                        rows.append({"service": s, "point_model": point, "method": method, "level": lvl, "eval": name,
                                     "dimension": dim, "segment": val, "n": int(msk.sum()),
                                     "coverage": float(cov[msk].mean()), "mean_width": float((hi - lo)[msk].mean()),
                                     "mean_y": float(frame["y"].values[msk].mean())})
                    if name == "test" and method == "scaled+tier":
                        te[f"lo{int(lvl * 100)}"], te[f"hi{int(lvl * 100)}"] = lo, hi
        keep.append(te[["zone", "ts", "yhat", "lo80", "hi80", "lo90", "hi90"]].assign(service=s, point_model=point))
    json.dump({s: {**v, "zone_tier": {int(z): t for z, t in v["zone_tier"].items()}} for s, v in qexport.items()},
              open(os.path.join(C.OUT, "models", "intervals_q.json"), "w"), indent=1)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(MET, "intervals_coverage.csv"), index=False)
    pd.concat(keep).to_parquet(os.path.join(PRED, "intervals_test.parquet"), index=False)
    a = out[(out["dimension"] == "all")]
    print(a.pivot_table(index=["service", "method", "level"], columns="eval", values=["coverage", "mean_width"]).round(3).to_string())


if __name__ == "__main__":
    main()
