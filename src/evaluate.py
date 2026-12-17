"""Evaluation of the RQ1 / RQ2 predictions: MAE, RMSE, WAPE overall and by segment, improvements over baselines.

Outputs (outputs/metrics/):
  rq1_overall.csv     service x split x model
  rq1_segments.csv    test split: by peak / volume tier / holiday / area
  rq1_zone.csv        test split: per zone MAE for each model (map)
  rq1_ablation.csv    test split: GBT feature-group ablations, MAE change vs the full model
  rq1_bootstrap.csv   test split: MAE differences between model pairs with 95% day-block bootstrap CIs
  rq1_cross_segments.csv  test split: cross-platform contribution (MAE without vs with cross features) by segment
  rq2_monthly.csv     2025 by month (and Nov-Dec 2024 reference): frozen vs retrained models, by area
Usage: python src/evaluate.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd

import config as C

PRED = os.path.join(C.OUT, "predictions")
MET = os.path.join(C.OUT, "metrics")
RQ1_MODELS = ["b1", "b2", "b3", "lr", "gbt", "xgb", "ens"]
ABLATIONS = ["gbt_nocross", "gbt_nospatial", "gbt_noweather", "gbt_owncal"]


def metrics(df, models, y="y"):
    rows = []
    for m in models:
        if m not in df or df[m].isna().all():
            continue
        d = df[[y, m]].dropna()
        e = d[m] - d[y]
        rows.append({"model": m, "n": len(d), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                     "WAPE": e.abs().sum() / max(d[y].sum(), 1), "mean_y": d[y].mean()})
    return pd.DataFrame(rows)


def add_segments(df, info):
    df = df.merge(info[["zone", "area", "borough"]], on="zone", how="left")
    ts = pd.to_datetime(df["ts"])
    day = ts.dt.strftime("%Y-%m-%d")
    weekday = ts.dt.day_of_week < 5
    df["peak"] = np.where(weekday & ts.dt.hour.isin(C.PEAK_HOURS), "peak", "off-peak")
    df["holiday"] = np.where(day.isin(C.HOLIDAYS + C.SPECIAL_DAYS), "holiday/special", "regular day")
    # volume tier by the zone's training-period mean (mean of B1 over the zone's hours)
    zm = df.groupby(["service", "zone"])["b1"].transform("mean") if "b1" in df else df.groupby(["service", "zone"])["b1_frozen"].transform("mean")
    df["zone_mean"] = zm
    df["tier"] = "inactive (<0.5/h)"
    for s in df["service"].unique():
        sel = (df["service"] == s) & (df["zone_mean"] >= 0.5)
        zmeans = df.loc[sel].groupby("zone")["zone_mean"].first()
        q1, q2 = zmeans.quantile([1 / 3, 2 / 3])
        df.loc[sel & (df["zone_mean"] < q1), "tier"] = "low volume"
        df.loc[sel & (df["zone_mean"] >= q1) & (df["zone_mean"] < q2), "tier"] = "medium volume"
        df.loc[sel & (df["zone_mean"] >= q2), "tier"] = "high volume"
    return df


def improvement(tab, keys):
    out = []
    for k, g in tab.groupby(keys):
        g = g.set_index("model")
        for m in g.index:
            r = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
            r.update(model=m, MAE=g.loc[m, "MAE"], RMSE=g.loc[m, "RMSE"], WAPE=g.loc[m, "WAPE"], n=g.loc[m, "n"],
                     mean_y=g.loc[m, "mean_y"])
            for b in ("b1", "b2", "b3"):
                if b in g.index:
                    r[f"MAE_vs_{b}_%"] = 100 * (g.loc[b, "MAE"] - g.loc[m, "MAE"]) / g.loc[b, "MAE"]
            out.append(r)
    return pd.DataFrame(out)


def bootstrap(te, pairs, n_boot=2000, seed=0):
    """MAE(model) vs MAE(reference) in %, with 95% CIs from resampling whole days (keeps within-day correlation)."""
    rng = np.random.default_rng(seed)
    rows = []
    te = te.assign(day=pd.to_datetime(te["ts"]).dt.floor("D"))
    for s, g in te.groupby("service"):
        cols = sorted({c for p in pairs for c in p})
        err = g[cols].sub(g["y"], axis=0).abs()
        daily = err.groupby(g["day"]).sum()
        days = len(daily)
        idx = rng.integers(0, days, size=(n_boot, days))
        for m, ref in pairs:
            a, b = daily[m].values, daily[ref].values
            point = 100 * (a.sum() - b.sum()) / b.sum()
            boot = 100 * (a[idx].sum(1) - b[idx].sum(1)) / b[idx].sum(1)
            rows.append({"service": s, "model": m, "reference": ref, "MAE_diff_%": point,
                         "ci_low_%": np.percentile(boot, 2.5), "ci_high_%": np.percentile(boot, 97.5), "days": days})
    return pd.DataFrame(rows)


def load_with_xgb(kind, s):
    d = pd.read_parquet(os.path.join(PRED, f"{kind}_{s}.parquet"))
    for extra in ("xgb",):
        x = os.path.join(PRED, f"{kind}_{extra}_{s}.parquet")
        if os.path.exists(x):
            d = d.merge(pd.read_parquet(x), on=["zone", "ts"], how="left")
    return d


def rq1(info):
    df = pd.concat([load_with_xgb("rq1", s) for s in C.SERVICES if os.path.exists(os.path.join(PRED, f"rq1_{s}.parquet"))])
    df = add_segments(df, info)
    models = RQ1_MODELS + ABLATIONS
    ov = [metrics(g, models).assign(service=s, split=sp) for (s, sp), g in df.groupby(["service", "split"])]
    ov = improvement(pd.concat(ov), ["service", "split"])
    ov.to_csv(os.path.join(MET, "rq1_overall.csv"), index=False)

    te = df[df["split"] == "test"]
    seg = []
    for dim in ("peak", "tier", "holiday", "area"):
        for (s, v), g in te.groupby(["service", dim]):
            seg.append(metrics(g, RQ1_MODELS).assign(service=s, dimension=dim, segment=v))
    seg = improvement(pd.concat(seg), ["service", "dimension", "segment"])
    seg.to_csv(os.path.join(MET, "rq1_segments.csv"), index=False)

    z = te.groupby(["service", "zone"]).apply(
        lambda g: pd.Series({**{f"MAE_{m}": (g[m] - g["y"]).abs().mean() for m in RQ1_MODELS}, "mean_y": g["y"].mean()}),
        include_groups=False).reset_index()
    z.to_csv(os.path.join(MET, "rq1_zone.csv"), index=False)

    ab = ov[(ov["split"] == "test") & ov["model"].isin(["gbt"] + ABLATIONS)][["service", "model", "MAE", "RMSE", "WAPE"]]
    full = ab[ab["model"] == "gbt"].set_index("service")["MAE"]
    ab["MAE_change_vs_full_%"] = 100 * (ab["MAE"] - ab["service"].map(full)) / ab["service"].map(full)
    ab.to_csv(os.path.join(MET, "rq1_ablation.csv"), index=False)
    pairs = [("gbt", "b2"), ("gbt", "b3"), ("gbt", "lr"), ("ens", "gbt"), ("xgb", "gbt"), ("xgb", "b2"), ("xgb", "b3"), ("gbt", "gbt_nocross"),
             ("gbt", "gbt_nospatial"), ("gbt", "gbt_noweather"), ("gbt", "gbt_owncal")]
    bs = bootstrap(te, pairs)
    bs.to_csv(os.path.join(MET, "rq1_bootstrap.csv"), index=False)
    cs = []
    for dim in ("tier", "area", "holiday", "peak"):
        for (s, v), g in te.groupby(["service", dim]):
            e_full, e_nc = (g["gbt"] - g["y"]).abs().mean(), (g["gbt_nocross"] - g["y"]).abs().mean()
            cs.append({"service": s, "dimension": dim, "segment": v, "n": len(g), "MAE_gbt": e_full,
                       "MAE_gbt_nocross": e_nc, "cross_gain_%": 100 * (e_nc - e_full) / e_nc})
    pd.DataFrame(cs).to_csv(os.path.join(MET, "rq1_cross_segments.csv"), index=False)
    print(ov[ov["split"] == "test"][["service", "model", "MAE", "RMSE", "WAPE", "MAE_vs_b1_%", "MAE_vs_b2_%", "MAE_vs_b3_%"]].round(3).to_string(index=False))
    print(bs.round(2).to_string(index=False))
    return df


def rq2(info, rq1_df):
    files = [os.path.join(PRED, f"rq2_{s}.parquet") for s in C.SERVICES]
    if not all(os.path.exists(f) for f in files):
        print("RQ2 predictions missing, skipped")
        return
    df = pd.concat([load_with_xgb("rq2", s) for s in C.SERVICES]).merge(info[["zone", "area"]], on="zone", how="left")
    df["month"] = pd.to_datetime(df["ts"]).dt.strftime("%Y-%m")
    models = ["b1_frozen", "b2", "b3", "lr_frozen", "gbt_frozen", "xgb_frozen", "ens_frozen", "b1_retrain", "gbt_retrain"]
    rows = []
    for (s, mo), g in df.groupby(["service", "month"]):
        rows.append(metrics(g, models).assign(service=s, month=mo, area="All"))
        for a, ga in g.groupby("area"):
            rows.append(metrics(ga, models).assign(service=s, month=mo, area=a))
    # pre-policy reference: RQ1 test period (Nov-Dec 2024)
    ref = rq1_df[rq1_df["split"] == "test"].rename(columns={"b1": "b1_frozen", "gbt": "gbt_frozen", "lr": "lr_frozen",
                                                            "ens": "ens_frozen", "xgb": "xgb_frozen"})
    ref["month"] = pd.to_datetime(ref["ts"]).dt.strftime("%Y-%m")
    for (s, mo), g in ref.groupby(["service", "month"]):
        refm = ["b1_frozen", "b2", "b3", "lr_frozen", "gbt_frozen", "xgb_frozen", "ens_frozen"]
        rows.append(metrics(g, refm).assign(service=s, month=mo, area="All"))
        for a, ga in g.groupby("area"):
            rows.append(metrics(ga, refm).assign(service=s, month=mo, area=a))
    out = pd.concat(rows).sort_values(["service", "area", "month", "model"])
    out.to_csv(os.path.join(MET, "rq2_monthly.csv"), index=False)
    print(out[out["area"] == "All"].pivot_table(index=["service", "month"], columns="model", values="WAPE").round(3).to_string())


def main():
    os.makedirs(MET, exist_ok=True)
    info = pd.read_csv(os.path.join(C.PROC, "zone_info.csv"))
    d = rq1(info)
    rq2(info, d)


if __name__ == "__main__":
    main()
