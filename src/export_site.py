"""Build the project website: compact data from the pipeline outputs, inlined into site/template.html.

The interactive explorer covers every zone x service x hour of the test period (Nov-Dec 2024). Its arrays are packed
as little-endian uint16, gzip-compressed and base64-encoded (decoded in the browser with DecompressionStream):
  actual  pickups from 2024-10-25 (one extra week, so 'same hour last week' is derived in the browser)
  model   best model forecast x10, from 2024-11-01
  b1      historical average x10 by zone x hour-of-week (Mon 00:00 = 0)
Prediction intervals are rebuilt in the browser from the conformal quantile q of the zone's volume tier:
  [max(0, f - q*sqrt(f+1)), f + q*sqrt(f+1)].

Outputs: site/index.html (standalone), site/artifact.html (body only, for the claude.ai Artifact), site/data.json
Usage: python src/export_site.py
"""
import base64
import glob
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

import config as C

SITE = os.path.join(C.ROOT, "site")
MET = os.path.join(C.OUT, "metrics")
MOD = os.path.join(C.OUT, "models")
PRED = os.environ.get("TAXI_PRED_DIR", os.path.join(C.OUT, "predictions"))
SV = C.SERVICES
ACT0, PRED0, END = pd.Timestamp("2024-10-25"), pd.Timestamp("2024-11-01"), pd.Timestamp("2025-01-01")


def csv(name):
    p = os.path.join(MET, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def rnd(a, k=1):
    return [None if pd.isna(x) else round(float(x), k) for x in a]


def geo():
    g = json.load(open(os.path.join(C.PROC, "taxi_zones.geojson")))

    def r(c):
        return [r(x) for x in c] if isinstance(c[0], list) else [round(c[0], 4), round(c[1], 4)]
    for f in g["features"]:
        f["geometry"]["coordinates"] = r(f["geometry"]["coordinates"])
        f["properties"] = {}
    return g


def hourly(start, end):
    t = ds.dataset(os.path.join(C.PROC, "hourly"), format="parquet", partitioning="hive")
    h = t.to_table(columns=["service", "zone", "ts", "pickups"],
                   filter=ds.field("year").isin([start.year, (end - pd.Timedelta(hours=1)).year])).to_pandas()
    h["ts"] = pd.to_datetime(h["ts"]).dt.tz_localize(None)
    return h[(h["ts"] >= start) & (h["ts"] < end)]


def hero(h):
    day = h["ts"].dt.strftime("%Y-%m-%d")
    wd = h["ts"].dt.day_of_week
    dt = np.where(day.isin(C.HOLIDAYS + C.SPECIAL_DAYS), "skip", np.where(wd < 5, "weekday", "weekend"))
    h = h.assign(daytype=dt, hour=h["ts"].dt.hour)
    p = h[h["daytype"] != "skip"].groupby(["service", "daytype", "zone", "hour"])["pickups"].mean().reset_index()
    out = {}
    for s in SV:
        out[s] = {}
        for d in ("weekday", "weekend"):
            m = p[(p["service"] == s) & (p["daytype"] == d)].pivot(index="zone", columns="hour", values="pickups")
            out[s][d] = np.round(m.reindex(range(1, C.N_ZONES + 1)).fillna(0).values, 1).flatten().tolist()
    return out


def best_model(s):
    iq = jload(os.path.join(MOD, "intervals_q.json"))
    if iq and s in iq:
        return iq[s]["point_model"]
    cands = {}
    g = jload(os.path.join(MOD, f"rq1_{s}.json"))
    x = jload(os.path.join(MOD, f"xgb_{s}.json"))
    if g:
        cands["gbt"] = g["gbt"]["val_mae"]
    if x and os.path.exists(os.path.join(PRED, f"rq1_xgb_{s}.parquet")):
        cands["xgb"] = x["val_mae"]
    return min(cands, key=cands.get) if cands else "gbt"


def explorer():
    act = hourly(ACT0, END)
    hours_a, hours_p = int((END - ACT0) / pd.Timedelta(hours=1)), int((END - PRED0) / pd.Timedelta(hours=1))
    parts, layout = [], []
    best = {}
    t = ds.dataset(os.path.join(C.PROC, "hourly"), format="parquet", partitioning="hive")
    tr = t.to_table(columns=["service", "zone", "ts", "pickups"], filter=ds.field("year") == 2024).to_pandas()
    tr["ts"] = pd.to_datetime(tr["ts"]).dt.tz_localize(None)
    tr = tr[(tr["ts"] >= C.TRAIN[0]) & (tr["ts"] < C.TRAIN[1])]
    tr["how"] = tr["ts"].dt.day_of_week * 24 + tr["ts"].dt.hour
    for s in SV:
        a = act[act["service"] == s].pivot(index="zone", columns="ts", values="pickups").reindex(range(1, C.N_ZONES + 1))
        A = np.clip(a.fillna(0).values, 0, 65535).astype("<u2")
        m = best_model(s)
        best[s] = m
        f = os.path.join(PRED, f"rq1_xgb_{s}.parquet") if m == "xgb" else os.path.join(PRED, f"rq1_{s}.parquet")
        p = pd.read_parquet(f)
        p["ts"] = pd.to_datetime(p["ts"]).dt.tz_localize(None)
        p = p[p["ts"] >= PRED0].pivot(index="zone", columns="ts", values=m).reindex(range(1, C.N_ZONES + 1))
        M = np.clip(np.round(p.fillna(0).values * 10), 0, 65535).astype("<u2")
        b1 = tr[tr["service"] == s].groupby(["zone", "how"])["pickups"].mean().unstack().reindex(range(1, C.N_ZONES + 1))
        B = np.clip(np.round(b1.fillna(0).values * 10), 0, 65535).astype("<u2")
        assert A.shape == (C.N_ZONES, hours_a) and M.shape == (C.N_ZONES, hours_p) and B.shape == (C.N_ZONES, 168)
        for name, arr in (("actual", A), ("model", M), ("b1", B)):
            layout.append({"service": s, "name": name, "len": int(arr.size)})
            parts.append(arr.tobytes())
    blob = base64.b64encode(gzip.compress(b"".join(parts), 9)).decode()
    return {"actual_start": str(ACT0.date()), "pred_start": str(PRED0.date()), "hours_actual": hours_a,
            "hours_pred": hours_p, "layout": layout, "blob": blob, "best": best}


def main():
    os.makedirs(SITE, exist_ok=True)
    info = pd.read_csv(os.path.join(C.PROC, "zone_info.csv"))
    D = {}
    stats = csv("cleaning_stats.csv")
    tot, ok = int(stats["trips"].sum()), int(stats.loc[stats["reason"] == "ok", "trips"].sum())
    raw_gb = sum(os.path.getsize(f) for f in glob.glob(os.path.join(C.RAW, "*", "*.parquet"))) / 1e9
    D["meta"] = {"trips": tot, "clean": ok, "zones": C.N_ZONES, "months": len(C.MONTHS), "raw_gb": round(raw_gb, 1),
                 "grid_rows": C.N_ZONES * 3 * 26304, "feature_rows": C.N_ZONES * 17544,
                 "crz_zones": int(info["is_crz"].sum())}
    D["cleaning"] = stats[stats["reason"] != "ok"].groupby("reason")["trips"].sum().sort_values(ascending=False) \
        .astype(int).to_dict()
    D["by_service_year"] = stats[stats["reason"] == "ok"].assign(year=stats["src_month"].str[:4]) \
        .groupby(["year", "service"])["trips"].sum().unstack().astype(int).reset_index().to_dict(orient="records")
    D["geo"] = geo()
    D["zones"] = info[["zone", "zone_name", "borough", "area"]].to_dict(orient="records")
    D["hero"] = hero(hourly(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-09-01")))
    D["explorer"] = explorer()
    D["intervals_q"] = jload(os.path.join(MOD, "intervals_q.json"))

    ov = csv("rq1_overall.csv")
    D["overall"] = ov[ov["split"] == "test"].drop(columns=["split"]).round(4).to_dict(orient="records")
    for name in ("rq1_bootstrap", "rq1_ablation", "cross_signal", "rq1_cross_segments", "policy_did", "rq1_segments"):
        t = csv(name + ".csv")
        if t is not None:
            D[name] = t.round(4).to_dict(orient="records")
    D["xgb"] = {s: jload(os.path.join(MOD, f"xgb_{s}.json")) for s in SV}
    D["gbt"] = {s: jload(os.path.join(MOD, f"rq1_{s}.json")) for s in SV}
    imp = {}
    for s in SV:
        p = os.path.join(MET, f"xgb_importance_{s}.csv")
        if os.path.exists(p):
            t = pd.read_csv(p)
            t["share"] = t["gain"] / t["gain"].sum()
            imp[s] = t.head(8)[["feature", "share"]].round(4).to_dict(orient="records")
    D["importance"] = imp

    wk = csv("policy_weekly.csv")
    if wk is not None:
        wk = wk[wk["area"].isin(["CRZ", "Manhattan (non-CRZ)", "Outer boroughs", "All NYC"])]
        D["policy_weekly"] = {s: {a: {"week": g["week_start"].tolist(), "yoy": rnd(g["yoy_pct"])}
                                  for a, g in wk[wk["service"] == s].groupby("area")} for s in SV}
    ev = csv("policy_event.csv")
    if ev is not None:
        ev = ev[ev["control"] == "Manhattan (non-CRZ)"]
        D["policy_event"] = {s: {"week": g["week_start"].tolist(), "coef": rnd(g["coef_pct"]),
                                 "sd": round(float(g["pre_sd_pct"].iloc[0]), 2)} for s, g in ev.groupby("service")}
    sh = csv("policy_share_monthly.csv")
    if sh is not None:
        D["policy_share"] = {a: {s: {"month": g["month"].tolist(), "share": rnd(g["share_%"])}
                                 for s, g in sh[sh["area"] == a].groupby("service")}
                             for a in ["CRZ", "Manhattan (non-CRZ)", "Outer boroughs", "Airports", "All NYC"]}
    wt = csv("policy_wait_monthly.csv")
    if wt is not None:
        D["policy_wait"] = {s: {a: {"month": g["month"].tolist(), "wait": rnd(g["mean_wait_min"], 2)}
                                for a, g in wt[wt["service"] == s].groupby("area")} for s in ("uber", "lyft")}
    sm = csv("policy_summary.csv")
    if sm is not None:
        D["policy_summary"] = sm.round(2).to_dict(orient="records")
    r2 = csv("rq2_monthly.csv")
    if r2 is not None:
        r2 = r2[r2["area"].isin(["All", "CRZ", "Manhattan (non-CRZ)"]) & (r2["month"] <= "2025-06")]
        D["rq2"] = r2[["service", "area", "month", "model", "WAPE", "MAE"]].round(4).to_dict(orient="records")
    iv = csv("intervals_coverage.csv")
    if iv is not None:
        D["intervals"] = iv[iv["dimension"].isin(["all", "tier", "month"]) & (iv["method"] == "scaled+tier")] \
            .round(4).to_dict(orient="records")
    sc = os.path.join(C.OUT, "scalability", "results.csv")
    if os.path.exists(sc):
        r = pd.read_csv(sc)
        g = r.groupby(["sweep", "months", "cores"]).agg(median=("total_seconds", "median"), min=("total_seconds", "min"),
                                                         max=("total_seconds", "max"), trips=("input_trips", "first"),
                                                         runs=("total_seconds", "size")).reset_index()
        D["scalability"] = g.round(2).to_dict(orient="records")
        D["hardware"] = jload(os.path.join(C.OUT, "scalability", "hardware.json"))

    js = json.dumps(D, separators=(",", ":"), allow_nan=False, default=lambda o: None)
    open(os.path.join(SITE, "data.json"), "w").write(js)
    body = open(os.path.join(SITE, "template.html")).read().replace("__SITE_DATA__", js.replace("</", "<\\/"))
    open(os.path.join(SITE, "artifact.html"), "w").write(body)
    page = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
            "<style>html,body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style>\n</head>\n<body>\n"
            + body + "\n</body>\n</html>\n")
    open(os.path.join(SITE, "index.html"), "w").write(page)
    print(f"site data {len(js) / 1e6:.2f} MB (explorer blob {len(D['explorer']['blob']) / 1e6:.2f} MB); "
          f"best models {D['explorer']['best']}")


if __name__ == "__main__":
    main()
