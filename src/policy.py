"""RQ2 descriptive / quasi-experimental analysis of congestion pricing (started 2025-01-05) on pickups.

Year-over-year design that removes seasonality: each week is compared with the same week 52 weeks (364 days)
earlier. 2024 vs 2023 gives the pre-policy (placebo) gap between areas; 2025 vs 2024 the post-policy gap.
  DiD (zone level, two-way fixed effects on weekly YoY log ratios, SE clustered by zone):
      logratio_zw = a_z + g_w + beta * (CRZ_z x post_w) + e_zw     (CRZ zones vs a control area)
  event study: weekly mean YoY gap (CRZ - control) relative to its pre-policy mean
Also monthly mean Uber/Lyft wait times by area (request -> pickup).
Outputs in outputs/metrics/: policy_weekly.csv, policy_did.csv, policy_event.csv, policy_wait_monthly.csv,
policy_summary.csv, policy_share_monthly.csv. Descriptive: no causal claim beyond the stated assumptions (parallel YoY trends).
Usage: python src/policy.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

import config as C

MET = os.path.join(C.OUT, "metrics")
WEEK0 = pd.Timestamp("2023-01-02")  # a Monday; weeks run Monday..Sunday
MIN_WEEKLY = 50  # zone-weeks with fewer pickups (either year) are dropped from the zone-level regression


def load_daily():
    t = ds.dataset(os.path.join(C.PROC, "hourly"), format="parquet", partitioning="hive")
    df = t.to_table(columns=["service", "zone", "ts", "pickups", "wait_sum", "wait_n"]).to_pandas()
    df["ts"] = pd.to_datetime(df["ts"]).dt.tz_localize(None)
    df["day"] = df["ts"].dt.floor("D")
    return df.groupby(["service", "zone", "day"], as_index=False)[["pickups", "wait_sum", "wait_n"]].sum()


def gap_days(daily):
    """Days whose city-wide total for a service is < 30% of the median of the same weekday in the surrounding 9 weeks
    (data gaps in the published records, e.g. Yellow Taxi 21-24 Sep 2023)."""
    out = []
    for s, g in daily.groupby("service"):
        t = g.groupby("day")["pickups"].sum()
        for wd in range(7):
            x = t[t.index.dayofweek == wd]
            ref = x.rolling(9, center=True, min_periods=3).median()
            out += [(s, d) for d in x[x < 0.3 * ref].index]
    return pd.DataFrame(out, columns=["service", "day"])


def weekly_yoy(daily, info, gaps):
    d = daily[daily["day"] >= WEEK0].copy()
    d["week"] = (d["day"] - WEEK0).dt.days // 7
    w = d.groupby(["service", "zone", "week"], as_index=False)["pickups"].sum()
    w = w[w.groupby(["service", "zone", "week"])["pickups"].transform("size") > 0]
    full_weeks = d.groupby("week")["day"].nunique()
    w = w[w["week"].isin(full_weeks[full_weeks == 7].index)]
    prev = w.assign(week=w["week"] + 52).rename(columns={"pickups": "pickups_ly"})
    w = w.merge(prev, on=["service", "zone", "week"], how="inner")
    # drop weeks whose current or year-earlier week contains a data-gap day of that service
    g = gaps.assign(week=(gaps["day"] - WEEK0).dt.days // 7)
    bad = set(zip(g["service"], g["week"])) | set(zip(g["service"], g["week"] + 52))
    w = w[[k not in bad for k in zip(w["service"], w["week"])]]
    w["week_start"] = WEEK0 + pd.to_timedelta(w["week"] * 7, unit="D")
    return w.merge(info[["zone", "area", "is_crz"]], on="zone", how="left")


def area_series(w):
    a = w.groupby(["service", "area", "week", "week_start"], as_index=False)[["pickups", "pickups_ly"]].sum()
    tot = w.groupby(["service", "week", "week_start"], as_index=False)[["pickups", "pickups_ly"]].sum().assign(area="All NYC")
    a = pd.concat([a, tot])
    a["yoy_pct"] = 100 * (a["pickups"] / a["pickups_ly"] - 1)
    a["logratio"] = np.log(a["pickups"] / a["pickups_ly"])
    return a.sort_values(["service", "area", "week"])


def twfe(panel):
    """beta of y on D with zone and week fixed effects (balanced-ish panel, iterative demeaning), zone-clustered SE."""
    p = panel[["zone", "week", "y", "D"]].copy()
    for col in ("y", "D"):
        v = p[col].astype(float).values.copy()
        for _ in range(50):
            v = v - p.assign(v=v).groupby("zone")["v"].transform("mean").values
            v = v - p.assign(v=v).groupby("week")["v"].transform("mean").values
        p[col + "_dm"] = v
    x, y = p["D_dm"].values, p["y_dm"].values
    beta = (x @ y) / (x @ x)
    u = y - beta * x
    g = p.assign(s=x * u).groupby("zone")["s"].sum().values
    G, N = len(g), len(p)
    se = np.sqrt((g @ g) / (x @ x) ** 2 * G / (G - 1) * (N - 1) / (N - 2))
    return beta, se


def holiday_week(ws):
    days = pd.date_range(ws, periods=7) .append(pd.date_range(ws - pd.Timedelta(days=364), periods=7))
    return any(((d.month == 11) and (20 <= d.day <= 30)) or (d.month == 12 and d.day >= 20) or (d.month == 1 and d.day <= 3)
               for d in days)


def did(w):
    post_week = (pd.Timestamp(C.POLICY_DATE) - WEEK0).days // 7  # first full post-policy week (policy on a Sunday)
    post_week += 1 if (WEEK0 + pd.Timedelta(weeks=post_week)) < pd.Timestamp(C.POLICY_DATE) else 0
    rows, events = [], []
    for s in C.SERVICES:
        ws = w[(w["service"] == s) & (w["pickups"] >= MIN_WEEKLY) & (w["pickups_ly"] >= MIN_WEEKLY)].copy()
        ws["y"] = np.log(ws["pickups"] / ws["pickups_ly"])
        ws["post"] = ws["week"] >= post_week
        # skip the transition week that mixes pre and post days, and Thanksgiving / Christmas-New Year weeks, whose
        # dates shift between years and hit tourist-heavy CRZ zones differently from the control area
        ws = ws[ws["week"] != post_week - 1]
        ws = ws[~ws["week_start"].apply(holiday_week)]
        for ctrl in ("Manhattan (non-CRZ)", "Outer boroughs"):
            p = ws[ws["area"].isin(["CRZ", ctrl])].copy()
            p["D"] = (p["area"] == "CRZ") & p["post"]
            beta, se = twfe(p)
            rows.append({"service": s, "control": ctrl, "beta_log": beta, "se": se,
                         "effect_pct": 100 * (np.exp(beta) - 1),
                         "ci_low_pct": 100 * (np.exp(beta - 1.96 * se) - 1),
                         "ci_high_pct": 100 * (np.exp(beta + 1.96 * se) - 1),
                         "n_zones_crz": p.loc[p["area"] == "CRZ", "zone"].nunique(),
                         "n_zones_ctrl": p.loc[p["area"] == ctrl, "zone"].nunique()})
            # event study on area aggregates: weekly YoY gap relative to the pre-period mean gap
            agg = p.groupby(["area", "week"])[["pickups", "pickups_ly"]].sum().reset_index()
            agg["lr"] = np.log(agg["pickups"] / agg["pickups_ly"])
            gap = agg.pivot(index="week", columns="area", values="lr").dropna()
            gap = (gap["CRZ"] - gap[ctrl]).rename("gap").reset_index()
            pre = gap.loc[gap["week"] < post_week, "gap"]
            gap["coef_pct"] = 100 * (np.exp(gap["gap"] - pre.mean()) - 1)
            gap["rel_week"] = gap["week"] - post_week
            gap["week_start"] = WEEK0 + pd.to_timedelta(gap["week"] * 7, unit="D")
            events.append(gap.assign(service=s, control=ctrl, pre_sd_pct=100 * pre.std()))
    return pd.DataFrame(rows), pd.concat(events)


def wait_monthly(daily, info):
    d = daily[daily["service"].isin(["uber", "lyft"])].merge(info[["zone", "area"]], on="zone")
    d["month"] = d["day"].dt.strftime("%Y-%m")
    a = d.groupby(["service", "area", "month"], as_index=False)[["wait_sum", "wait_n"]].sum()
    t = d.groupby(["service", "month"], as_index=False)[["wait_sum", "wait_n"]].sum().assign(area="All NYC")
    a = pd.concat([a, t])
    a["mean_wait_min"] = a["wait_sum"] / a["wait_n"]
    return a


def share_monthly(daily, info):
    """Each service's share of all for-hire pickups, by area and month."""
    d = daily.merge(info[["zone", "area"]], on="zone")
    d["month"] = d["day"].dt.strftime("%Y-%m")
    a = d.groupby(["area", "month", "service"], as_index=False)["pickups"].sum()
    t = d.groupby(["month", "service"], as_index=False)["pickups"].sum().assign(area="All NYC")
    a = pd.concat([a, t])
    a["share_%"] = 100 * a["pickups"] / a.groupby(["area", "month"])["pickups"].transform("sum")
    return a


def summary(daily, info):
    d = daily.merge(info[["zone", "area"]], on="zone")
    out = []
    for label, (s1, e1), (s0, e0) in [
        ("Jan 5 - Jun 30 2025 vs same days 2024", ("2025-01-05", "2025-07-01"), ("2024-01-07", "2024-07-02")),
        ("Jan 5 - Dec 31 2025 vs 2024 (364-day shift)", ("2025-01-05", "2026-01-01"), ("2024-01-07", "2025-01-02")),
        ("2024 vs 2023 (placebo, 364-day shift)", ("2024-01-07", "2025-01-01"), ("2023-01-08", "2024-01-02"))]:
        cur = d[(d["day"] >= s1) & (d["day"] < e1)].groupby(["service", "area"])["pickups"].sum()
        ly = d[(d["day"] >= s0) & (d["day"] < e0)].groupby(["service", "area"])["pickups"].sum()
        r = (100 * (cur / ly - 1)).rename("yoy_pct").reset_index().assign(period=label)
        r["pickups"] = cur.values
        out.append(r)
    return pd.concat(out)


def main():
    os.makedirs(MET, exist_ok=True)
    info = pd.read_csv(os.path.join(C.PROC, "zone_info.csv"))
    daily = load_daily()
    gaps = gap_days(daily)
    gaps.to_csv(os.path.join(MET, "data_gaps.csv"), index=False)
    print("data-gap days:", gaps.groupby("service")["day"].apply(lambda x: [str(d.date()) for d in x]).to_dict())
    w = weekly_yoy(daily, info, gaps)
    area_series(w).to_csv(os.path.join(MET, "policy_weekly.csv"), index=False)
    d, e = did(w)
    d.to_csv(os.path.join(MET, "policy_did.csv"), index=False)
    e.to_csv(os.path.join(MET, "policy_event.csv"), index=False)
    wait_monthly(daily, info).to_csv(os.path.join(MET, "policy_wait_monthly.csv"), index=False)
    share_monthly(daily, info).to_csv(os.path.join(MET, "policy_share_monthly.csv"), index=False)
    sm = summary(daily, info)
    sm.to_csv(os.path.join(MET, "policy_summary.csv"), index=False)
    daily.to_parquet(os.path.join(C.PROC, "daily.parquet"), index=False)
    print(d.round(3).to_string(index=False))
    print(sm.pivot_table(index=["period", "area"], columns="service", values="yoy_pct").round(1).to_string())


if __name__ == "__main__":
    main()
