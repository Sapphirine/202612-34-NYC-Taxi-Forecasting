"""Why do cross-platform features add little? Incremental-information analysis on Jan-Aug 2024 (training period).

For each target service s and other service o, on active zones:
  1. raw correlation of y_s(t) and y_o(t)                     (mostly the shared daily/weekly rhythm)
  2. deviations d = y - zone x day-of-week x hour mean        (remove the predictable rhythm), z-scored per zone
     corr(d_s(t), d_o(t))          same-hour common shocks
     corr(d_s(t), d_s(t-1))        what the target's own last hour tells
     corr(d_s(t), d_o(t-1))        what the other service's last hour tells
  3. OLS R^2 of d_s(t) on own lags (t-1, t-2, t-24, t-168) vs. own + other-service lags: the incremental R^2 is the
     information the other platform adds beyond the target's own history.
Output: outputs/metrics/cross_signal.csv
Usage: python src/cross_signal.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd

import config as C

LAGS = [1, 2, 24, 168]


def r2(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return 1 - res.var() / y.var()


def main():
    cols = ["zone", "ts", "hour", "dow"] + [f"y_{s}" for s in C.SERVICES]
    f = pd.read_parquet(os.path.join(C.PROC, "features"), columns=cols,
                        filters=[("month", "in", [f"2024-{m:02d}" for m in range(1, 9)])])
    f = f.sort_values(["zone", "ts"]).reset_index(drop=True)
    rows = []
    for s in C.SERVICES:
        active = f.groupby("zone")[f"y_{s}"].mean()
        active = active[active >= 5].index  # zones with >= 5 pickups/h on average for the target service
        g = f[f["zone"].isin(active)].copy()
        for x in C.SERVICES:
            prof = g.groupby(["zone", "dow", "hour"])[f"y_{x}"].transform("mean")
            d = g[f"y_{x}"] - prof
            g[f"d_{x}"] = d / d.groupby(g["zone"]).transform("std").replace(0, np.nan)
            for k in LAGS:
                g[f"d_{x}_l{k}"] = g.groupby("zone")[f"d_{x}"].shift(k)
        g = g.dropna()
        own = [f"d_{s}_l{k}" for k in LAGS]
        r2_own = r2(g[own].values, g[f"d_{s}"].values)
        for o in C.SERVICES:
            if o == s:
                continue
            other = [f"d_{o}_l{k}" for k in LAGS]
            r2_both = r2(g[own + other].values, g[f"d_{s}"].values)
            r2_other_only = r2(g[other].values, g[f"d_{s}"].values)
            rows.append({
                "target": s, "other": o, "zones": len(active), "rows": len(g),
                "raw_corr_same_hour": g[f"y_{s}"].corr(g[f"y_{o}"]),
                "dev_corr_same_hour": g[f"d_{s}"].corr(g[f"d_{o}"]),
                "dev_corr_own_lag1": g[f"d_{s}"].corr(g[f"d_{s}_l1"]),
                "dev_corr_other_lag1": g[f"d_{s}"].corr(g[f"d_{o}_l1"]),
                "r2_own_lags": r2_own, "r2_other_lags_only": r2_other_only, "r2_own_plus_other": r2_both,
                "incremental_r2": r2_both - r2_own,
                "share_of_explainable_added_%": 100 * (r2_both - r2_own) / max(r2_both, 1e-9),
            })
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(C.OUT, "metrics"), exist_ok=True)
    out.to_csv(os.path.join(C.OUT, "metrics", "cross_signal.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
