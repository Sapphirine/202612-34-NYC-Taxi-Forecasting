# Results

All numbers come from `outputs/metrics/` and `outputs/scalability/`, produced by the pipeline in this repository.
Test period: Nov 1 to Dec 31 2024, 263 zones × 1,464 hours per service. Every forecast is made one hour ahead and uses
only data available before that hour.

## Data

| | |
|---|---|
| Trip records processed | 843,752,700 (Yellow Taxi + Uber + Lyft, Jan 2023 – Dec 2025, 72 monthly Parquet files, 19 GB) |
| Kept after cleaning | 99.6%. Largest removals: negative fares / voids (2.0 M), unknown zones 264/265 (0.67 M), drop-off before pick-up (0.60 M) |
| Hourly grid | 20,753,856 rows (263 zones × 26,304 hours × 3 services, empty hours = 0) |
| Feature table | 4,614,072 zone-hours (2024–2025) × 42 features per service |
| Data gaps found | Yellow Taxi files are almost empty for 22–24 Sep 2023. Weeks that touch these days are excluded from year-over-year comparisons |
| Congestion Relief Zone | 38 taxi zones inferred from `cbd_congestion_fee` on 2025 intra-zone trips, all in Manhattan south of 60th St |

## RQ1: forecasting accuracy (test MAE, pickups per zone-hour)

| Model | Yellow Taxi | Uber | Lyft |
|---|---|---|---|
| B1 historical average | 5.11 | 15.70 | 6.29 |
| B2 same hour last week | 5.79 | 18.73 | 7.71 |
| B3 trend-adjusted last week | 4.47 | 15.44 | 7.07 |
| Linear regression (MLlib) | 3.67 | 11.19 | 5.09 |
| Boosted trees (MLlib GBT) | 3.31 | 10.72 | 4.84 |
| **XGBoost on Spark** | **2.99** | **10.13** | **4.73** |
| WAPE of XGBoost | 16.1% | 12.6% | 18.2% |

Chosen settings (by validation MAE, Sep–Oct 2024):

| | Yellow Taxi | Uber | Lyft |
|---|---|---|---|
| XGBoost loss | Poisson | Poisson | absolute error |
| MLlib GBT | depth 6, 359 trees, raw target | depth 6, 496 trees, raw target | depth 6, 487 trees, log1p target |

**Change in test MAE with 95% CIs** from resampling whole test days (2,000 bootstrap draws over 61 days):

| Comparison | Yellow Taxi | Uber | Lyft |
|---|---|---|---|
| XGBoost vs B2 | −48.4% [−54.0, −42.0] | −45.9% [−51.0, −40.1] | −38.7% [−42.5, −34.7] |
| XGBoost vs B3 | −33.2% [−37.8, −28.8] | −34.4% [−39.7, −28.7] | −33.1% [−36.8, −29.5] |
| XGBoost vs MLlib GBT | −9.6% [−10.5, −8.7] | −5.5% [−6.2, −4.9] | −2.2% [−2.8, −1.8] |
| MLlib GBT vs MLlib LR | −9.8% [−12.6, −7.3] | −4.2% [−7.7, −0.9] | −4.9% [−6.6, −3.4] |

**Where XGBoost gains most vs B2** (MAE reduction):

| Segment | Yellow Taxi | Uber | Lyft |
|---|---|---|---|
| High-volume zones | 52% | 50% | 43% |
| Low-volume zones | 28% | 32% | 28% |
| Holidays / special days | 68% | 53% | 49% |
| Regular days | 45% | 45% | 37% |
| Peak hours | 53% | 47% | 40% |

"Same hour last week" fails worst on holidays, where last week was an ordinary day.

## RQ1b: cross-platform signal

**Feature ablation on MLlib GBT** (same depth and number of trees; test MAE change when a group is removed):

| Removed | Yellow Taxi | Uber | Lyft |
|---|---|---|---|
| Cross-platform features | +2.3% | +1.6% | +2.5% |
| Neighbor zones | +1.2% | +1.8% | +0.7% |
| Weather | −2.1% | −2.9% | −1.2% |

Removing cross-platform features makes the model worse, and all three increases are significant. Removing weather makes it *better* on the winter test months: the weather features learned on Jan–Aug do not transfer.

**Why the cross-platform gain is small.** Measured on Jan–Aug 2024, zones with at least 5 pickups/h:

- Raw same-hour correlation between services is 0.56–0.93, but this is mostly the shared daily and weekly rhythm.
- After removing each zone's usual weekday-hour count, a service's own last hour predicts its next hour better (correlation 0.36–0.60) than the other platform's last hour does (0.14–0.35).
- The other platform adds only 0.6–3.5% of the explainable variance beyond the target's own lags.
- The exception is Lyft ← Uber at 12.0%: the larger, less noisy Uber series is a cleaner local demand signal.

## RQ2: congestion pricing (from 5 Jan 2025)

**Difference-in-differences:** CRZ vs Manhattan outside the CRZ. The model uses weekly year-over-year log ratios with zone and week fixed effects and SEs clustered by zone. Transition, data-gap, Thanksgiving and Christmas–New Year weeks are excluded.

| | Effect on CRZ pickups | 95% CI |
|---|---|---|
| Yellow Taxi | −9.5% | [−18.7, +0.8] |
| Uber | +5.1% | [+1.8, +8.5] |
| Lyft | −4.1% | [−7.6, −0.6] |

Relative to the rest of Manhattan, Uber pickups in the zone rose while Lyft's fell. Yellow Taxi's fell by about 10%, but that estimate is only borderline significant.

In raw year-over-year terms (Jan 5 – Dec 31 2025 vs 2024):

| Area | Yellow Taxi | Uber | Lyft |
|---|---|---|---|
| CRZ | +13.8% | −7.3% | +7.6% |
| Manhattan outside the CRZ | +12.8% | −6.1% | +11.3% |

The outer boroughs are not a valid control for Yellow Taxi: its outer-borough pickups grew +64% in 2024 and +159% in 2025, which is unrelated to the toll.

**Forecast robustness** (WAPE inside the CRZ, models trained on Jan–Aug 2024 only):

| | Nov–Dec 2024 (pre) | Jan–Jun 2025 (post) |
|---|---|---|
| XGBoost, frozen | 10.7–16.7% (by service and month) | 9.7–15.4% |
| B1 historical average, frozen (Yellow) | 21.9–28.9% | 19.0–24.6% |

- Lag-based models adapt within hours, so the toll did not degrade them.
- Monthly retraining still helps where volumes drift. For Yellow Taxi city-wide, MLlib GBT error in June 2025 falls from 19.8% (frozen) to 16.4% (retrained).
- **Prediction intervals do not hold up as well.** The Yellow Taxi 80% interval covered 79% of test hours but only 64% of 2025 hours, so intervals need recalibration after a shift. Uber (78%) and Lyft (76%) stayed close to nominal.

## Prediction intervals (split conformal, calibrated on Sep–Oct 2024)

The score is |y − ŷ| / sqrt(ŷ + 1), with a separate quantile per zone-volume tier.

| | Yellow Taxi | Uber | Lyft |
|---|---|---|---|
| 80% interval coverage (test) | 79.2% | 75.2% | 77.6% |
| 90% interval coverage (test) | 88.9% | 85.7% | 88.1% |
| Mean 80% width (pickups) | 7.3 | 25.4 | 13.0 |

## RQ3: scalability (ETL: read, clean, aggregate, fill grid, write Parquet; median of 3 runs)

| Months (16 cores) | 1 | 3 | 6 | 12 | 24 | 36 |
|---|---|---|---|---|---|---|
| Input trips | 21.5 M | 66.2 M | 134.7 M | 270.8 M | 551.4 M | 843.8 M |
| Seconds | 25.5 | 31.2 | 32.2 | 37.4 | 58.1 | 82.9 |

| Cores (12 months) | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| Seconds | 124.6 | 76.6 | 47.5 | 37.0 | 38.9 | 39.9 |
| Speed-up vs 2 cores | 1.0× | 1.6× | 2.6× | 3.4× | 3.2× | 3.1× |

- **Data size:** 39× more data takes 3.3× the time. Fixed costs (JVM start-up, writing the complete grid) dominate small inputs.
- **Cores:** speed-up stops at 16 cores. Beyond that, Parquet reads from the shared Lustre file system and the shuffle are the bottleneck. The 64-core runs also varied the most.
- **Hardware:** one HiPerGator node, Spark 3.5.3 in local mode. Details are in `outputs/scalability/hardware.json`.

## Limitations

- The target is completed pickups, not demand. Riders who found no car are invisible, and rain mostly changes supply.
- The congestion pricing estimates are quasi-experimental. They rely on parallel year-over-year trends between the CRZ and the rest of Manhattan, and the 38-zone CRZ is an approximation of the policy boundary.
- The weather features use the previous hour's observation, not a forecast. They did not help on the winter test period.
- The scalability results are for a single node. They measure parallel efficiency, not cluster scale-out.
