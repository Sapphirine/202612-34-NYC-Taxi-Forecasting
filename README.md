# Next Hour, Every Zone: NYC Pickup Forecasting with Apache Spark

EECS E6893 Big Data Analytics, final project.

> **Open the website first:** `site/index.html`. Double-click it, or drag it into Chrome, Edge, Firefox or Safari 16.4+.
> It contains the whole project: the story, the animations and the interactive forecast explorer. All data is embedded in
> the file and no server is needed. The page needs internet access only to load D3 and the web fonts from public CDNs.

## Problem

Where will riders be picked up in the next hour? We forecast **hourly pickups one hour ahead for each of the 263 NYC taxi
zones**, separately for **Yellow Taxi, Uber and Lyft**. The models use 2023–2025 TLC trip records: 843,752,700 trips,
19 GB of Parquet.

We also study how the **5 Jan 2025 Manhattan congestion pricing** shifted pickups, and whether the forecasts stay reliable
through that shock. The target is *observed pickups* (completed trips), not latent demand.

| | Question | Answer (details in [RESULTS.md](RESULTS.md)) |
|---|---|---|
| RQ1 | Do Spark models (MLlib LR and GBT, XGBoost via `xgboost.spark`) beat seasonal baselines for next-hour zone forecasts? | Yes. XGBoost cuts test MAE by 39–48% vs "same hour last week" and by 2–10% vs MLlib GBT. All 95% CIs exclude 0. The gain is largest on holidays (up to 68%). |
| RQ1b | Do Uber/Lyft pickups help forecast Yellow Taxi, and vice versa? | A little. Removing cross-platform features raises MAE by 1.6–2.5%. The exception is Uber → Lyft, which explains 12% more variance. |
| RQ2 | How did congestion pricing change pickups in the Congestion Relief Zone (CRZ) vs the rest of Manhattan? Do the forecasts survive it? | DiD effect on CRZ pickups: Uber +5.1%, Lyft −4.1%, Yellow −9.5% (borderline). Point forecasts stay accurate. The Yellow 80% interval drops to 64% coverage. |
| RQ3 | How does Spark processing time scale with data size (1→36 months) and cores (2→64)? | 39× more data takes 3.3× the time. Speed-up stops at 3.4× at 16 cores (I/O and shuffle bound). |

In addition, the models give **80%/90% conformal prediction intervals** for every zone-hour.

## What is in this package

```
README.md                this file
RESULTS.md               all final numbers, tables and limitations
project_proposal.md      original proposal
presentation_script.md   original presentation script
requirements.txt         Python packages (pinned versions)

site/index.html          THE WEBSITE: story, animations, interactive dashboard (standalone, about 4 MB)
site/template.html       page source (HTML/CSS/JS + D3); src/export_site.py injects the data

src/                     Spark pipeline (PySpark 3.5.3)
  config.py              paths, years, train/val/test splits, holidays, policy date
  spark_utils.py         SparkSession setup (UTC session time zone, Arrow, checkpointing)
  etl.py                 read 72 monthly files, clean, count per zone-hour, fill the complete grid
  zones.py               zone table, adjacency, GeoJSON, CRZ inference
  weather.py             Open-Meteo hourly weather (Central Park)
  features.py            leak-free features with Spark window functions
  models.py              baselines B1-B3, MLlib LinearRegression and GBTRegressor, ablations, 2025 retraining
  xgb_models.py          XGBoost on Spark (SparkXGBRegressor), main model
  intervals.py           split conformal prediction intervals
  evaluate.py            MAE/RMSE/WAPE, segments, day-block bootstrap CIs
  cross_signal.py        cross-platform signal analysis
  policy.py              congestion pricing: YoY difference-in-differences, event study, data-gap detection
  scalability.py         ETL timing for data size and core count
  export_site.py         builds site/index.html from the outputs
scripts/download_data.sh download TLC trip records and the zone shapefile
scripts/screenshot_site.py  desktop/phone, light/dark screenshots of the website (Playwright)
slurm/                   env.sh, run_all.sh (whole pipeline), etl_features.sh
queue/                   cpu_pool.sbatch + pool.py (SLURM CPU job pool used on HiPerGator)

outputs/metrics/         every result table as CSV (rq1_*, policy_*, intervals_coverage, cross_signal, importances, ...)
outputs/scalability/     results.csv (timings) and hardware.json
outputs/models/          chosen model settings (rq1_*.json, xgb_*.json) and conformal quantiles (intervals_q.json)
outputs/screenshots/     website screenshots
data/processed/          small derived files: zone_info.csv (incl. CRZ flag), zone_adjacency.csv,
                         taxi_zones.geojson, weather.csv
```

The package does not include the raw trip records (19 GB), the hourly grid and feature tables (about 1 GB), the
prediction Parquet files (627 MB) or the saved Spark model directories. All of them are rebuilt by the pipeline below.

## Website contents

| Section | What it shows |
|---|---|
| Hero | Animated 24-hour map of pickups per zone; toggles for service and weekday/weekend |
| Problem | Why next-hour zone forecasts matter and what makes them hard |
| Data | Trip counter, trips per year and service, the 3 Vs (variety, velocity, veracity) with cleaning numbers and the data gap found |
| Method | The six-step Spark pipeline, the feature groups and the six models compared |
| Results | Forecast replay for four moments (Thanksgiving, a busy JFK Sunday, New Year's Eve, a Saturday night), MAE by model, gains by segment, confidence intervals |
| Cross-platform | Why another platform's pickups add little, and the Uber → Lyft exception |
| Congestion pricing | CRZ map, DiD effects with CIs, year-over-year series, market share, forecast accuracy before and after |
| Scalability | Runtime vs data size and vs cores |
| Explore | Interactive dashboard: click any zone on the map, choose a service, date and hour (or press play), and compare actual, forecast, 80% interval, last week and historical average for every hour of Nov–Dec 2024 |

The layout adapts to phones and follows the system light/dark setting. Animations are off when the system asks for
reduced motion.

## Data

| Source | Years | Size | Use |
|---|---|---|---|
| [TLC Yellow Taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | 2023–2025 | 2.1 GB Parquet | Yellow pickups |
| TLC High-Volume FHV trip records (Uber HV0003, Lyft HV0005) | 2023–2025 | 17 GB Parquet | Uber / Lyft pickups, request-to-pickup wait |
| Taxi zone lookup and shapefile | – | 2.6 MB | boroughs, map, zone adjacency |
| [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) (Central Park) | 2023–2025 | hourly | weather features |
| US federal holidays and special days | 2023–2025 | list in `config.py` | calendar features |

The CRZ is inferred from the data: it is the set of zones whose intra-zone trips after 2025-01-05 carry a
`cbd_congestion_fee` (38 zones, all in Manhattan south of 60th St).

## Method

**Cleaning.** For each removed record, the first failing rule is logged:
- HVFHS license is not Uber or Lyft
- pickup falls outside the file's month
- unknown zone (264/265)
- duration is zero or negative, or longer than 6 h
- distance is negative
- amount is negative

99.6% of records are kept.

**Grid.** Pickups are counted per zone × hour × service, and empty hours are filled with 0. This gives 20,753,856 rows.

**Features.** Each model has 42 features. Hour *t* uses only data up to *t−1*.
- **Own history:**
  - lags of 1, 2, 3, 24, 168 and 336 h
  - rolling means over 3, 24 and 168 h, plus the 24 h standard deviation
  - 2-week and 4-week same-hour means
  - trend level and trend-adjusted last week
  - last-hour shock
  - last-hour wait time (Uber and Lyft only)
- **Cross-platform:** lags, rolling means, shock and trend of the two other services; their wait times; the service's share of pickups.
- **Neighbors:** pickups in adjacent zones, lagged 1, 24 and 168 h.
- **Weather at *t−1*:** temperature, precipitation (last hour and last 3 h), snow.
- **Calendar:** hour, day of week, weekend, holiday, special day.
- **Zone profiles:** computed on the training window only.

**Models.**

| | Model | Notes |
|---|---|---|
| B1 | Historical average | Mean of the same zone × weekday × hour, Jan–Aug 2024 |
| B2 | Same hour last week | |
| B3 | Trend-adjusted last week | |
| LR | MLlib linear regression | |
| GBT | MLlib gradient-boosted trees | Number of trees chosen per iteration on validation |
| XGBoost | `xgboost.spark` | Main model. The loss (squared, Poisson, Tweedie, absolute) is chosen on validation, with early stopping |

**Splits.**

| Period | Use |
|---|---|
| Jan–Aug 2024 | Train |
| Sep–Oct 2024 | Validation: model selection and conformal calibration |
| Nov–Dec 2024 | Test |
| 2023 | Lag history and the pre-policy year |
| 2025 | Frozen models (all year) and monthly expanding-window retraining (Jan–Jun) |

## Running the pipeline

The pipeline runs on HiPerGator (SLURM), with Spark in local mode on one node.

```bash
# environment (once)
module load python/3.11 java/17
python -m venv /path/to/workdir/pyenvs/taxi
/path/to/workdir/pyenvs/taxi/bin/pip install -r requirements.txt

# data (about 19 GB into data/raw/)
bash scripts/download_data.sh

# whole pipeline: weather → ETL → zones → features → policy → cross-signal → MLlib → XGBoost
#                 → intervals → evaluate → website (about 2.5 h on 32 cores)
srun -A YOUR_SLURM_ACCOUNT -p hpg-dev -N1 -c 32 --mem=128G -t 12:00:00 bash slurm/run_all.sh

# scalability benchmark (exclusive node)
srun -A YOUR_SLURM_ACCOUNT -p hpg-dev -N1 -c 64 --mem=240G --exclusive -t 4:00:00 \
  bash -c 'source slurm/env.sh; python src/scalability.py --core-sweep 2,4,8,16,32,64 --core-sweep-months 12'

# rebuild only the website from existing outputs
bash -c 'source slurm/env.sh; python src/export_site.py'
```

| Step | Script | Output |
|---|---|---|
| Download | `scripts/download_data.sh` | `data/raw/` |
| Weather | `src/weather.py` | `data/processed/weather.csv` |
| ETL | `src/etl.py` | `data/processed/hourly/` (20.75 M rows), `outputs/metrics/cleaning_stats.csv` |
| Zones | `src/zones.py` | `zone_info.csv`, `zone_adjacency.csv`, `taxi_zones.geojson` |
| Features | `src/features.py` | `data/processed/features/` (4.61 M zone-hours, 2024–2025) |
| Policy | `src/policy.py` | `outputs/metrics/policy_*.csv`, `data_gaps.csv` |
| Cross-platform | `src/cross_signal.py` | `outputs/metrics/cross_signal.csv` |
| MLlib models | `src/models.py rq1\|rq2 --service yellow\|uber\|lyft` | `outputs/models/`, `outputs/predictions/` |
| XGBoost on Spark | `src/xgb_models.py --service yellow\|uber\|lyft` | `rq1_xgb_*.parquet`, `rq2_xgb_*.parquet`, `xgb_importance_*.csv` |
| Prediction intervals | `src/intervals.py` | `intervals_coverage.csv`, `intervals_q.json` |
| Evaluation | `src/evaluate.py` | `outputs/metrics/rq1_*.csv`, `rq2_monthly.csv` |
| Scalability | `src/scalability.py` | `outputs/scalability/results.csv`, `hardware.json` |
| Website | `src/export_site.py` | `site/index.html` |

## Technology

- PySpark 3.5.3: DataFrame ETL, window functions, MLlib.
- XGBoost 3.2 (`xgboost.spark`).
- pandas, pyarrow, geopandas.
- D3 7.9 for the website.
- Runs on a HiPerGator node: Python 3.11, Java 17, SLURM.
