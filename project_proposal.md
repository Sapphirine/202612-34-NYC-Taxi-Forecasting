# NYC Taxi Pickup Forecasting and Visualization with Apache Spark

**Course:** EECS E6893 — Big Data Analytics

## Project Objective

This project will develop a system that combines large-scale data processing, machine learning, and interactive visualization to forecast hourly yellow taxi pickups across New York City taxi zones. Our research question is: Can a model using historical pickup patterns and calendar features outperform a baseline that predicts the same pickup count as the corresponding hour one week earlier? The target represents observed pickups, rather than unmet passenger demand.

## Dataset

We will use the 2024 NYC Taxi and Limousine Commission (TLC) Yellow Taxi Trip Records, together with official taxi zone lookup and geographic boundary data. Pickup timestamps and zone identifiers will be aggregated into hourly pickup counts for each zone. The monthly Parquet files are publicly available through the NYC TLC data portal.

## Proposed Approach

We will use PySpark to load the monthly files, clean invalid records, and aggregate trips by zone and hour. Features will include zone, hour of day, day of week, weekend indicators, historical pickup counts, and rolling averages. We will compare a weekly seasonal baseline, linear regression, and gradient-boosted trees implemented with Spark MLlib. All features will use only information available before the forecast time.

A Streamlit dashboard will allow users to select a zone and historical forecast time, explore pickup patterns on a map, and compare predictions with actual counts. The demonstration will replay held-out historical data; live data ingestion is outside the project scope.

## Evaluation

We will use January–August for training, September–October for validation, and November–December for testing. Forecasts will be evaluated in a rolling one-hour-ahead setting using Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE). We will also examine performance during peak hours and across zones with different pickup volumes.

To assess processing scalability, we will measure preprocessing and aggregation times for one-, three-, six-, and twelve-month datasets under a fixed computing configuration. Results will include hardware specifications, partition settings, and repeated-run variability.
