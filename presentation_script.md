# Presentation Script

## Slide 1

Our project aims to predict hourly Yellow Taxi pickups across New York City using Apache Spark and machine learning. Our main question is whether machine learning can outperform simple historical methods. The challenges include processing large datasets, capturing different patterns across zones and times, and avoiding future data leakage.

## Slide 2

For our data, we will use the 2024 NYC Yellow Taxi Trip Records, published by the Taxi and Limousine Commission. The dataset contains millions of trips, with pickup times and location IDs. We will also use taxi zone lookup and geographic data for mapping. In terms of the three Vs of big data, we have a large data volume, batch processing requirements, and different data formats. Using PySpark, we will clean the records and calculate hourly pickup counts for each zone.

## Slide 3

For our methods, we will use location, calendar information, previous pickup counts, and rolling averages as input features. We plan to compare four forecasting methods. The first baseline uses the historical average from January to August for the same zone, weekday, and hour. The second baseline simply uses the pickup count from the same hour one week earlier. Then we will train two machine learning models: Linear Regression and Gradient-Boosted Trees. We will use January to August for training, September to October for validation, and November to December for testing. Finally, we will compare predictions with actual pickup counts using MAE and Reseal predictions will use only information available before the forecast time.

## Slide 4

Our system has five main stages. First, we load the raw taxi data. Next, PySpark handles cleaning and hourly aggregation. We then generate features and train our models using Spark MLlib. The predictions and evaluation results will be stored and displayed in a Streamlit dashboard. Users will be able to select a taxi zone, explore historical trends, and compare predicted and actual pickups. We will also test Spark's processing performance using one, three, six, and twelve months of data.

## Slide 5

Finally, here is our project schedule. We will finish the proposal and data exploration first, followed by Spark data processing and machine learning model development. In early December, we plan to complete the dashboard and scalability experiments. We will then integrate and test the full system. Our team will divide the work into data engineering, machine learning, and visualization. Our final deliverables will include the code, trained models, dashboard, and evaluation report.
