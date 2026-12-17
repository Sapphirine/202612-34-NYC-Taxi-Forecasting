"""Project-wide settings: paths, services, time ranges, data splits and Spark defaults."""
import os
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")


YEARS = [2023, 2024, 2025]
MONTHS = [f"{y}-{m:02d}" for y in YEARS for m in range(1, 13)]

# HVFHS license numbers -> service names (Juno HV0002 / Via HV0004 stopped operating before 2023)
HVFHS = {"HV0003": "uber", "HV0005": "lyft"}
SERVICES = ["yellow", "uber", "lyft"]

N_ZONES = 263  # TLC LocationID 1..263; 264/265 are "Unknown"/"Outside of NYC"
GRID_START = datetime(2023, 1, 1)
GRID_END = datetime(2026, 1, 1)  # exclusive

# Forecasting splits (RQ1) -- 2023 is used only as lag history and for the policy analysis
TRAIN = (datetime(2024, 1, 1), datetime(2024, 9, 1))
VAL = (datetime(2024, 9, 1), datetime(2024, 11, 1))
TEST = (datetime(2024, 11, 1), datetime(2025, 1, 1))
# Policy-shock evaluation (RQ2): congestion pricing started 2025-01-05 00:00
POLICY_DATE = datetime(2025, 1, 5)
SHIFT_EVAL = (datetime(2025, 1, 1), datetime(2026, 1, 1))
RETRAIN_MONTHS = [f"2025-{m:02d}" for m in range(1, 7)]  # monthly expanding-window retraining, Jan-Jun 2025

# Cleaning thresholds
MAX_TRIP_HOURS = 6

# Peak hours: weekdays 7-9 and 16-19 (hour-of-day start)
PEAK_HOURS = [7, 8, 9, 16, 17, 18, 19]

# US federal holidays (observed) and special days, 2023-2025
HOLIDAYS = [
    "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04",
    "2023-10-09", "2023-11-10", "2023-11-23", "2023-12-25",
    "2024-01-01", "2024-01-15", "2024-02-19", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02",
    "2024-10-14", "2024-11-11", "2024-11-28", "2024-12-25",
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01",
    "2025-10-13", "2025-11-11", "2025-11-27", "2025-12-25",
]
SPECIAL_DAYS = [  # Christmas Eve, New Year's Eve, day after Thanksgiving
    "2023-11-24", "2023-12-24", "2023-12-31",
    "2024-11-29", "2024-12-24", "2024-12-31",
    "2025-11-28", "2025-12-24", "2025-12-31",
]

AIRPORT_ZONES = [1, 132, 138]  # EWR, JFK, LaGuardia

# Weather point (Central Park)
WEATHER_LATLON = (40.7812, -73.9665)


def spark_cores():
    """Cores for Spark local mode: SPARK_CORES env, else the SLURM allocation, else 8."""
    for k in ("SPARK_CORES", "SLURM_CPUS_PER_TASK"):
        if os.environ.get(k):
            return int(os.environ[k])
    return 8
