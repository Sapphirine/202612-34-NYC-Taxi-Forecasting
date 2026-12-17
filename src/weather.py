"""Hourly weather for NYC (Central Park) from the Open-Meteo historical archive (ERA5-based, no API key).

Output: data/processed/weather.csv with columns ts (naive NYC wall-clock hour), temp_c, precip_mm, snow_cm.
Usage: python src/weather.py
"""
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd

import config as C

URL = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={s}&end_date={e}"
       "&hourly=temperature_2m,precipitation,snowfall&timezone=GMT")


def main():
    lat, lon = C.WEATHER_LATLON
    s, e = C.GRID_START.strftime("%Y-%m-%d"), (C.GRID_END - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    with urllib.request.urlopen(URL.format(lat=lat, lon=lon, s=s, e=e), timeout=120) as r:
        h = json.load(r)["hourly"]
    df = pd.DataFrame({"utc": pd.to_datetime(h["time"]), "temp_c": h["temperature_2m"],
                       "precip_mm": h["precipitation"], "snow_cm": h["snowfall"]})
    # UTC -> naive NYC wall clock, to match the TLC timestamps; the DST fall-back hour appears twice -> average it
    df["ts"] = df["utc"].dt.tz_localize("UTC").dt.tz_convert("America/New_York").dt.tz_localize(None)
    df = df.groupby("ts", as_index=False)[["temp_c", "precip_mm", "snow_cm"]].mean()
    full = pd.DataFrame({"ts": pd.date_range(C.GRID_START, C.GRID_END, freq="h", inclusive="left")})
    df = full.merge(df, on="ts", how="left").ffill().bfill()  # the DST spring-forward hour does not exist: fill it
    os.makedirs(C.PROC, exist_ok=True)
    df.to_csv(os.path.join(C.PROC, "weather.csv"), index=False)
    print(df.describe().T[["mean", "min", "max"]])


if __name__ == "__main__":
    main()
