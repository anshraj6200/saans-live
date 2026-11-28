"""Hourly -> daily tables."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .aqi import aqi

MIN_HOURS = 18   # a day needs at least 18 of 24 hourly values to count


def daily_air(h: pd.DataFrame, city: str) -> pd.DataFrame:
    d = h.assign(date=h["time"].dt.normalize())
    g = d.groupby("date").agg(pm25=("pm2_5", "mean"), pm10=("pm10", "mean"), hours=("pm2_5", "count")).reset_index()
    g = g[g["hours"] >= MIN_HOURS].copy()
    g["aqi"] = aqi(g["pm25"], g["pm10"])
    g.insert(0, "city", city)
    return g.round({"pm25": 1, "pm10": 1})


def daily_weather(h: pd.DataFrame, city: str) -> pd.DataFrame:
    d = h.assign(date=h["time"].dt.normalize())
    rad = np.deg2rad(d["wind_direction_10m"])
    d["wind_u"], d["wind_v"] = d["wind_speed_10m"] * np.sin(rad), d["wind_speed_10m"] * np.cos(rad)
    night = d["time"].dt.hour.isin([0, 1, 2, 3, 4, 5, 22, 23])
    g = d.groupby("date").agg(
        temp_mean=("temperature_2m", "mean"), temp_min=("temperature_2m", "min"), temp_max=("temperature_2m", "max"),
        rh_mean=("relative_humidity_2m", "mean"), wind_mean=("wind_speed_10m", "mean"), wind_max=("wind_speed_10m", "max"),
        wind_u=("wind_u", "mean"), wind_v=("wind_v", "mean"), rain=("precipitation", "sum"), pressure=("surface_pressure", "mean"),
        hours=("temperature_2m", "count"),
    ).reset_index()
    # calm nights trap pollution near the ground
    g = g.merge(d[night].groupby("date")["wind_speed_10m"].mean().rename("wind_night").reset_index(), on="date", how="left")
    g["temp_range"] = g["temp_max"] - g["temp_min"]
    g = g[g["hours"] >= MIN_HOURS].drop(columns="hours")
    g.insert(0, "city", city)
    num = g.select_dtypes("number").columns
    g[num] = g[num].round(2)
    return g
