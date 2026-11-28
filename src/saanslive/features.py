"""Features for forecasting AQI on target day t, `horizon` days after the last observed day.

Only observations up to the origin (t - horizon) are used. Weather for the target day
comes from a forecast, which is available in advance. Tests check there is no leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CITIES, DIWALI

WX = ["temp_mean", "temp_min", "temp_range", "rh_mean", "wind_mean", "wind_max", "wind_night", "wind_u", "wind_v", "rain", "pressure"]
HORIZONS = (1, 2)


def _days_to_diwali(dates: pd.DatetimeIndex) -> np.ndarray:
    d = dates.to_numpy("datetime64[D]")
    diffs = (d[:, None] - DIWALI.to_numpy("datetime64[D]")[None, :]).astype(int)
    return np.clip(diffs[np.arange(len(d)), np.abs(diffs).argmin(1)], -15, 15)


def build(obs: pd.DataFrame, wx: pd.DataFrame, targets: pd.DataFrame | None = None, horizons=HORIZONS) -> pd.DataFrame:
    """Return one row per (city, target date, horizon).

    targets: optional frame of (city, target, horizon) to build for (used for live
    forecasts, where the target day has no observation yet). Otherwise every observed
    day is a training target.
    """
    rows = []
    wx_i = wx.set_index(["city", "date"]) if len(wx) else pd.DataFrame()
    for city, g in obs.groupby("city"):
        s = g.set_index("date").sort_index()
        full = pd.date_range(s.index.min(), max(s.index.max(), pd.Timestamp(targets["target"].max()) if targets is not None else s.index.max()))
        a = s["aqi"].reindex(full)
        pm25, pm10 = s["pm25"].reindex(full), s["pm10"].reindex(full)
        roll7, roll14 = a.rolling(7, min_periods=4).mean(), a.rolling(14, min_periods=7).mean()
        std7 = a.rolling(7, min_periods=4).std()
        w = wx_i.loc[city].reindex(full) if len(wx_i) and city in wx_i.index.get_level_values(0) else pd.DataFrame(index=full, columns=WX, dtype=float)
        if targets is None:
            tdates = s.index
            pairs = [(t, h) for h in horizons for t in tdates]
        else:
            tg = targets[targets["city"] == city]
            pairs = list(zip(pd.to_datetime(tg["target"]), tg["horizon"]))
        for t, h in pairs:
            o = t - pd.Timedelta(days=int(h))
            if o not in a.index or np.isnan(a.get(o, np.nan)):
                continue
            r = {"city": city, "target": t, "origin": o, "horizon": int(h),
                 "aqi_0": a[o], "aqi_1": a.get(o - pd.Timedelta(days=1), np.nan), "aqi_2": a.get(o - pd.Timedelta(days=2), np.nan),
                 "aqi_6": a.get(o - pd.Timedelta(days=6), np.nan), "mean_7": roll7[o], "mean_14": roll14[o], "std_7": std7[o],
                 "pm25_0": pm25[o], "pm10_0": pm10[o], "pm_ratio": pm25[o] / pm10[o] if pm10[o] else np.nan}
            wt = w.loc[t] if t in w.index else pd.Series(dtype=float)
            wo = w.loc[o] if o in w.index else pd.Series(dtype=float)
            for c in WX:
                r[f"wx_{c}"] = wt.get(c, np.nan)
            r["wx_wind_mean_origin"] = wo.get("wind_mean", np.nan)
            r["wx_rain_origin"] = wo.get("rain", np.nan)
            r["wx_pressure_change"] = wt.get("pressure", np.nan) - wo.get("pressure", np.nan)
            r["target_aqi"] = a.get(t, np.nan) if targets is None else np.nan
            rows.append(r)
    f = pd.DataFrame(rows)
    if f.empty:
        return f
    doy = f["target"].dt.dayofyear
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    f["dow"] = f["target"].dt.dayofweek
    f["diwali_days"] = _days_to_diwali(pd.DatetimeIndex(f["target"]))
    f["city"] = pd.Categorical(f["city"].astype(str), categories=[c for c, _ in CITIES])
    return f


def feature_columns(f: pd.DataFrame) -> list[str]:
    return [c for c in f.columns if c not in ("target", "origin", "target_aqi")]
