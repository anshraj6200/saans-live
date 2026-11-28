"""Live evaluation and drift detection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PSI_ALERT

METHODS = {"pred": "Saans Live (LightGBM)", "persistence": "Persistence", "cams": "CAMS forecast"}


def score(forecasts: pd.DataFrame, obs: pd.DataFrame) -> pd.DataFrame:
    """Join forecasts with what actually happened."""
    if forecasts.empty:
        return pd.DataFrame()
    a = obs[["city", "date", "aqi"]].rename(columns={"date": "target", "aqi": "actual"})
    s = forecasts.merge(a, on=["city", "target"], how="inner")
    s["covered"] = (s["actual"] >= s["lo"]) & (s["actual"] <= s["hi"])
    return s


def leaderboard(scored: pd.DataFrame, end: pd.Timestamp) -> dict:
    out = {}
    for window in (7, 30, 3650):
        w = scored[scored["target"] > end - pd.Timedelta(days=window)]
        key = "all" if window > 365 else f"{window}d"
        out[key] = {}
        for h in (1, 2):
            g = w[w["horizon"] == h]
            row = {"n": int(len(g))}
            for col, name in METHODS.items():
                v = g.dropna(subset=[col])
                row[name] = round(float(np.mean(np.abs(v[col] - v["actual"]))), 1) if len(v) else None
            row["interval_coverage"] = round(float(g["covered"].mean()), 3) if len(g) else None
            out[key][f"h{h}"] = row
    return out


def daily_mae(scored: pd.DataFrame) -> list[dict]:
    if scored.empty:
        return []
    g = scored[scored["horizon"] == 1].groupby("target")
    rows = []
    for t, d in g:
        r = {"date": t.strftime("%Y-%m-%d"), "n": int(len(d))}
        for col, name in METHODS.items():
            v = d.dropna(subset=[col])
            r[col] = round(float(np.mean(np.abs(v[col] - v["actual"]))), 1) if len(v) else None
        rows.append(r)
    return rows


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index: how much a feature's distribution has shifted.
    < 0.1 stable, 0.1-0.25 moderate, > 0.25 significant."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < 50 or len(cur) < 20:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


DRIFT_FEATURES = ["aqi_0", "pm_ratio", "wx_temp_mean", "wx_rh_mean", "wx_wind_mean", "wx_rain"]


def drift(features: pd.DataFrame, end: pd.Timestamp, recent_days: int = 14) -> list[dict]:
    """Compare the last two weeks with the same calendar weeks in earlier years
    (a seasonal reference, so normal winter smog is not flagged as drift)."""
    f = features[features["horizon"] == 1]
    cur = f[f["target"] > end - pd.Timedelta(days=recent_days)]
    if cur.empty:
        return []
    doys = set(cur["target"].dt.dayofyear)
    window = {((d + k - 1) % 366) + 1 for d in doys for k in range(-15, 16)}
    ref = f[(f["target"] <= end - pd.Timedelta(days=recent_days)) & f["target"].dt.dayofyear.isin(window)]
    out = []
    for c in DRIFT_FEATURES:
        v = psi(ref[c].to_numpy(), cur[c].to_numpy())
        out.append({"feature": c, "psi": None if np.isnan(v) else round(v, 3),
                    "status": "n/a" if np.isnan(v) else "drift" if v > PSI_ALERT else "moderate" if v > 0.1 else "stable"})
    return out
