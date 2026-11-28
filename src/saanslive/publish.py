"""Write the static JSON API served by GitHub Pages (web/public/api/v1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .aqi import category
from . import config
from .config import BIHAR, slug


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else round(float(o), 2)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d")
    return o


def write(name: str, obj, root: Path | None = None):
    p = (root or config.SITE_API) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_clean(obj), separators=(",", ":")))


def publish(cities: list[dict], obs, wx, fc, scored, reg, board, daily, drift, checks, alerts, run, root: Path | None = None):
    issued = fc["issued"].max() if len(fc) else None
    cols = ["city", "issued", "target", "horizon", "pred", "lo", "hi", "persistence", "cams", "model_version"]
    latest = fc[fc["issued"] == issued] if issued is not None else pd.DataFrame(columns=cols)
    last_obs = obs.sort_values("date").groupby("city").tail(1).set_index("city")
    champ = next((m for m in reg["models"] if m["version"] == reg["champion"]), None)

    rows = []
    for c in cities:
        n = c["name"]
        f = latest[latest["city"] == n].sort_values("horizon")
        days = [{"date": r.target, "horizon": int(r.horizon), "aqi": r.pred, "lo": r.lo, "hi": r.hi,
                 "category": category([r.pred])[0], "cams": r.cams, "persistence": r.persistence} for r in f.itertuples()]
        lo = last_obs.loc[n] if n in last_obs.index else None
        rows.append({"city": n, "state": c["state"], "slug": slug(n), "lat": c["lat"], "lon": c["lon"], "bihar": n in BIHAR,
                     "latest": None if lo is None else {"date": lo["date"], "aqi": lo["aqi"], "pm25": lo["pm25"], "pm10": lo["pm10"],
                                                        "category": category([lo["aqi"]])[0]},
                     "forecast": days})
    write("forecast.json", {"issued": issued, "model_version": reg["champion"], "cities": rows}, root)

    for c in cities:
        n = c["name"]
        o = obs[obs["city"] == n].sort_values("date").tail(180)
        s = scored[scored["city"] == n].sort_values("target").tail(240) if len(scored) else scored
        w = wx[wx["city"] == n].sort_values("date").tail(10)
        write(f"cities/{slug(n)}.json", {
            "city": n, "state": c["state"],
            "observed": [{"date": r.date, "aqi": r.aqi, "pm25": r.pm25, "pm10": r.pm10} for r in o.itertuples()],
            "forecasts": [{"target": r.target, "issued": r.issued, "horizon": int(r.horizon), "pred": r.pred, "lo": r.lo, "hi": r.hi,
                           "cams": r.cams, "persistence": r.persistence, "actual": r.actual, "model": r.model_version} for r in s.itertuples()] if len(s) else [],
            "upcoming": [{"target": d["date"], **d} for d in next(x["forecast"] for x in rows if x["city"] == n)],
            "weather": [{"date": r.date, "temp_mean": r.temp_mean, "wind_mean": r.wind_mean, "rain": r.rain, "rh_mean": r.rh_mean} for r in w.itertuples()],
        }, root)

    write("metrics.json", {"leaderboard": board, "daily_mae": daily, "drift": drift,
                           "champion_holdout": champ["metrics"] if champ else None}, root)
    write("models.json", {"champion": reg["champion"], "models": [{k: v for k, v in m.items()} for m in reg["models"]][::-1]}, root)
    write("status.json", {**run, "checks": [c.to_dict() for c in checks], "alerts": alerts,
                          "data": {"observations": int(len(obs)), "cities": int(obs["city"].nunique()) if len(obs) else 0,
                                   "first_date": obs["date"].min() if len(obs) else None, "last_date": obs["date"].max() if len(obs) else None,
                                   "forecasts_logged": int(len(fc)), "forecasts_scored": int(len(scored))}}, root)
    write("openapi.json", OPENAPI, root)


OPENAPI = {
    "openapi": "3.1.0",
    "info": {"title": "Saans Live API", "version": "1.0.0",
             "description": "Daily AQI forecasts for 30 Indian cities. Static JSON, refreshed every morning (IST) by GitHub Actions."},
    "servers": [{"url": "https://anshraj6200.github.io/saans-live/api/v1"}],
    "paths": {
        "/forecast.json": {"get": {"summary": "Latest forecasts (today and tomorrow) for every city, with 80% intervals and baselines"}},
        "/cities/{slug}.json": {"get": {"summary": "One city: last 180 days observed, scored forecast history, upcoming forecast, weather",
                                        "parameters": [{"name": "slug", "in": "path", "required": True, "schema": {"type": "string"}, "example": "patna"}]}},
        "/metrics.json": {"get": {"summary": "Live accuracy leaderboard (ML vs persistence vs CAMS), daily error, feature drift (PSI)"}},
        "/models.json": {"get": {"summary": "Model registry: every trained model, its metrics, promotion-gate result and status"}},
        "/status.json": {"get": {"summary": "Pipeline health: last run, data-quality checks, active alerts"}},
    },
}
