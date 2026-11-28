"""Open-Meteo clients (free, no API key).

- Air quality: CAMS model PM2.5 / PM10, hourly (history from Aug 2022 + 5-day forecast)
- Weather history: the Historical Forecast API (archived weather *forecasts*), so the model
  trains on the same kind of inputs it gets at prediction time
- Weather forecast: the Forecast API
"""
from __future__ import annotations

import json
import time
import unicodedata

import pandas as pd
import requests

from . import config
from .config import CITIES, TZ, WEATHER_VARS

AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_HIST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
WX_FC = "https://api.open-meteo.com/v1/forecast"
GEO = "https://geocoding-api.open-meteo.com/v1/search"

session = requests.Session()
session.headers["User-Agent"] = "saans-live (github.com/anshraj6200/saans-live)"


PAUSE = 1.0   # seconds between requests, to stay well inside the free-tier rate limits


def get(url: str, params: dict, tries: int = 6) -> dict:
    """GET with backoff. Rate limits (429) wait longer, honouring Retry-After when given."""
    last = ""
    for i in range(tries):
        time.sleep(PAUSE)
        try:
            r = session.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:160]}"
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"{url} -> {last}")
            wait = float(r.headers.get("Retry-After", 0) or 0) or (30 * (i + 1) if r.status_code == 429 else 2 ** i * 2)
        except requests.RequestException as e:
            last, wait = str(e), 2 ** i * 2
        time.sleep(min(wait, 120))
    raise RuntimeError(f"{url} failed after {tries} tries ({last})")


def _plain(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def locate_cities(cache=None) -> list[dict]:
    """Geocode each city once (matching the state) and cache the result."""
    cache = cache or config.DATA / "cities.json"
    if cache.exists():
        known = {c["name"]: c for c in json.loads(cache.read_text())}
    else:
        known = {}
    out = []
    for name, state in CITIES:
        if name not in known:
            res = get(GEO, {"name": name, "count": 10, "language": "en", "countryCode": "IN"}).get("results", [])
            match = [r for r in res if _plain(r.get("admin1", "")) == _plain(state)] or res
            if not match:
                raise RuntimeError(f"Could not geocode {name}, {state}")
            r = max(match, key=lambda r: r.get("population") or 0)
            known[name] = {"name": name, "state": state, "lat": round(r["latitude"], 4), "lon": round(r["longitude"], 4)}
        out.append(known[name])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def _hourly_frame(j: dict) -> pd.DataFrame:
    h = pd.DataFrame(j["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    return h


def air_hourly(lat: float, lon: float, start: str | None = None, end: str | None = None,
               past_days: int = 0, forecast_days: int = 0) -> pd.DataFrame:
    p = {"latitude": lat, "longitude": lon, "hourly": "pm2_5,pm10", "timezone": TZ}
    if start:
        p.update(start_date=start, end_date=end)
    else:
        p.update(past_days=past_days, forecast_days=forecast_days)
    return _hourly_frame(get(AIR, p))


def weather_hourly(lat: float, lon: float, start: str | None = None, end: str | None = None,
                   past_days: int = 0, forecast_days: int = 0) -> pd.DataFrame:
    p = {"latitude": lat, "longitude": lon, "hourly": ",".join(WEATHER_VARS), "timezone": TZ}
    if start:
        p.update(start_date=start, end_date=end)
        return _hourly_frame(get(WX_HIST, p))
    p.update(past_days=past_days, forecast_days=forecast_days)
    return _hourly_frame(get(WX_FC, p))
