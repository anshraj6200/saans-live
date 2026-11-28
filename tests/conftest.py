import numpy as np
import pandas as pd
import pytest

from saanslive import config


class FakeSource:
    """Deterministic stand-in for Open-Meteo: winter smog, calm-wind build-up, rain washout."""

    def __init__(self, today: str, cities=("Patna", "Delhi", "Kochi", "Gaya", "Pune")):
        self.today = pd.Timestamp(today)
        self.cities = [c for c in config.CITIES if c[0] in cities]

    def locate_cities(self):
        return [{"name": n, "state": s, "lat": 20 + i, "lon": 80 + i} for i, (n, s) in enumerate(self.cities)]

    def _hours(self, start, end, past_days, forecast_days):
        if start:
            return pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
        return pd.date_range(self.today - pd.Timedelta(days=past_days), self.today + pd.Timedelta(days=forecast_days) - pd.Timedelta(hours=1), freq="h")

    def _weather(self, t, lat):
        doy = t.dayofyear.to_numpy()
        rng = np.random.default_rng(int(lat))
        day = (t.normalize() - pd.Timestamp("2020-01-01")).days.to_numpy()
        daily_noise = np.random.default_rng(int(lat) + 1).normal(0, 1, day.max() + 5)[day]
        wind = np.clip(8 + 4 * np.sin(2 * np.pi * (doy - 120) / 365) + 2 * daily_noise, 0.5, None)
        rain = np.where((doy > 170) & (doy < 270) & (daily_noise > 0), 1.5, 0.0)
        temp = 26 - 9 * np.cos(2 * np.pi * (doy - 15) / 365) + rng.normal(0, 0.5, len(t))
        return wind, rain, temp

    def weather_hourly(self, lat, lon, start=None, end=None, past_days=0, forecast_days=0):
        t = self._hours(start, end, past_days, forecast_days)
        wind, rain, temp = self._weather(t, lat)
        return pd.DataFrame({"time": t, "temperature_2m": temp, "relative_humidity_2m": 60 + 10 * np.cos(2 * np.pi * t.dayofyear / 365),
                             "wind_speed_10m": wind, "wind_direction_10m": 270.0, "precipitation": rain, "surface_pressure": 1005.0})

    def air_hourly(self, lat, lon, start=None, end=None, past_days=0, forecast_days=0):
        t = self._hours(start, end, past_days, forecast_days)
        wind, rain, _ = self._weather(t, lat)
        doy = t.dayofyear.to_numpy()
        level = 30 + ((lat - 20) % 10) * 9
        pm25 = level * (1 + 0.8 * np.cos(2 * np.pi * (doy - 10) / 365)) * (10 / (wind + 2)) * np.where(rain > 0, 0.6, 1.0)
        return pd.DataFrame({"time": t, "pm2_5": np.round(pm25, 1), "pm10": np.round(pm25 * 1.6, 1)})


@pytest.fixture
def tmp_project(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    monkeypatch.setattr(config, "MODELS", tmp_path / "models")
    monkeypatch.setattr(config, "SITE_API", tmp_path / "api")
    monkeypatch.setattr(config, "BACKFILL_START", "2023-01-01")
    import saanslive.pipeline as p
    monkeypatch.setattr(p, "BACKFILL_START", "2023-01-01")
    return tmp_path


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    from saanslive import sources
    monkeypatch.setattr(sources, "PAUSE", 0)
