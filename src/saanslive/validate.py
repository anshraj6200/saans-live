"""Data quality checks run on every pipeline run. Failures become alerts."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    severity: str = "error"   # "error" stops training; "warning" only alerts

    def to_dict(self):
        return asdict(self)


def check_observations(obs: pd.DataFrame, today: pd.Timestamp, n_cities: int) -> list[Check]:
    if obs.empty:
        return [Check("observations present", False, "No observations stored")]
    checks = []
    req = {"city", "date", "pm25", "pm10", "aqi"}
    checks.append(Check("schema", req <= set(obs.columns), f"columns: {sorted(obs.columns)}"))
    bad = ~valid_mask(obs)
    recent = obs["date"] >= obs["date"].max() - pd.Timedelta(days=30)
    share = float(bad[recent].mean()) if recent.any() else 0.0
    checks.append(Check("values in physical range", not bad.any(),
                        f"{int(bad.sum())} rows quarantined ({share:.1%} of the last 30 days)",
                        "error" if share > 0.05 else "warning"))
    dups = obs.duplicated(["city", "date"]).sum()
    checks.append(Check("no duplicate city-days", dups == 0, f"{dups} duplicates"))
    latest = obs["date"].max()
    lag = (today - latest).days
    checks.append(Check("data is fresh", lag <= 2, f"latest observation {latest:%Y-%m-%d} ({lag} days old)"))
    yday = obs[obs["date"] == latest]["city"].nunique()
    checks.append(Check("city coverage on latest day", yday >= 0.8 * n_cities, f"{yday}/{n_cities} cities", "warning"))
    # sudden jumps are suspicious but can be real (Diwali, dust storms) -> warning only
    o = obs.sort_values(["city", "date"])
    jump = o.groupby("city")["aqi"].diff().abs()
    recent = o["date"] >= latest - pd.Timedelta(days=2)
    n_jump = int(((jump > 250) & recent).sum())
    checks.append(Check("no extreme day-to-day jumps (recent)", n_jump == 0, f"{n_jump} jumps > 250 AQI points", "warning"))
    return checks


def valid_mask(obs: pd.DataFrame) -> pd.Series:
    """Rows that are physically plausible. Others are quarantined (kept on disk, left out of modelling)."""
    return obs["pm25"].between(0, 1500) & obs["pm10"].between(0, 2000) & obs["aqi"].between(0, 500)


def blocking(checks: list[Check]) -> bool:
    return any(not c.passed and c.severity == "error" for c in checks)
