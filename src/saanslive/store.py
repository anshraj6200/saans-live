"""Tiny CSV data store. Plain CSV keeps the data human-readable and gives clean diffs,
so git history doubles as data versioning."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config

KEYS = {
    "observations": ["city", "date"],
    "weather": ["city", "date"],
    "cams": ["city", "issued", "target"],
    "forecasts": ["city", "issued", "target"],
}
DATES = {"observations": ["date"], "weather": ["date"], "cams": ["issued", "target"], "forecasts": ["issued", "target"]}


def path(name: str, root: Path | None = None) -> Path:
    return (root or config.DATA) / f"{name}.csv"


def load(name: str, root: Path | None = None) -> pd.DataFrame:
    p = path(name, root)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, parse_dates=DATES.get(name, []))


def upsert(name: str, new: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """Insert or replace rows by key (idempotent: re-running a day changes nothing)."""
    old = load(name, root)
    df = pd.concat([old, new], ignore_index=True) if len(old) else new.copy()
    df = df.drop_duplicates(subset=KEYS[name], keep="last").sort_values(KEYS[name]).reset_index(drop=True)
    (root or config.DATA).mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for c in DATES.get(name, []):
        out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%d")
    out.to_csv(path(name, root), index=False)
    return df
