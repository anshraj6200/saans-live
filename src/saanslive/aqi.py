"""India's National AQI (CPCB) from 24-hour average PM2.5 and PM10."""
from __future__ import annotations

import numpy as np

# (conc_lo, conc_hi, index_lo, index_hi) for 24-hour averages, ug/m3
PM25 = [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200), (90, 120, 200, 300), (120, 250, 300, 400), (250, 500, 400, 500)]
PM10 = [(0, 50, 0, 50), (50, 100, 50, 100), (100, 250, 100, 200), (250, 350, 200, 300), (350, 430, 300, 400), (430, 600, 400, 500)]
CATEGORIES = [(50, "Good"), (100, "Satisfactory"), (200, "Moderate"), (300, "Poor"), (400, "Very Poor"), (500, "Severe")]


def sub_index(conc, table) -> np.ndarray:
    c = np.asarray(conc, dtype=float)
    out = np.full(c.shape, np.nan)
    for lo, hi, ilo, ihi in table:
        m = (c >= lo) & (c <= hi) & np.isnan(out)
        out[m] = ilo + (c[m] - lo) * (ihi - ilo) / (hi - lo)
    out[(c > table[-1][1])] = 500
    return np.round(out)


def aqi(pm25, pm10) -> np.ndarray:
    """Overall AQI = the higher of the two sub-indices (NaN-aware)."""
    return np.fmax(sub_index(pm25, PM25), sub_index(pm10, PM10))


def category(value) -> np.ndarray:
    v = np.asarray(value, dtype=float)
    names = np.array([n for _, n in CATEGORIES] + [None], dtype=object)
    idx = np.searchsorted([u for u, _ in CATEGORIES], v, side="left")
    out = names[np.minimum(idx, len(CATEGORIES) - 1)]
    out[np.isnan(v)] = None
    return out
