from __future__ import annotations

import numpy as np
import pandas as pd

from .features import build


def forecast(model: dict, version: str, obs: pd.DataFrame, wx: pd.DataFrame, issued: pd.Timestamp, cams: pd.DataFrame) -> pd.DataFrame:
    """Forecast today (h=1 from yesterday) and tomorrow (h=2) for every city with fresh data."""
    last = obs["date"].max()
    targets = pd.DataFrame([{"city": c, "target": last + pd.Timedelta(days=h), "horizon": h}
                            for c in obs.loc[obs["date"] == last, "city"].unique() for h in (1, 2)])
    f = build(obs, wx, targets)
    if f.empty:
        return pd.DataFrame()
    X = f[model["features"]]
    b = model["boosters"]
    med, lo, hi = b["median"].predict(X), b["q10"].predict(X), b["q90"].predict(X)
    out = pd.DataFrame({
        "city": f["city"].astype(str), "issued": issued, "target": f["target"], "horizon": f["horizon"],
        "model_version": version, "pred": np.clip(med, 0, 500).round(0),
        "lo": np.clip(np.minimum(lo, med), 0, 500).round(0), "hi": np.clip(np.maximum(hi, med), 0, 500).round(0),
        "persistence": f["aqi_0"].round(0),
    })
    c = cams.rename(columns={"aqi": "cams"})[["city", "target", "cams"]] if len(cams) else pd.DataFrame(columns=["city", "target", "cams"])
    c = c.drop_duplicates(["city", "target"], keep="last")
    out = out.merge(c, on=["city", "target"], how="left")
    return out
