import numpy as np
import pandas as pd
import pytest

from saanslive.aqi import aqi, category, sub_index, PM25
from saanslive.features import build
from saanslive.monitor import psi, score
from saanslive.transform import daily_air
from saanslive.validate import blocking, check_observations, valid_mask


def test_cpcb_aqi_breakpoints():
    assert sub_index([0, 30, 45, 250], PM25).tolist() == [0, 50, 75, 400]
    assert aqi([45], [80]).tolist() == [80]           # PM10 dominates
    assert aqi([np.nan], [80]).tolist() == [80]       # NaN-aware
    assert list(category([50, 51, 201, 450])) == ["Good", "Satisfactory", "Poor", "Severe"]


def test_daily_air_requires_18_hours():
    t = pd.date_range("2024-01-01", periods=24 + 10, freq="h")
    d = daily_air(pd.DataFrame({"time": t, "pm2_5": 60.0, "pm10": 90.0}), "X")
    assert d["date"].tolist() == [pd.Timestamp("2024-01-01")]  # the 10-hour day is dropped
    assert d["aqi"].iloc[0] == 100


def _obs(days=60):
    d = pd.date_range("2024-01-01", periods=days)
    return pd.DataFrame({"city": "Patna", "date": d, "aqi": np.arange(days, dtype=float) + 100, "pm25": 50.0, "pm10": 80.0})


@pytest.mark.parametrize("h", [1, 2])
def test_features_have_no_leakage(h):
    obs = _obs()
    f = build(obs, pd.DataFrame(), horizons=(h,)).set_index(["target"])
    t = pd.Timestamp("2024-02-10")
    assert f.loc[t, "aqi_0"] == obs.set_index("date").loc[t - pd.Timedelta(days=h), "aqi"]
    # changing everything after the origin must not change the features
    changed = obs.copy()
    changed.loc[changed["date"] > t - pd.Timedelta(days=h), "aqi"] += 999
    g = build(changed, pd.DataFrame(), horizons=(h,)).set_index("target")
    cols = [c for c in f.columns if c not in ("target_aqi",)]
    pd.testing.assert_series_equal(f.loc[t, cols], g.loc[t, cols], check_names=False)


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    assert psi(a, rng.normal(0, 1, 500)) < 0.1
    assert psi(a, rng.normal(2, 1, 500)) > 0.25


def test_validation_flags_bad_data():
    obs = _obs(40)
    obs.loc[3, "aqi"] = 900                      # one bad row: quarantined, warning only
    checks = check_observations(obs, pd.Timestamp("2024-02-10"), 1)
    assert not blocking(checks)
    assert any(c.name == "values in physical range" and c.severity == "warning" and not c.passed for c in checks)
    assert not valid_mask(obs).iloc[3]
    obs.loc[20:35, "aqi"] = 900                  # many bad rows: training must stop
    assert blocking(check_observations(obs, pd.Timestamp("2024-02-10"), 1))
    stale = check_observations(_obs(10), pd.Timestamp("2024-03-01"), 1)
    assert any(c.name == "data is fresh" and not c.passed for c in stale)


def test_scoring_and_interval_coverage():
    fc = pd.DataFrame({"city": ["A", "A"], "issued": pd.Timestamp("2024-01-02"), "target": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                       "horizon": [1, 2], "pred": [100, 120], "lo": [90, 100], "hi": [110, 130], "persistence": [95, 95], "cams": [np.nan, 150], "model_version": "v1"})
    obs = pd.DataFrame({"city": ["A"], "date": pd.to_datetime(["2024-01-02"]), "aqi": [105.0]})
    s = score(fc, obs)
    assert len(s) == 1 and bool(s["covered"].iloc[0])
