import json

import pandas as pd

from saanslive import config, pipeline, store, train
from conftest import FakeSource


def test_end_to_end_backfill_then_daily_runs(tmp_project):
    # 1. backfill: history + first model + first forecasts
    out = pipeline.run("backfill", "2024-06-01", src=FakeSource("2024-06-01"))
    reg = train.registry()
    assert reg["champion"] == "v1"
    v1 = reg["models"][0]
    assert v1["metrics"]["holdout_mae"] < v1["metrics"]["persistence_mae"]       # the synthetic weather signal is learnable
    fc = store.load("forecasts")
    assert set(fc["horizon"]) == {1, 2} and len(fc) == 10                        # 5 cities x today/tomorrow
    assert (fc["lo"] <= fc["pred"]).all() and (fc["pred"] <= fc["hi"]).all()

    # 2. three more days: forecasts get scored against what happened
    for d in ("2024-06-02", "2024-06-03", "2024-06-04"):
        pipeline.run("daily", d, src=FakeSource(d))
    m = json.loads((config.SITE_API / "metrics.json").read_text())
    assert m["leaderboard"]["7d"]["h1"]["n"] >= 10
    assert m["daily_mae"]

    # 3. idempotent: re-running a day does not duplicate rows
    n = len(store.load("forecasts"))
    pipeline.run("daily", "2024-06-04", src=FakeSource("2024-06-04"))
    assert len(store.load("forecasts")) == n

    # 4. published API
    api = config.SITE_API
    f = json.loads((api / "forecast.json").read_text())
    assert f["issued"] == "2024-06-04" and len(f["cities"]) == 5
    patna = json.loads((api / "cities" / "patna.json").read_text())
    assert patna["observed"] and patna["forecasts"] and patna["upcoming"]
    status = json.loads((api / "status.json").read_text())
    assert status["champion"] == train.registry()["champion"] and status["checks"]
    assert json.loads((api / "openapi.json").read_text())["openapi"].startswith("3.1")


def test_stale_data_raises_alert_and_blocks_training(tmp_project):
    pipeline.run("backfill", "2024-06-01", src=FakeSource("2024-06-01"))

    class Broken(FakeSource):
        def air_hourly(self, *a, **k):
            raise RuntimeError("API down")
    out = pipeline.run("retrain", "2024-06-10", src=Broken("2024-06-10"))
    titles = [a["title"] for a in out["alerts"]]
    assert "Data check failed: data is fresh" in titles
    assert "Training skipped: data checks failed" in titles
    assert train.registry()["champion"] == "v1"


def test_weekly_retrain_and_registry(tmp_project):
    pipeline.run("backfill", "2024-06-01", src=FakeSource("2024-06-01"))
    pipeline.run("daily", "2024-06-02", src=FakeSource("2024-06-02"))   # a Sunday -> weekly retrain
    reg = train.registry()
    assert len(reg["models"]) == 2
    assert reg["models"][1]["trigger"] == ["weekly retrain"]
    assert reg["models"][1]["status"] in ("champion", "rejected")
    assert all("gate" in m for m in reg["models"])


def test_self_healing_backfill(tmp_project):
    class Flaky(FakeSource):
        def weather_hourly(self, lat, lon, start=None, **k):
            if start and lat == 20:          # the first city's long history download fails
                raise RuntimeError("429 rate limited")
            return super().weather_hourly(lat, lon, start=start, **k)
    pipeline.run("backfill", "2024-06-01", src=Flaky("2024-06-01"))
    first = FakeSource("2024-06-01").locate_cities()[0]["name"]
    assert len(store.load("weather").query("city == @first")) < 300
    pipeline.run("daily", "2024-06-03", src=FakeSource("2024-06-03"))   # next run fills the gap
    assert len(store.load("weather").query("city == @first")) > 300
