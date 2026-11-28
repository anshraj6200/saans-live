"""Saans Live daily pipeline.

    python -m saanslive.pipeline --mode backfill    # first run: history since Sept 2022, train v1
    python -m saanslive.pipeline --mode daily       # every morning (GitHub Actions cron)
    python -m saanslive.pipeline --mode retrain     # force a challenger

Every step is idempotent: re-running a day overwrites the same rows.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import pandas as pd

from . import monitor, predict, publish, store, train
from . import config
from .config import BACKFILL_START, DEGRADE_FACTOR, PSI_ALERT, RETRAIN_WEEKDAY
from .features import build
from .transform import daily_air, daily_weather
from .validate import blocking, check_observations, valid_mask


def needs_history(cities, start: str = None, max_per_run: int = 6) -> set[str]:
    """Self-healing: cities whose history is missing or incomplete (e.g. a failed backfill)."""
    start = pd.Timestamp(start or BACKFILL_START)
    obs, wx = store.load("observations"), store.load("weather")
    todo = []
    for c in cities:
        o = obs[obs["city"] == c["name"]] if len(obs) else obs
        w = wx[wx["city"] == c["name"]] if len(wx) else wx
        if len(o) < 300 or len(w) < 300 or o["date"].min() > start + pd.Timedelta(days=30):
            todo.append(c["name"])
    return set(todo[:max_per_run])


def ingest(cities, src, today: pd.Timestamp, mode: str, log):
    obs_rows, wx_rows, cams_rows = [], [], []
    yesterday = today - pd.Timedelta(days=1)
    heal = {c["name"] for c in cities} if mode == "backfill" else needs_history(cities)
    if heal and mode != "backfill":
        log(f"filling missing history for: {', '.join(sorted(heal))}")
    for c in cities:
        try:
            if c["name"] in heal:
                end = yesterday.strftime("%Y-%m-%d")
                air = src.air_hourly(c["lat"], c["lon"], start=BACKFILL_START, end=end)
                wx = src.weather_hourly(c["lat"], c["lon"], start=BACKFILL_START, end=end)
                obs_rows.append(daily_air(air, c["name"]))
                wx_rows.append(daily_weather(wx, c["name"]))
            # recent days + forecast (in every mode, so a backfill also gets today's forecasts)
            air = src.air_hourly(c["lat"], c["lon"], past_days=7, forecast_days=3)
            wx = src.weather_hourly(c["lat"], c["lon"], past_days=7, forecast_days=3)
            da, dw = daily_air(air, c["name"]), daily_weather(wx, c["name"])
            obs_rows.append(da[da["date"] <= yesterday])
            wx_rows.append(dw)
            fut = da[da["date"] >= today][["city", "date", "aqi"]].rename(columns={"date": "target"})
            fut.insert(1, "issued", today)
            cams_rows.append(fut)
        except Exception as e:  # one city failing must not stop the others
            log(f"!! {c['name']}: {e}")
    cat = lambda xs: pd.concat([x for x in xs if len(x)], ignore_index=True) if any(len(x) for x in xs) else pd.DataFrame()  # noqa: E731
    obs = store.upsert("observations", cat(obs_rows).drop(columns=["hours"], errors="ignore")) if any(len(x) for x in obs_rows) else store.load("observations")
    wx = store.upsert("weather", cat(wx_rows)) if any(len(x) for x in wx_rows) else store.load("weather")
    cams = store.upsert("cams", cat(cams_rows)) if any(len(x) for x in cams_rows) else store.load("cams")
    return obs, wx, cams


def run(mode: str = "daily", today: str | None = None, src=None) -> dict:
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)  # noqa: E731
    if src is None:
        from . import sources as src
    today_ts = pd.Timestamp(today) if today else pd.Timestamp.now(tz="Asia/Kolkata").normalize().tz_localize(None)
    alerts: list[dict] = []

    cities = src.locate_cities()
    log(f"mode={mode} today={today_ts:%Y-%m-%d} cities={len(cities)}")
    obs, wx, cams = ingest(cities, src, today_ts, mode, log)
    log(f"observations={len(obs)} weather={len(wx)} cams={len(cams)}")

    checks = check_observations(obs, today_ts, len(cities))
    for c in checks:
        if not c.passed:
            alerts.append({"type": "data-quality", "severity": c.severity, "title": f"Data check failed: {c.name}", "detail": c.detail})
    if obs.empty:
        raise SystemExit("No data at all - cannot continue")

    obs_all = obs
    obs = obs[valid_mask(obs)]            # quarantine implausible rows
    f = build(obs, wx)
    forecasts = store.load("forecasts")
    scored = monitor.score(forecasts, obs)
    reg = train.registry()
    champ = next((m for m in reg["models"] if m["version"] == reg["champion"]), None)

    # ---- decide whether to train ----
    reasons = []
    if not reg["champion"]:
        reasons.append("no champion model yet")
    if mode in ("retrain", "backfill"):
        reasons.append(f"{mode} requested")
    if today_ts.dayofweek == RETRAIN_WEEKDAY and not any(m["created"][:10] == today_ts.strftime("%Y-%m-%d") for m in reg["models"]):
        reasons.append("weekly retrain")
    if champ and len(scored):
        recent = scored[(scored["model_version"] == champ["version"]) & (scored["target"] > obs["date"].max() - pd.Timedelta(days=7))]
        if len(recent) >= 50:
            live_mae = (recent["pred"] - recent["actual"]).abs().mean()
            pers_mae = (recent["persistence"] - recent["actual"]).abs().mean()
            if live_mae > DEGRADE_FACTOR * champ["metrics"]["holdout_mae"] and live_mae > pers_mae:
                reasons.append(f"performance degraded (7-day MAE {live_mae:.1f} vs holdout {champ['metrics']['holdout_mae']:.1f})")
                alerts.append({"type": "performance", "severity": "warning", "title": "Forecast accuracy degraded",
                               "detail": f"7-day live MAE {live_mae:.1f} is above {DEGRADE_FACTOR}x the holdout MAE and worse than persistence ({pers_mae:.1f})."})
    trained = None
    if reasons and blocking(checks):
        alerts.append({"type": "training", "severity": "error", "title": "Training skipped: data checks failed", "detail": "; ".join(reasons)})
    elif reasons:
        log(f"training challenger: {'; '.join(reasons)}")
        trained = train.train_challenger(f, scored if len(scored) else None)
        trained["trigger"] = reasons
        reg = train.registry()
        reg["models"][-1]["trigger"] = reasons
        train.save_registry(reg)
        log(f"{trained['version']}: holdout MAE {trained['metrics']['holdout_mae']:.1f} (persistence {trained['metrics']['persistence_mae']:.1f}) -> {trained['status']}")
        if not trained["gate"]["passed"]:
            alerts.append({"type": "training", "severity": "warning", "title": f"Challenger {trained['version']} rejected", "detail": "; ".join(trained["gate"]["reasons"])})

    # ---- forecast ----
    version, model = train.load_champion()
    if model is not None and obs["date"].max() >= today_ts - pd.Timedelta(days=2):
        fc = predict.forecast(model, version, obs, wx, today_ts, cams[cams["issued"] == today_ts] if len(cams) else cams)
        forecasts = store.upsert("forecasts", fc)
        log(f"forecasts issued: {len(fc)}")
    scored = monitor.score(forecasts, obs)

    # ---- monitor ----
    end = obs["date"].max()
    board = monitor.leaderboard(scored, end) if len(scored) else {}
    daily = monitor.daily_mae(scored)
    dr = monitor.drift(f, end)
    drifting = [d["feature"] for d in dr if d["status"] == "drift"]
    if len(drifting) >= 2:
        alerts.append({"type": "drift", "severity": "warning", "title": "Feature drift detected",
                       "detail": f"PSI > {PSI_ALERT} vs the same weeks in earlier years for: {', '.join(drifting)}"})

    reg = train.registry()
    run_info = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode, "today": today_ts.strftime("%Y-%m-%d"),
                "trained": trained["version"] if trained else None, "champion": reg["champion"], "seconds": round(time.time() - t0, 1)}
    publish.publish(cities, obs_all, wx, forecasts, scored, reg, board, daily, dr, checks, alerts, run_info)
    (config.DATA / "alerts.json").write_text(json.dumps(alerts, indent=1))
    runs = pd.DataFrame([{**run_info, "alerts": len(alerts), "trained": run_info["trained"] or ""}])
    p = config.DATA / "runs.csv"
    runs.to_csv(p, mode="a", header=not p.exists(), index=False)
    log(f"done: champion={reg['champion']} alerts={len(alerts)}")
    return {"run": run_info, "alerts": alerts, "checks": checks}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["daily", "backfill", "retrain"], default="daily")
    ap.add_argument("--today", help="Override today's date (YYYY-MM-DD), for replays and tests")
    a = ap.parse_args()
    run(a.mode, a.today)  # problems become alerts (GitHub issues), so the run itself succeeds


if __name__ == "__main__":
    main()
