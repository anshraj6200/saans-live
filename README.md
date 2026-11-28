# Saans Live 🫁 · a self-running air quality forecasting system

**Live dashboard:** https://anshraj6200.github.io/saans-live/ · **API:** https://anshraj6200.github.io/saans-live/api/v1/forecast.json

Every morning at 7:53 IST, a GitHub Actions pipeline wakes up and, with no human involved:

1. **ingests** yesterday's air quality and the latest weather forecasts for **30 Indian cities**,
2. **validates** the data (schema, physical ranges, duplicates, freshness, coverage) and quarantines bad rows,
3. **retrains** the model weekly, or early if live accuracy degrades, behind a **champion/challenger gate**,
4. **forecasts** AQI for today and tomorrow with 80% prediction intervals, logging every forecast,
5. **monitors**: scores yesterday's forecasts against what happened, compares with baselines, and checks **feature drift (PSI)**,
6. **publishes** a versioned JSON API and this dashboard, and **opens a GitHub issue** for any alert (closing it once resolved).

It extends [Saans](https://github.com/anshraj6200/saans), a historical analysis of 9 years of CPCB data, into an operational ML system.

```
           ┌──────────── GitHub Actions (cron 02:23 UTC) ─────────────┐
 Open-Meteo│ ingest ─► validate ─► train? ─► forecast ─► monitor ─► publish │──► GitHub Pages (dashboard + JSON API)
 CAMS + WX │   │          │          │          │          │          │   │
           │   ▼          ▼          ▼          ▼          ▼          ▼   │
           │ data/*.csv  checks   models/    forecasts  metrics    issues  │
           │ (git = data versioning) registry.json  log   PSI drift  alerts │
           └──────────────────────────────────────────────────────────────┘
```

## What makes it an ML *system*, not just a model

| Concern | How it's handled | Code |
|---|---|---|
| Reproducible, versioned data | Idempotent upserts into plain CSVs committed by the bot: every day's data is a git diff | [`store.py`](src/saanslive/store.py) |
| Data quality | Schema, range, duplicate, freshness and coverage checks. Implausible rows are quarantined; training is blocked if > 5% are bad | [`validate.py`](src/saanslive/validate.py) |
| No leakage | Features for day *t* use observations only up to *t − horizon*; weather comes from forecasts, as at prediction time. A test changes all future data and checks nothing moves | [`features.py`](src/saanslive/features.py) |
| Training-serving consistency | Training weather comes from Open-Meteo's *Historical Forecast* API (archived forecasts), not reanalysis, so training inputs match live inputs | [`sources.py`](src/saanslive/sources.py) |
| Model registry | Every model gets a version, data window, holdout metrics, git SHA, feature importance, trigger and gate decision | [`train.py`](src/saanslive/train.py) |
| Safe deployment | A challenger is promoted only if it beats persistence on a 60-day holdout **and** is no more than 3% worse than the champion on the same live days | [`train.py`](src/saanslive/train.py) |
| Uncertainty | 10% / 90% quantile models give an 80% interval; live coverage is tracked | [`predict.py`](src/saanslive/predict.py) |
| Monitoring | Live leaderboard vs persistence and the CAMS physics forecast, daily MAE, interval coverage | [`monitor.py`](src/saanslive/monitor.py) |
| Drift | Population Stability Index vs the **same calendar weeks in earlier years**, so normal winter smog isn't flagged as drift | [`monitor.py`](src/saanslive/monitor.py) |
| Retraining policy | Weekly, or early when the 7-day live MAE exceeds 1.25× holdout MAE and is worse than persistence | [`pipeline.py`](src/saanslive/pipeline.py) |
| Alerting | Alerts become GitHub issues (deduplicated by title) and close automatically when resolved | [`scripts/sync_alerts.py`](scripts/sync_alerts.py) |
| Serving | Static, cache-friendly JSON API with an OpenAPI spec; no servers to run | [`publish.py`](src/saanslive/publish.py) |
| Resilience | Retries with backoff; one city failing doesn't stop the others; re-running a day changes nothing | [`sources.py`](src/saanslive/sources.py), [`pipeline.py`](src/saanslive/pipeline.py) |
| Testing | 10 tests incl. an offline end-to-end run (backfill → daily runs → weekly retrain → API) with a fake data source | [`tests/`](tests) |

## The model

LightGBM (L1 loss) predicting the CPCB AQI for today (h = 1) and tomorrow (h = 2) in a single model with a horizon feature:

- **Recent air:** AQI at the origin day and 1, 2 and 6 days before, 7/14-day means, 7-day volatility, PM2.5/PM10 ratio
- **Weather for the target day** (forecast): temperature, cool nights, humidity, mean, max and night-time wind, wind direction (u/v), rain, pressure change
- **Calendar:** season (day of year), weekday, days to Diwali
- **City** (categorical)

AQI is computed from 24-hour mean PM2.5 and PM10 using India's **CPCB breakpoints**.

## Honest caveats

- **Data source.** Air quality comes from **CAMS** (Copernicus) model estimates via Open-Meteo, because there is no free, key-less live feed of India's CPCB station data. Values are realistic but not official readings.
- **CAMS home advantage.** The "actual" values are CAMS's own analysis, so the CAMS forecast baseline has a home advantage. **Persistence is the fair yardstick.** Every CAMS forecast is logged from day one, so a later model can use it as an input.
- **Weather inputs.** Boundary-layer height (a key driver of smog) is only archived from 2025, so it is left out for now.

## Run it

```bash
pip install -e ".[dev]"
python -m saanslive.pipeline --mode backfill   # first run: data since Sept 2022 + model v1 (~3 min)
python -m saanslive.pipeline --mode daily      # what the cron runs
pytest -q                                      # 10 tests, offline
cd web && npm install && npm run dev           # dashboard at http://localhost:5173/saans-live/
```

Replay any day with `--today YYYY-MM-DD`.

## API

| Endpoint | Contents |
|---|---|
| `/api/v1/forecast.json` | Today + tomorrow for every city: AQI, 80% interval, category, CAMS and persistence |
| `/api/v1/cities/{slug}.json` | 180 days observed, scored forecast history, upcoming forecast, weather |
| `/api/v1/metrics.json` | Leaderboard (7 days / 30 days / all), daily MAE, drift |
| `/api/v1/models.json` | Model registry |
| `/api/v1/status.json` | Last run, data checks, alerts |
| `/api/v1/openapi.json` | OpenAPI 3.1 spec |

## Data and credits

Air quality: Copernicus Atmosphere Monitoring Service. Weather: national weather services. Both are accessed via [Open-Meteo](https://open-meteo.com) (CC BY 4.0).

Code: MIT License · Built by [Ansh Raj](https://anshraj6200.github.io)
