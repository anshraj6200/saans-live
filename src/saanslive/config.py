from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODELS = ROOT / "models"
SITE_API = ROOT / "web" / "public" / "api" / "v1"

TZ = "Asia/Kolkata"
BACKFILL_START = "2022-09-01"   # CAMS air-quality history on Open-Meteo starts in August 2022

# (city, state) - state disambiguates geocoding (e.g. Aurangabad exists in 5 states).
CITIES: list[tuple[str, str]] = [
    ("Delhi", "Delhi"), ("Mumbai", "Maharashtra"), ("Kolkata", "West Bengal"), ("Chennai", "Tamil Nadu"),
    ("Bengaluru", "Karnataka"), ("Hyderabad", "Telangana"), ("Ahmedabad", "Gujarat"), ("Pune", "Maharashtra"),
    ("Jaipur", "Rajasthan"), ("Lucknow", "Uttar Pradesh"), ("Kanpur", "Uttar Pradesh"), ("Varanasi", "Uttar Pradesh"),
    ("Patna", "Bihar"), ("Gaya", "Bihar"), ("Muzaffarpur", "Bihar"), ("Hajipur", "Bihar"),
    ("Bhopal", "Madhya Pradesh"), ("Indore", "Madhya Pradesh"), ("Chandigarh", "Chandigarh"), ("Amritsar", "Punjab"),
    ("Ludhiana", "Punjab"), ("Guwahati", "Assam"), ("Bhubaneswar", "Odisha"), ("Visakhapatnam", "Andhra Pradesh"),
    ("Kochi", "Kerala"), ("Thiruvananthapuram", "Kerala"), ("Nagpur", "Maharashtra"), ("Raipur", "Chhattisgarh"),
    ("Ranchi", "Jharkhand"), ("Dehradun", "Uttarakhand"),
]
BIHAR = ["Patna", "Gaya", "Muzaffarpur", "Hajipur"]

WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", "precipitation", "surface_pressure"]

DIWALI = pd.to_datetime([
    "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08", "2027-10-29",
])

# Monitoring and retraining policy
RETRAIN_WEEKDAY = 6            # Sunday (Monday = 0)
DEGRADE_FACTOR = 1.25          # retrain early if 7-day live MAE > 1.25 x the champion's holdout MAE
PROMOTE_MAX_WORSE = 0.03       # a challenger may be at most 3% worse than the champion's holdout MAE
HOLDOUT_DAYS = 60
PSI_ALERT = 0.25
KEEP_MODELS = 3


def slug(name: str) -> str:
    return name.lower().replace(" ", "-")
