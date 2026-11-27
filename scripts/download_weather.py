"""Download hourly Barcelona weather from Open-Meteo for the period of the clean dataset.

Weather data by Open-Meteo.com (CC BY 4.0), no API key needed for non-commercial use.
"""

import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "processed" / "availability_15min.parquet"
OUTPUT = ROOT / "data" / "processed" / "weather_hourly.parquet"
API = "https://archive-api.open-meteo.com/v1/archive"


def to_table(hourly: dict) -> pd.DataFrame:
    """Columns: time (UTC), temperature_c, precipitation_mm (total of the hour BEFORE time)."""
    return pd.DataFrame({
        "time": pd.to_datetime(hourly["time"], unit="s", utc=True),
        "temperature_c": hourly["temperature_2m"],
        "precipitation_mm": hourly["precipitation"],
    })


def main() -> None:
    if not DATASET.exists():
        sys.exit("ERROR: run `uv run python -m bicing.data` first")
    times = pd.read_parquet(DATASET, columns=["time"]).time
    params = {
        "latitude": 41.39,  # central Barcelona; one point is enough for a city this size
        "longitude": 2.17,
        "start_date": times.min().date().isoformat(),
        # One extra day, because each rain value describes the preceding hour.
        "end_date": (times.max() + pd.Timedelta(days=1)).date().isoformat(),
        "hourly": "temperature_2m,precipitation",
        "timeformat": "unixtime",
    }
    response = requests.get(API, params=params, timeout=60)
    response.raise_for_status()
    weather = to_table(response.json()["hourly"])
    weather.to_parquet(OUTPUT, index=False)
    print(f"saved {OUTPUT}: {len(weather):,} hours, {weather.time.min()} to {weather.time.max()}")
    print(f"missing values: {weather[['temperature_c', 'precipitation_mm']].isna().sum().to_dict()}")
    print(f"hours with rain (>= 0.1 mm): {(weather.precipitation_mm >= 0.1).sum()}")


if __name__ == "__main__":
    main()
