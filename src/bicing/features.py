"""Calendar information and feature engineering.

A row describes the moment a forecast is made (`time`). Everything measured comes from
that moment or earlier. Calendar features describe the moment being predicted
(`target_time`), which is known in advance.
"""

from datetime import date

import pandas as pd

# Barcelona city public holidays in 2026, including the two local ones.
# Source: https://ajuntament.barcelona.cat/calendarifestius/en
HOLIDAYS = frozenset(
    date(2026, month, day)
    for month, day in [(1, 1), (1, 6), (4, 3), (4, 6), (5, 1), (5, 25), (6, 24),
                       (8, 15), (9, 11), (9, 24), (10, 12), (12, 8), (12, 25), (12, 26)]
)
TZ = "Europe/Madrid"
STEP = pd.Timedelta(minutes=15)
HORIZONS = {30: 2, 60: 4}  # minutes ahead -> grid steps
LAGS = {"bikes_lag_15": 1, "bikes_lag_30": 2, "bikes_lag_60": 4}  # name -> grid steps back

FEATURES = [
    "station_id", "bikes_now", "docks_now", *LAGS, "hour", "weekday", "is_holiday",
    "temperature_c", "rain_mm", "capacity",
]


def check_regular_grid(table: pd.DataFrame) -> None:
    """Row shifts only mean time shifts if each station has consecutive 15-minute rows."""
    same_station = table.station_id.eq(table.station_id.shift())
    if not (table.time.diff()[same_station] == STEP).all():
        raise ValueError("Expected a regular 15-minute grid per station (see bicing.data)")


def build_features(table: pd.DataFrame, weather: pd.DataFrame, horizon: int = 30) -> pd.DataFrame:
    """Features and target for every station and moment with a current bike count.

    `horizon` is how many minutes ahead to predict. `target` is NaN where the later count is
    unknown, so the same function serves training and forecasting.
    """
    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {sorted(HORIZONS)} minutes")
    steps_ahead = HORIZONS[horizon]
    table = table.sort_values(["station_id", "time"], ignore_index=True)
    check_regular_grid(table)
    bikes = table.groupby("station_id").num_bikes_available

    out = table[["station_id", "time"]].copy()
    out["target_time"] = table.time + steps_ahead * STEP
    out["bikes_now"] = table.num_bikes_available.astype("float32")
    out["docks_now"] = table.num_docks_available.astype("float32")
    for name, steps in LAGS.items():
        out[name] = bikes.shift(steps).astype("float32")

    local = out.target_time.dt.tz_convert(TZ)
    # Only the first slots after New Year's Eve may fall outside the listed years.
    inside = out.time.dt.tz_convert(TZ).dt.year.isin({day.year for day in HOLIDAYS})
    if not inside.all():
        raise ValueError("Add the holidays of every year in the data to HOLIDAYS")
    out["hour"] = (local.dt.hour + local.dt.minute / 60).astype("float32")
    out["weekday"] = local.dt.day_of_week.astype("int8")  # Monday = 0
    out["is_holiday"] = local.dt.date.isin(HOLIDAYS).astype("int8")

    # Latest hourly value already published at `time`. Rain stamped H is the total of the hour
    # ending at H, so rounding down never looks into the future.
    hourly = weather.set_index("time")
    last_hour = out.time.dt.floor("h")
    out["temperature_c"] = last_hour.map(hourly.temperature_c).astype("float32")
    out["rain_mm"] = last_hour.map(hourly.precipitation_mm).astype("float32")

    out["capacity"] = table.capacity.astype("float32")
    out["target"] = bikes.shift(-steps_ahead).astype("float32")

    out["target_docks"] = table.groupby("station_id").num_docks_available.shift(-steps_ahead).astype("float32")

    # Stations without information (no capacity) are left out.
    keep = out.bikes_now.notna() & out.capacity.notna()
    return out[keep].reset_index(drop=True)
