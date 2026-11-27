"""Forecast tools in replay mode: predict from a past moment and compare with what happened.

Every number comes from the cleaned data or the trained models.

Try it:  uv run python -m bicing.tools "pl del mar" "2026-10-20 08:00" [30|60]
"""

import json
import sys
import unicodedata
from functools import cached_property

import pandas as pd

from bicing.features import FEATURES, HORIZONS, STEP, TZ, build_features
from bicing.model import PROCESSED, SPLITS, load_models, predict_bikes

# Replay only dates the models never saw.
FIRST_DAY, LAST_DAY = SPLITS["test"]


def normalise(text: str) -> str:
    """Lower case without accents or punctuation, so 'pl del mar' matches 'PL. DEL MAR'."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join("".join(c if c.isalnum() else " " for c in plain.lower()).split())


def parse_moment(at: str) -> pd.Timestamp:
    """Barcelona local time -> UTC, rounded down to the 15-minute grid."""
    local = pd.Timestamp(at)
    if local.tzinfo is None:
        # On the night clocks go back, a repeated time means its first occurrence.
        local = local.tz_localize(TZ, ambiguous=True)
    if not FIRST_DAY <= str(local.tz_convert(TZ).date()) <= LAST_DAY:
        raise ValueError(f"Choose a moment between {FIRST_DAY} and {LAST_DAY}")
    return local.tz_convert("UTC").floor(STEP)


def local_text(moment: pd.Timestamp) -> str:
    return moment.tz_convert(TZ).strftime("%Y-%m-%d %H:%M")


class Forecaster:
    def __init__(self, table: pd.DataFrame, weather: pd.DataFrame, models: dict | None = None):
        """`models` maps horizon -> models; by default they are loaded from disk when needed."""
        self.table, self.weather = table, weather
        self._models = models if models is not None else {}
        self._features = {}

    @classmethod
    def from_disk(cls) -> "Forecaster":
        columns = ["station_id", "time", "num_bikes_available", "num_docks_available",
                   "capacity", "name", "lat", "lon"]
        # Start a day early so the first replay moments have their lags.
        start = pd.Timestamp(FIRST_DAY, tz=TZ) - pd.Timedelta(days=1)
        table = pd.read_parquet(PROCESSED / "availability_15min.parquet", columns=columns,
                                filters=[("time", ">=", start.tz_convert("UTC"))])
        return cls(table, pd.read_parquet(PROCESSED / "weather_hourly.parquet"))

    @cached_property
    def stations(self) -> pd.DataFrame:
        info = self.table.drop_duplicates("station_id", keep="last")
        info = info[["station_id", "name", "lat", "lon", "capacity"]].dropna(subset=["capacity"])
        return info.assign(name=info["name"].astype(str)).set_index("station_id")

    def snapshot(self, at: str, minutes_ahead: int = 30) -> pd.DataFrame:
        """One row per station with data at `at`: current state, forecast and actual outcome."""
        moment = parse_moment(at)
        features = self._features_for(minutes_ahead)
        rows = features[features.time == moment]
        if rows.empty:
            raise ValueError(f"No station data at {local_text(moment)}")
        result = self._predict(rows, minutes_ahead)
        return result.join(self.stations[["name", "lat", "lon", "capacity"]], on="station_id")

    def station_day(self, station_id: int, day: str, minutes_ahead: int = 30) -> pd.DataFrame:
        """Every forecast made for one station during one local day, in time order."""
        parse_moment(f"{day} 12:00")  # same date limits as the other tools
        features = self._features_for(minutes_ahead)
        rows = features[features.station_id == station_id]
        rows = rows[rows.time.dt.tz_convert(TZ).dt.strftime("%Y-%m-%d") == day]
        if rows.empty:
            raise ValueError(f"Station {station_id} has no data on {day}")
        return self._predict(rows, minutes_ahead).sort_values("time")

    def _features_for(self, minutes_ahead: int) -> pd.DataFrame:
        if minutes_ahead not in HORIZONS:
            raise ValueError(f"minutes_ahead must be one of {sorted(HORIZONS)}")
        if minutes_ahead not in self._features:
            self._features[minutes_ahead] = build_features(self.table, self.weather, minutes_ahead)
        return self._features[minutes_ahead]

    def _predict(self, rows: pd.DataFrame, minutes_ahead: int) -> pd.DataFrame:
        if minutes_ahead not in self._models:
            self._models[minutes_ahead] = load_models(minutes_ahead)
        models = self._models[minutes_ahead]
        return pd.DataFrame({
            "station_id": rows.station_id,
            "time": rows.time,
            "target_time": rows.target_time,
            "bikes_now": rows.bikes_now,
            "docks_now": rows.docks_now,
            "predicted_bikes": predict_bikes(models["bikes"], rows),
            "probability_empty": models["empty"].predict(rows[FEATURES]),
            "probability_full": models["full"].predict(rows[FEATURES]),
            "actual_bikes": rows.target,
            "actual_docks": rows.target_docks,
        })

    def find_station(self, name: str) -> int:
        """Station id from a number or part of the name; raises if unknown or ambiguous."""
        query = normalise(str(name))
        if query.isdigit() and int(query) in self.stations.index:
            return int(query)
        names = self.stations["name"].map(normalise)
        # Match whole words, so "mar" does not match "marina".
        matches = names[names.map(lambda text: bool(query) and f" {query} " in f" {text} ")]
        exact = matches[matches == query]
        if len(exact) == 1:
            matches = exact
        if len(matches) == 0:
            raise ValueError(f"No station matches '{name}'")
        if len(matches) > 1:
            options = [f"{i}: {self.stations.at[i, 'name']}" for i in matches.index[:8]]
            raise ValueError(f"{len(matches)} stations match '{name}'. Use a number, e.g. {options}")
        return int(matches.index[0])


def _number(value, digits: int = 1):
    return None if pd.isna(value) else round(float(value), digits)


def _describe(row) -> dict:
    return {
        "station_id": int(row.station_id),
        "name": row["name"],
        "capacity": int(row.capacity),
        "bikes_now": int(row.bikes_now),
        "predicted_bikes": _number(row.predicted_bikes),
        "probability_empty": _number(row.probability_empty, 3),
        "probability_full": _number(row.probability_full, 3),
        "actual_bikes": _number(row.actual_bikes, 0),
    }


def forecast_station(forecaster: Forecaster, name: str, at: str, minutes_ahead: int = 30) -> dict:
    """Forecast for one station, made at the local time `at`."""
    station = forecaster.find_station(name)
    snapshot = forecaster.snapshot(at, minutes_ahead)
    rows = snapshot[snapshot.station_id == station]
    if rows.empty:
        raise ValueError(f"Station {station} has no data at that moment")
    row = rows.iloc[0]
    return {"forecast_made_at": local_text(row.time), "forecast_for": local_text(row.target_time),
            **_describe(row)}


def riskiest_stations(forecaster: Forecaster, at: str, minutes_ahead: int = 30,
                      kind: str = "empty", top: int = 10) -> dict:
    """Stations most likely to BECOME empty or full (those already there are left out)."""
    if kind not in ("empty", "full"):
        raise ValueError("kind must be 'empty' or 'full'")
    snapshot = forecaster.snapshot(at, minutes_ahead)
    now = "bikes_now" if kind == "empty" else "docks_now"
    ranked = snapshot[snapshot[now] > 0].nlargest(top, f"probability_{kind}")
    actual = "actual_bikes" if kind == "empty" else "actual_docks"
    stations = [
        _describe(row) | {f"became_{kind}": None if pd.isna(row[actual]) else bool(row[actual] == 0)}
        for _, row in ranked.iterrows()
    ]
    return {"forecast_made_at": local_text(snapshot.time.iloc[0]),
            "forecast_for": local_text(snapshot.target_time.iloc[0]),
            "kind": kind, "stations": stations}


def main() -> None:
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    name, at = sys.argv[1:3]
    try:
        minutes = int(sys.argv[3]) if len(sys.argv) == 4 else 30
        forecaster = Forecaster.from_disk()
        results = [forecast_station(forecaster, name, at, minutes),
                   riskiest_stations(forecaster, at, minutes, top=5)]
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"ERROR: {exc}")
    for result in results:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
