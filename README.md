# bicing-forecast

30-minute-ahead Bicing availability forecasting for Barcelona. Work in progress (Phase 6).

## Setup

```bash
uv sync
uv run python scripts/download_data.py            # latest 3 published months
uv run python scripts/inspect_data.py data/raw/status
uv run python -m bicing.data                      # clean data to data/processed/
uv run python scripts/download_weather.py
uv run python -m bicing.model                     # train and score on validation
uv run python -m bicing.model --test              # final scores on the test set
uv run python -m bicing.model --horizon 60        # same, 60 minutes ahead
uv run python -m bicing.tools "pl del mar" "2026-10-20 08:00"
uv run python -m unittest discover tests
uv run python -m bicing.data                      # clean -> data/processed/status_15min.parquet
```

Extracting the `.7z` archives needs `7z`/`7zz` or `bsdtar` (the default `tar` on macOS).

If the automatic download fails, download the monthly `.7z` files in a browser, put them in
`data/raw/status/` (station information archives in `data/raw/information/`) and run
`uv run python scripts/download_data.py --offline`.

Exploratory analysis: open `notebooks/01_eda.ipynb` and select the `.venv` kernel.

## Data

[Open Data BCN](https://opendata-ajuntament.barcelona.cat/data/en/dataset/estat-estacions-bicing),
Ajuntament de Barcelona, CC BY 4.0. Weather data by [Open-Meteo.com](https://open-meteo.com/), CC BY 4.0.
Holidays: [Barcelona city calendar](https://ajuntament.barcelona.cat/calendarifestius/en). `tests/fixtures/status_sample.tsv` is a small excerpt of it.

## Cleaning rules

- Duplicate (station, snapshot) rows are removed.
- Counts are blanked when the station is not in service, not renting or returning, or its report is over 30 minutes old.
- Each 15-minute mark (UTC) takes the latest snapshot at most 10 minutes old, allowing one published up to 60 s after the mark.
- Gaps are not interpolated.
- Station name, position and capacity are the latest known values; capacity 0 is treated as unknown.

## Cleaning rules (`src/bicing/data.py`)

- Regular 15-minute grid in UTC, one row per station and mark.
- Each mark takes the latest snapshot at or before it (compared by whole minute), at most 10 minutes old.
- Out-of-service, not renting or returning, and reports over 30 minutes old become missing.
- No interpolation: gaps stay empty.
- Station name, location and capacity are the latest values in the information files.

## Features and evaluation

- Target: bikes available 30 or 60 minutes ahead (one set of models for each).
- Features: station, free docks now, bikes now and 15/30/60 minutes earlier, local hour, weekday and holiday flag of the
  predicted moment, latest hourly temperature and rain, capacity.
- Split by date: train July and September, validate 6-18 October, test 19-31 October.
- Baselines: "same as now", and the training average per station, weekday and hour (holidays count as Sundays).
- Models (LightGBM): the change in bikes until the target time (L1 loss), and two classifiers for the
  probability of being empty (0 bikes) or full (0 free docks).
- Validation also decides when training stops, so only the test scores are fully independent.
- On macOS, LightGBM needs OpenMP: `brew install libomp`.
- Limitation: training uses historical weather; live forecasts would need a current weather source.

## Forecast tools (`src/bicing/tools.py`)

Replay mode: forecasts for a past moment in the test period (19-31 October), shown next to what
really happened. `forecast_station` covers one station, `riskiest_stations` ranks the stations most
likely to become empty or full. There is no live data and no chat interface.
