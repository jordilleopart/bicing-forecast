# bicing-forecast

30-minute-ahead Bicing availability forecasting for Barcelona. Work in progress (Phase 3).

## Setup

```bash
uv sync
uv run python scripts/download_data.py            # latest 3 published months
uv run python scripts/inspect_data.py data/raw/status
uv run python -m bicing.data                      # clean data to data/processed/
uv run python scripts/download_weather.py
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
