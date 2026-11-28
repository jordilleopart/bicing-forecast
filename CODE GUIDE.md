# Code guide

What every file does, what it imports, what goes in and what comes out.

## How the pieces connect

```
Monthly .7z archives (Open Data BCN)
        | scripts/download_data.py   (or manual download)
        v
data/raw/status/*.csv  +  data/raw/information/*.csv
        |                         (scripts/inspect_data.py reports on the status files)
        | src/bicing/data.py
        v
data/processed/availability_15min.parquet ----> scripts/download_weather.py
        |                                              |
        |                                              v
        |                          data/processed/weather_hourly.parquet
        +------------------+---------------------------+
                           | src/bicing/features.py
                           v
                  features + targets (in memory)
                           | src/bicing/model.py
                           v
            data/models/*.txt   data/reports/*
                           | src/bicing/tools.py
                           v
                  app/streamlit_app.py
```

`notebooks/01_eda.ipynb` reads the two parquet files. `scripts/experiments.py` reads them to test new
features. Nothing under `data/` is committed to git.

## Terms used below

| Term | Meaning |
|---|---|
| Snapshot | One reading of all stations, about every 5 minutes |
| Slot or mark | A point on the 15-minute grid, such as 08:15 |
| `time` | The moment a forecast is made, in UTC |
| `target_time` | The moment being predicted: `time` + 30 or 60 minutes |
| Horizon | Minutes ahead: 30 or 60 |
| Lag | A value from an earlier moment |
| DataFrame | A pandas table |
| Parquet | A compact table file that keeps column types |

---

## `src/bicing/__init__.py`

Contains only a description. Its presence makes `bicing` a Python package, so other files can write
`from bicing.features import ...`.

---

## `src/bicing/data.py`: cleaning

**Run:** `uv run python -m bicing.data`

### Imports

| Import | Used for |
|---|---|
| `sys` | Exit with an error message |
| `pathlib.Path` | File and folder paths |
| `numpy as np` | Time ranges, conditional labels, missing values |
| `pandas as pd` | Reading, transforming and saving tables |

### Inputs

- `data/raw/status/**/*.csv`, using the columns `station_id`, `num_bikes_available`,
  `num_bikes_available_types.mechanical`, `num_bikes_available_types.ebike`, `num_docks_available`,
  `last_reported`, `last_updated`, `status`, `is_renting`, `is_returning`.
  Times are Unix seconds.
- `data/raw/information/**/*.csv`, using `station_id`, `name`, `lat`, `lon`, `capacity`, `last_updated`.

### Output

`data/processed/availability_15min.parquet`, one row per station and 15-minute mark:

| Column | Content |
|---|---|
| `station_id` | Station number |
| `time` | The mark, UTC |
| `num_bikes_available` | Total bikes, empty if unknown |
| `mechanical`, `ebike` | Bikes by type |
| `num_docks_available` | Free docks |
| `missing_reason` | `ok`, `no_snapshot`, `out_of_service` or `stale` |
| `name`, `lat`, `lon`, `capacity` | Latest station information |

It also prints a summary: row count, period, share of usable rows, states by month, stations without
information, and rows with more bikes than capacity.

### Constants

`SLOT` = 900 s (grid step), `MAX_AGE` = 600 s (oldest snapshot accepted for a mark),
`STALE_AFTER` = 1800 s (oldest station report trusted).

### Functions

| Function | Takes | Returns | What it does |
|---|---|---|---|
| `read_csv` | path, columns | DataFrame, or chunks | Detects tab or comma and reads only the columns needed |
| `to_slots` | raw status table | one row per station and mark | Rounds snapshot time down to the minute, assigns the next mark, drops snapshots over 10 min old, keeps the latest, blanks invalid values |
| `regular_grid` | rows from all months | complete grid | Creates every station and mark combination; holes stay empty |
| `station_table` | information file paths | one row per station | Reads in chunks of 500,000, keeps the newest record, trims names, treats capacity 0 as unknown |
| `build` | status and information paths | final table | Processes each month, builds the grid, joins station information |
| `summarize` | final table | nothing | Prints the quality summary |
| `main` | nothing | nothing | Finds files, builds, saves, summarises |

**Why invalid snapshots are blanked after being chosen:** if they were removed first, an older valid
reading would stand in for a station that had gone out of service.

---

## `src/bicing/features.py`: model inputs

Not run directly; imported by the model, tools, notebook and scripts.

### Imports

| Import | Used for |
|---|---|
| `datetime.date` | Holiday dates |
| `pandas as pd` | Table operations |

### Constants

| Name | Value |
|---|---|
| `HOLIDAYS` | The 14 Barcelona holidays of 2026 |
| `TZ` | `Europe/Madrid` |
| `STEP` | 15 minutes |
| `HORIZONS` | `{30: 2, 60: 4}`: minutes to grid rows |
| `LAGS` | 1, 2 and 4 rows back (15, 30, 60 minutes) |
| `FEATURES` | The 13 columns the models use, in order |

### Functions

**`check_regular_grid(table)`** raises `ValueError` unless each station's rows are exactly 15 minutes
apart. Everything below relies on this, because "2 rows back" must mean "30 minutes ago".

**`build_features(table, weather, horizon=30)`**

- **Inputs:** the cleaned table (needs `station_id`, `time`, `num_bikes_available`,
  `num_docks_available`, `capacity`), the weather table and the horizon.
- **Output:** one row per station and moment with a known bike count and capacity.
- **Errors:** unknown horizon, irregular grid, or a year without listed holidays.

| Output column | How it is made | Model input? |
|---|---|---|
| `station_id` | Copied | Yes, as a category |
| `time`, `target_time` | Forecast moment and predicted moment | No |
| `bikes_now`, `docks_now` | Current counts | Yes |
| `bikes_lag_15`, `_30`, `_60` | Earlier counts of the same station | Yes |
| `hour` | Local hour of the target, 08:15 = 8.25 | Yes |
| `weekday` | Of the target, Monday = 0 | Yes |
| `is_holiday` | 1 if the target date is a holiday | Yes |
| `temperature_c`, `rain_mm` | Hourly value at `time` rounded down to the hour | Yes |
| `capacity` | Station size | Yes |
| `target` | Bikes at the target time | Answer to learn |
| `target_docks` | Free docks at the target time | Answer for "full" |

---

## `src/bicing/model.py`: training and evaluation

**Run:** `uv run python -m bicing.model [--horizon 30|60] [--test]`

### Imports

| Import | Used for |
|---|---|
| `argparse` | Command options |
| `sys`, `pathlib.Path` | Errors and paths |
| `lightgbm as lgb` | Training and prediction |
| `matplotlib` | Error-by-hour chart |
| `pandas as pd` | Tables and metrics |
| `sklearn.metrics` | `brier_score_loss`, `average_precision_score` |
| `bicing.features` | `FEATURES`, `HORIZONS`, `TZ`, `build_features` |

### Inputs

Both parquet files in `data/processed/`.

### Outputs

`<s>` is empty for 30 minutes and `_60` for 60.

| File | Content |
|---|---|
| `data/models/bikes<s>.txt`, `empty<s>.txt`, `full<s>.txt` | Saved models |
| `data/reports/<split>_mae_by_hour<s>.csv` and `.png` | Error by hour for each method |
| `data/reports/<split>_mae_by_station<s>.csv` | Error by station |
| Terminal | Row counts, trees used, feature importance, scores, calibration |

### Constants

- `PARAMS`: learning rate 0.05, 63 leaves, 200 rows minimum per leaf, 90% of features and 80% of rows
  per tree, seed 42.
- `EVENTS`: for `empty` and `full`, which column says whether it happened and which gives the current state.
- `SPLITS`: train 1 July to 30 September, validation 6-18 October, test 19-31 October.

### Data splitting and baselines

| Name | Takes | Returns |
|---|---|---|
| `split_by_time` | feature table | Dictionary of three tables, by local target date; rows without a target are dropped |
| `persistence` | table | `bikes_now` ("same as now") |
| `_calendar_keys` | table | Station, day (holiday = Sunday) and whole hour |
| `HistoricalAverage.fit` | training rows | Itself, holding average tables |
| `HistoricalAverage.predict` | table | Station-day-hour average, falling back to station-hour, station, overall |
| `mae_report` | table, predictions | Mean absolute error overall and by hour |

### Training and prediction

| Function | Takes | Returns |
|---|---|---|
| `suffix` | horizon | File name ending |
| `load_features` | horizon | Feature table read from disk |
| `fit_booster` | train, validation, answer function, loss | One model, stopped after 50 rounds without improvement (3000 maximum) |
| `train_models` | train, validation | `bikes` (predicts the change), `empty` and `full` (probabilities) |
| `predict_bikes` | model, table | Current count + change, limited to between 0 and the larger of capacity and current count |
| `save_models` | models, horizon | Writes the three files |
| `load_models` | horizon | Reads them; raises `FileNotFoundError` if missing |

### Evaluation

- **`evaluate_bikes`** compares the model with both baselines: overall, by hour, share of stations won,
  10 worst stations. Saves the CSV files.
- **`plot_hours`** saves the model against "same as now" chart.
- **`evaluate_events`** scores probabilities with Brier score (lower is better) and average precision
  (higher is better), overall and for stations not yet empty or full, then prints calibration. Its
  "same as now" baseline is how often the event followed in training from the same current state.
- **`main`** loads, splits, trains, saves and evaluates. The test set is scored only with `--test`.

Every run retrains the models and overwrites the saved ones for that horizon.

---

## `src/bicing/tools.py`: forecasts on request

**Run:** `uv run python -m bicing.tools "pl del mar" "2026-10-20 08:00" [30|60]`

### Imports

| Import | Used for |
|---|---|
| `json` | Printing results |
| `sys` | Command arguments and errors |
| `unicodedata` | Removing accents for name search |
| `functools.cached_property` | Computing the station list once |
| `pandas as pd` | Tables and times |
| `bicing.features` | `FEATURES`, `HORIZONS`, `STEP`, `TZ`, `build_features` |
| `bicing.model` | `PROCESSED`, `SPLITS`, `load_models`, `predict_bikes` |

### Inputs and outputs

- **Inputs:** both parquet files, the saved models, a station name or number, and a local date and time
  within the test period.
- **Outputs:** Python dictionaries (printed as JSON) or DataFrames. Nothing is saved.

### Helpers

| Function | Example |
|---|---|
| `normalise` | `"PL. DEL MAR"` becomes `"pl del mar"` |
| `parse_moment` | `"2026-10-20 07:14"` local becomes 05:00 UTC; other dates raise an error |
| `local_text` | UTC time to readable Barcelona time |
| `_number` | Rounds, or returns `None` if missing |
| `_describe` | One forecast row to a dictionary |

### Class `Forecaster`

Holds the data and models, and remembers what it has already computed.

| Method | Returns |
|---|---|
| `__init__(table, weather, models=None)` | A forecaster; tests pass fake models here |
| `from_disk()` | A forecaster with data from one day before the test period |
| `stations` | Name, location and capacity by station number |
| `snapshot(at, minutes_ahead)` | Forecast for all stations at one moment |
| `station_day(station_id, day, minutes_ahead)` | All forecasts for one station on one day |
| `_features_for(minutes_ahead)` | Features, built once per horizon |
| `_predict(rows, minutes_ahead)` | `predicted_bikes`, `probability_empty`, `probability_full`, `actual_bikes`, `actual_docks` and current values |
| `find_station(name)` | Station number; errors if no match or several |

### Main functions

**`forecast_station(forecaster, name, at, minutes_ahead=30)`** returns `forecast_made_at`,
`forecast_for`, `station_id`, `name`, `capacity`, `bikes_now`, `predicted_bikes`,
`probability_empty`, `probability_full`, `actual_bikes`.

**`riskiest_stations(forecaster, at, minutes_ahead=30, kind="empty", top=10)`** returns the two times,
`kind` and a list of stations ranked by probability, each with `became_empty` or `became_full`.
Stations already in that state are left out.

**`main`** prints one station forecast and the five stations most at risk of becoming empty.

---

## `app/streamlit_app.py`: the app

**Run:** `uv run streamlit run app/streamlit_app.py`

### Imports

| Import | Used for |
|---|---|
| `pandas as pd` | Tables for the map and chart |
| `pydeck as pdk` | The map |
| `streamlit as st` | The web page and controls |
| `bicing.features.TZ` | Local time in the chart |
| `bicing.tools` | Dates, `Forecaster`, `local_text`, `riskiest_stations` |

- **Inputs:** sidebar choices (date, time, 30 or 60 minutes, map colouring, station), plus everything
  `Forecaster` reads.
- **Outputs:** a web page. Nothing is saved.

| Function | What it does |
|---|---|
| `load_forecaster` | Loads data once and reuses it (`st.cache_resource`) |
| `bike_colour` | Red below 1.5 predicted bikes, amber below 5.5, otherwise blue |
| `shade` | Light to dark blue for a probability |
| `station_map` | One dot per station, a ring around the selected one, details on hover |
| `risk_table` | Table of the 10 stations most at risk and what happened |
| `main` | Draws the sidebar, map, station figures, day chart and risk tables |

Streamlit reruns the whole file each time you change a control.

---

## `scripts/download_data.py`

**Run:** `uv run python scripts/download_data.py [--months 2026-09 2026-10] [--latest 3] [--offline]`

Not verified against the live portal.

- **Imports:** `argparse` (options), `re` (month in file names), `shutil` and `subprocess` (find and run
  an extractor), `sys`, `Path`, `requests` (web requests).
- **Inputs:** the portal's catalogue and archives, or `.7z` files already in `data/raw/`.
- **Outputs:** archives in `data/raw/status/` and `data/raw/information/`, each extracted to a folder.

| Function | What it does |
|---|---|
| `monthly_resources` | Maps `YYYY-MM` to the catalogue entry |
| `list_resources` | Asks the portal which files exist |
| `is_7z` | Checks the file really is a 7z archive |
| `download` | Downloads to a temporary file, validates, renames; skips existing files |
| `extractor_command` | Picks 7-Zip or `bsdtar` |
| `extract` | Unpacks once, safely if interrupted |
| `fetch` | Chooses months and downloads both datasets |
| `main` | Handles options and errors |

---

## `scripts/inspect_data.py`

**Run:** `uv run python scripts/inspect_data.py data/raw/status`

- **Imports:** `csv` (detect separator), `sys`, `Path`, `pandas`.
- **Inputs:** status files or folders (`.csv`, `.tsv`, `.txt`).
- **Output:** printed column list and quality report. Changes nothing.

| Function | What it does |
|---|---|
| `find_files` | Expands folders into files |
| `read_status` | Reads all columns |
| `quality_report` | Counts gaps, duplicates, stale rows, coverage, empty and full rows, states |
| `main` | Prints a report per file |

---

## `scripts/download_weather.py`

**Run:** `uv run python scripts/download_weather.py`

- **Imports:** `sys`, `Path`, `pandas`, `requests`.
- **Input:** the cleaned table (only to find the dates) and the Open-Meteo archive for latitude 41.39,
  longitude 2.17.
- **Output:** `data/processed/weather_hourly.parquet` with `time` (UTC), `temperature_c` and
  `precipitation_mm` (rain during the hour before `time`).
- **Functions:** `to_table` converts the reply; `main` requests, saves and prints a summary.

---

## `scripts/experiments.py`

**Run:** `uv run python scripts/experiments.py [--horizon 30|60]` (default 60)

- **Imports:** `argparse`, `lightgbm`, `numpy` (distances, conditions), `pandas`, and from the package
  `FEATURES`, `HORIZONS`, `PARAMS`, `PROCESSED`, `REPORT_DIR`, `load_features`, `split_by_time`.
- **Inputs:** both parquet files.
- **Output:** `data/reports/experiments_<horizon>.csv`. Saved models are untouched; test rows are not
  used for training or scoring.

| Function | New columns or result |
|---|---|
| `history_features` | `change_yesterday`, `change_last_week`: change over the same window earlier |
| `nearby_features` | `nearby_bikes`, `nearby_change_30` from the 5 closest stations |
| `typical_change` | Usual training change per station, day type and time; a training row excludes itself |
| `run` | Trains one variant (learning rate 0.1); returns validation predictions and tree count |
| `main` | Runs six variants and tabulates error overall and 07:00-09:59 |

---

## `notebooks/01_eda.ipynb`: exploration

- **Imports:** `Path`, `matplotlib` (plots, colour map, percent axis), `numpy`, `pandas`, `HOLIDAYS`.
- **Inputs:** both parquet files (the rain plot is skipped without weather).
- **Outputs:** six PNG files in `data/figures/` and the plots in the notebook.

| Cell | Does |
|---|---|
| Setup | Paths, colours, plot style |
| Loading | Adds activity, local date and hour, day type, occupancy, empty and full |
| `by_hour` | Shared line-chart function |
| Plot 1 | Occupancy by hour |
| Plot 2 | Empty share by weekday and hour |
| Plots 3-4 | `top_stations`: most often empty and full |
| Plot 5 | Activity in rain against dry hours |
| Plot 6 | Activity by day type |
| Findings | Your written conclusions |

---

## Tests

**Run:** `uv run python -m unittest discover tests`

They use `unittest` (built in) with small made-up tables, so they need no downloaded data.

| File | Imports from the project | Checks |
|---|---|---|
| `test_phase1.py` | `monthly_resources`, `quality_report`, `read_status` | Month detection; report on the real sample; duplicates and gaps |
| `test_data.py` | `to_slots`, `regular_grid` | No later readings used; gaps stay empty; age limit; invalid and stale readings; full grid |
| `test_features.py` | `FEATURES`, `build_features`, `split_by_time`, `HistoricalAverage` | Lags and targets; stations not mixed; past weather only; local calendar; splits; baseline |
| `test_model.py` | `FEATURES`, `train_models`, `predict_bikes` | Predictions within limits; probabilities between 0 and 1 |
| `test_tools.py` | `Forecaster`, `forecast_station`, `riskiest_stations`, `parse_moment` | Results, station search, date limits, ranking |
| `test_experiments.py` | the three new feature functions | Correct windows and neighbours; no answer leakage |

`tests/fixtures/status_sample.tsv` is your 104-row example, used by `test_phase1.py`.

---

## Project files

| File | Content |
|---|---|
| `pyproject.toml` | Name, Python 3.11 or later, dependencies: `lightgbm`, `matplotlib`, `pandas`, `pyarrow` (parquet), `pydeck`, `requests`, `scikit-learn`, `streamlit`; for development `ipykernel`; build tool `uv_build` |
| `uv.lock` | Exact installed versions, written by uv |
| `.gitignore` | Excludes `data/`, `.env`, `.venv/`, caches |
| `README.md` | Public description, results, reproduction, limitations |
| `docs/` | Images used by the README, and this guide |