# Bicing forecast

**How many bikes will a Barcelona Bicing station have in 30 or 60 minutes?**

The Bicing app shows what is available now. This project forecasts what comes next: the number of bikes
at each station, and the probability that it will be empty or full. It uses LightGBM on about
13 million station status records and includes a Streamlit app that replays past days, comparing each
forecast with what really happened.

![Replay app](docs/app.png)

## Results

Tested on 19-31 October 2026, dates the models never trained on. MAE is the mean absolute error in
bikes (lower is better).

| Forecast | Model | "Same as now" | Historical average | Model vs "same as now" |
|---|---|---|---|---|
| 30 minutes | **1.37** | 1.45 | 4.00 | 5% lower error |
| 60 minutes | **1.84** | 2.06 | 3.99 | 11% lower error |

- **"Same as now"** assumes the bike count will not change.
- **Historical average** is the station's training average for that weekday and hour.

The gain is largest in the morning rush, for the time being predicted:

| Error lower than "same as now" | 07:00 | 08:00 |
|---|---|---|
| 30 minutes | 17% | 18% |
| 60 minutes | 25% | 32% |

The model beats "same as now" at 80% of stations (30 minutes) and 91% (60 minutes). At night, when
little changes, it does not: around 04:00 its error is 7-9% higher.

![60-minute error by hour](docs/test_mae_by_hour_60.png)

### Empty and full warnings

Average precision for stations that are **not yet** empty (or full). Higher is better.

| Event | Model | Historical rate | "Same as now" |
|---|---|---|---|
| Empty in 30 min | **0.365** | 0.205 | 0.062 |
| Empty in 60 min | **0.369** | 0.243 | 0.073 |
| Full in 30 min | **0.199** | 0.062 | 0.010 |
| Full in 60 min | **0.199** | 0.082 | 0.013 |

"Historical rate" is how often it happened in training at that station, weekday and hour. "Same as now"
is how often it followed, in training, from the station's current state.

The probabilities are well calibrated over most of their range: at 30 minutes, cases rated about 69%
likely to be empty were empty 73% of the time. These are useful risk estimates, not reliable alarms.

## What the data shows

From [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) (July, September and October):

- On working days, average occupancy falls from about 35% at 05:00 to 27% at 08:00 and 22% at 19:00.
- About 20% of stations are empty on Tuesday and Wednesday around 09:00 and 18:00-19:00.
- Stations differ greatly: the worst are empty 36-47% of the time, or full 13-26%.
- Rainy working-day hours show less activity around 07:00 and late in the evening, but little
  difference in the afternoon. Rainy samples are few.
- Holidays look like weekends, with no commuting peak (only 3 holidays observed).

## Reproduce it

Requirements: [uv](https://docs.astral.sh/uv/). On macOS, LightGBM also needs `brew install libomp`.

**1. Get the data.** From Open Data BCN, download these files, extract them and place the CSVs as shown:

| Dataset | Months (2026) | Folder |
|---|---|---|
| [Station status](https://opendata-ajuntament.barcelona.cat/data/en/dataset/estat-estacions-bicing) | July, September, October | `data/raw/status/` |
| [Station information](https://opendata-ajuntament.barcelona.cat/data/en/dataset/informacio-estacions-bicing) | October | `data/raw/information/` |

`scripts/download_data.py` is meant to automate this, but it has not been verified against the live
portal. With `--offline` it only extracts `.7z` files already in those folders (needs 7-Zip or `bsdtar`).

**2. Run the pipeline** from the project folder:

```bash
uv sync
uv run python -m unittest discover tests
uv run python -m bicing.data                       # clean to a 15-minute table
uv run python scripts/download_weather.py
uv run python -m bicing.model --test               # train and evaluate, 30 minutes
uv run python -m bicing.model --horizon 60 --test  # train and evaluate, 60 minutes
uv run streamlit run app/streamlit_app.py
```

Training takes several minutes per horizon. Reports are written to `data/reports/` and models to
`data/models/`. A forecast can also be printed from the terminal:

```bash
uv run python -m bicing.tools "pl del mar" "2026-10-20 08:00" 60
```

## Method

**Cleaning** (`src/bicing/data.py`)
- One row per station every 15 minutes, in UTC.
- Each mark takes the latest snapshot at or before it (compared by whole minute), at most 10 minutes old.
- Out-of-service stations and reports over 30 minutes old count as missing. No interpolation.

**Features** (`src/bicing/features.py`)
- Station, bikes now and 15, 30 and 60 minutes earlier, free docks now, capacity.
- Local hour, weekday and holiday flag of the predicted moment.
- Latest hourly temperature and rain available at forecast time.

**Models** (`src/bicing/model.py`), one set per horizon
- Bikes: LightGBM predicts the *change* from now, minimising absolute error. The result is kept between
  zero and the station's size.
- Empty (0 bikes) and full (0 free docks): two LightGBM classifiers.

**Evaluation**, split by date and never at random

| Set | Dates (2026) | Use |
|---|---|---|
| Training | 1 July - 30 September (no August) | Fit models and baselines |
| Validation | 6-18 October | Decide when training stops |
| Test | 19-31 October | Final scores |

Tests in `tests/` check, among other things, that features never use later information.

## Project layout

```
app/streamlit_app.py     replay app
notebooks/01_eda.ipynb   exploratory analysis
scripts/                 data download, inspection and weather
src/bicing/data.py       cleaning
src/bicing/features.py   features and holidays
src/bicing/model.py      split, baselines, training, evaluation
src/bicing/tools.py      forecast_station and riskiest_stations
tests/                   unit tests
```

## Limitations

- **Not live.** The app replays past dates. Live use would need the current station feed, recent history
  and current weather, none of which is built or tested.
- **Little data.** Three months of summer and autumn, with August missing and parts of late September and
  early October absent. Nothing is known about winter or spring.
- **Short test.** 13 days in one October. The 60-minute forecast was added after the 30-minute test results
  had been seen; its settings were not tuned on the test set.
- **Modest average gain.** Most stations change little in half an hour, and the model is worse than
  "same as now" in the small hours.
- **"Full" is hard to predict.** It is rare, and very high probabilities have too few cases to verify.
- **Weather** is historical data for a single point in the city. A live system would only have forecasts.
- **Rebalancing** by the operator moves bikes in ways the model cannot see coming.
- **Station details** come from October only. Stations without them are excluded, and the model relies
  heavily on station identity, so it should not be trusted for new or moved stations.

## Data and credits

- Station data: [Open Data BCN](https://opendata-ajuntament.barcelona.cat/), Ajuntament de Barcelona, CC BY 4.0.
- Weather: [Open-Meteo.com](https://open-meteo.com/), CC BY 4.0.
- Holidays: [Barcelona city calendar](https://ajuntament.barcelona.cat/calendarifestius/en).
- `tests/fixtures/status_sample.tsv` is a small excerpt of the station status data.

Independent project, not affiliated with Bicing or the Ajuntament de Barcelona.