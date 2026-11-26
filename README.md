# bicing-forecast

30-minute-ahead Bicing availability forecasting for Barcelona. Work in progress (Phase 1).

## Setup

```bash
uv sync
uv run python scripts/download_data.py            # latest 3 published months
uv run python scripts/inspect_data.py data/raw/status
uv run python -m unittest discover tests
```

Extracting the `.7z` archives needs `7z`/`7zz` or `bsdtar` (the default `tar` on macOS).

If the automatic download fails, download the monthly `.7z` files in a browser, put them in
`data/raw/status/` (station information archives in `data/raw/information/`) and run
`uv run python scripts/download_data.py --offline`.

## Data

[Open Data BCN](https://opendata-ajuntament.barcelona.cat/data/en/dataset/estat-estacions-bicing),
Ajuntament de Barcelona, CC BY 4.0. `tests/fixtures/status_sample.tsv` is a small excerpt of it.
