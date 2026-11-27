"""Cleaning pipeline (Phase 2)."""
"""Turn raw monthly Bicing CSVs into one clean 15-minute table.

Run with:  uv run python -m bicing.data
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STATUS_DIR = ROOT / "data" / "raw" / "status"
INFO_DIR = ROOT / "data" / "raw" / "information"
OUTPUT = ROOT / "data" / "processed" / "availability_15min.parquet"

SLOT = 15 * 60  # grid step (s)
MAX_AGE = 10 * 60  # oldest snapshot accepted for a grid mark (s)
STALE_AFTER = 30 * 60  # a station report older than this is not trusted (s)

VALUES = [
    "num_bikes_available",
    "num_bikes_available_types.mechanical",
    "num_bikes_available_types.ebike",
    "num_docks_available",
]
STATUS_COLUMNS = ["station_id", *VALUES, "last_reported", "last_updated",
                  "status", "is_renting", "is_returning"]
INFO_COLUMNS = ["station_id", "name", "lat", "lon", "capacity", "last_updated"]
RENAME = {"num_bikes_available_types.mechanical": "mechanical",
          "num_bikes_available_types.ebike": "ebike"}


def read_csv(path: Path, columns: list[str], **kwargs):
    """Read selected columns from a comma- or tab-separated file."""
    with path.open(encoding="utf-8-sig") as handle:
        sep = "\t" if "\t" in handle.readline() else ","
    return pd.read_csv(path, sep=sep, usecols=columns, encoding="utf-8-sig", **kwargs)


def to_slots(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep, for each station and 15-minute mark, the latest snapshot at or before it.

    Invalid snapshots stay in the competition with their values blanked, so an
    out-of-service station never falls back to an older, valid-looking reading.
    """
    df = raw.dropna(subset=["station_id", "last_updated"]).copy()
    # Snapshots are stamped a few seconds after the minute (00:00:01), so compare whole minutes.
    minute = df.last_updated.astype("int64") // 60 * 60
    df["slot"] = -(-minute // SLOT) * SLOT  # round up to the next mark
    df = df[df.slot - minute <= MAX_AGE]
    df = df.sort_values("last_updated", kind="stable").drop_duplicates(["station_id", "slot"], keep="last")

    out_of_service = (df.status != "IN_SERVICE") | (df.is_renting != 1) | (df.is_returning != 1)
    stale = ~((df.last_updated - df.last_reported) <= STALE_AFTER)  # also true if unreported
    df["missing_reason"] = np.select([out_of_service, stale], ["out_of_service", "stale"], default="ok")
    df[VALUES] = df[VALUES].astype("float32")
    df.loc[out_of_service | stale, VALUES] = np.nan
    return df[["station_id", "slot", "last_updated", *VALUES, "missing_reason"]]


def regular_grid(slots: pd.DataFrame) -> pd.DataFrame:
    """One row per station and 15-minute mark over the whole period.

    Holes stay as NaN (no interpolation), so shifting by n rows within a station
    always means shifting by n * 15 minutes.
    """
    # Month files can overlap at their edges.
    slots = slots.sort_values("last_updated", kind="stable").drop_duplicates(["station_id", "slot"], keep="last")
    index = pd.MultiIndex.from_product(
        [np.sort(slots.station_id.unique()), np.arange(slots.slot.min(), slots.slot.max() + SLOT, SLOT)],
        names=["station_id", "slot"],
    )
    grid = slots.set_index(["station_id", "slot"]).drop(columns="last_updated").reindex(index).reset_index()
    grid["missing_reason"] = grid.missing_reason.fillna("no_snapshot").astype("category")
    grid.insert(1, "time", pd.to_datetime(grid.pop("slot"), unit="s", utc=True))
    return grid.rename(columns=RENAME)


def station_table(paths: list[Path]) -> pd.DataFrame:
    """Latest known name, location and capacity of every station."""
    latest = pd.DataFrame(columns=INFO_COLUMNS)
    for path in paths:
        for chunk in read_csv(path, INFO_COLUMNS, chunksize=500_000):
            both = chunk if latest.empty else pd.concat([latest, chunk])
            latest = both.sort_values("last_updated", kind="stable").drop_duplicates("station_id", keep="last")
    latest = latest.drop(columns="last_updated").sort_values("station_id").reset_index(drop=True)
    latest["name"] = latest["name"].str.strip()
    latest["capacity"] = latest.capacity.where(latest.capacity > 0).astype("float32")
    return latest


def build(status_files: list[Path], info_files: list[Path]) -> pd.DataFrame:
    parts = []
    for path in status_files:
        print(f"reading {path.name}")
        parts.append(to_slots(read_csv(path, STATUS_COLUMNS)))
    grid = regular_grid(pd.concat(parts, ignore_index=True))
    print("joining station information")
    table = grid.merge(station_table(info_files), on="station_id", how="left", validate="many_to_one")
    table["name"] = table["name"].astype("category")
    return table


def summarize(table: pd.DataFrame) -> None:
    month = table.time.dt.tz_convert("Europe/Madrid").dt.strftime("%Y-%m")
    shares = pd.crosstab(month, table.missing_reason, normalize="index")
    no_info = table.loc[table.lat.isna(), "station_id"].unique()
    print(f"\nrows: {len(table):,}   stations: {table.station_id.nunique()}")
    print(f"period (UTC): {table.time.min()} to {table.time.max()}")
    print(f"usable rows (bike count present): {table.num_bikes_available.notna().mean():.1%}")
    print("\nshare of 15-min marks by month and state:")
    print((shares * 100).round(1).to_string())
    print(f"\nstations without station information: {len(no_info)} {no_info[:20].tolist()}")
    over = (table.num_bikes_available > table.capacity).sum()
    print(f"rows with more bikes than capacity: {over:,}")


def main() -> None:
    status_files = sorted(STATUS_DIR.rglob("*.csv"))
    info_files = sorted(INFO_DIR.rglob("*.csv"))
    for files, folder in ((status_files, STATUS_DIR), (info_files, INFO_DIR)):
        if not files:
            sys.exit(f"ERROR: no .csv files found in {folder}")
    table = build(status_files, info_files)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUTPUT, index=False)
    summarize(table)
    print(f"\nsaved {OUTPUT} ({OUTPUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
