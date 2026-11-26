"""Print schema, size and quality issues of raw Bicing station-status files.

Usage: inspect_data.py PATH [PATH ...]   (CSV/TSV files, or folders searched recursively)
Each file is analysed on its own, so memory use stays at about one month.
"""

import csv
import sys
from pathlib import Path

import pandas as pd

REQUIRED = ["station_id", "num_bikes_available", "num_docks_available", "last_reported", "last_updated"]
TZ = "Europe/Madrid"


def find_files(paths: list[str]) -> list[Path]:
    files = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.suffix.lower() in {".csv", ".tsv", ".txt"})
        else:
            files.append(path)
    return files


def read_status(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig") as handle:
        delimiter = csv.Sniffer().sniff(handle.readline(), delimiters=",;\t").delimiter
    return pd.read_csv(path, sep=delimiter, encoding="utf-8-sig", low_memory=False)


def quality_report(df: pd.DataFrame) -> dict:
    """Quality metrics for one status table. Assumes epoch-second timestamps."""
    for column in REQUIRED:
        if column not in df:
            raise ValueError(f"Missing column '{column}'. Found: {list(df.columns)}")
    times = df[["last_updated", "last_reported"]].apply(pd.to_numeric, errors="coerce")
    valid = df.station_id.notna() & times.last_updated.gt(0)
    data = df[valid]
    times = times[valid]

    snapshots = pd.Series(times.last_updated.unique()).sort_values()
    steps = snapshots.diff().dropna() / 60
    # Coverage: share of 15-minute slots (first to last snapshot) in which a station appears.
    slot = (times.last_updated // 900).astype("int64")
    total_slots = slot.max() - slot.min() + 1
    coverage = slot.groupby(data.station_id).nunique() / total_slots

    report = {
        "rows": len(df),
        "rows without station or timestamp": int((~valid).sum()),
        "stations": int(data.station_id.nunique()),
        "first snapshot (local)": str(pd.to_datetime(snapshots.min(), unit="s", utc=True).tz_convert(TZ)),
        "last snapshot (local)": str(pd.to_datetime(snapshots.max(), unit="s", utc=True).tz_convert(TZ)),
        "snapshots": len(snapshots),
        "median minutes between snapshots": round(float(steps.median()), 2) if len(steps) else None,
        "gaps over 15 min": int((steps > 15).sum()),
        "longest gap (min)": round(float(steps.max()), 1) if len(steps) else None,
        "exact duplicate rows": int(df.duplicated().sum()),
        "duplicate (station, last_updated)": int(data.duplicated(["station_id", "last_updated"]).sum()),
        "repeated (station, last_reported)": int(data.duplicated(["station_id", "last_reported"]).sum()),
        "stale rows (report over 30 min old)": int((times.last_updated - times.last_reported > 1800).sum()),
        "median station coverage": round(float(coverage.median()), 4),
        "stations with coverage under 90%": int((coverage < 0.9).sum()),
        "empty rows (0 bikes)": int((data.num_bikes_available == 0).sum()),
        "full rows (0 docks)": int((data.num_docks_available == 0).sum()),
    }
    if "status" in data:
        report["status values"] = data.status.value_counts(dropna=False).to_dict()
    for flag in ("is_installed", "is_renting", "is_returning"):
        if flag in data:
            report[f"{flag} values"] = data[flag].value_counts(dropna=False).to_dict()
    types = ["num_bikes_available_types.mechanical", "num_bikes_available_types.ebike"]
    if set(types) <= set(data.columns):
        mismatch = data[types].sum(axis=1, min_count=2) != data.num_bikes_available
        report["bikes != mechanical + ebike"] = int(mismatch.sum())
    return report


def main() -> None:
    files = find_files(sys.argv[1:])
    if not files:
        sys.exit(__doc__)
    for path in files:
        df = read_status(path)
        print(f"\n=== {path.name}  ({path.stat().st_size / 1e6:.1f} MB)")
        print("\nSchema (dtype, % null, example):")
        for column in df:
            values = df[column].dropna()
            example = values.iloc[0] if len(values) else "-"
            print(f"  {column:40s} {str(df[column].dtype):8s} {df[column].isna().mean():7.1%}  {example}")
        print("\nQuality:")
        for key, value in quality_report(df).items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
