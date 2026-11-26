"""Download and cache monthly Bicing archives from Open Data BCN.

Resource URLs are read from the portal's CKAN catalogue instead of being hard-coded.
Re-running is cheap: archives and extracted files that already exist are skipped.
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import requests

API = "https://opendata-ajuntament.barcelona.cat/data/api/3/action/package_show"
DATASETS = {"status": "estat-estacions-bicing", "information": "informacio-estacions-bicing"}
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
SEVEN_ZIP_MAGIC = b"7z\xbc\xaf\x27\x1c"
# Archive names look like 2024_09_Setembre_BicingNou_ESTACIONS.7z
MONTH_RE = re.compile(r"(\d{4})_(\d{2})_[^/]*\.7z$", re.IGNORECASE)


def monthly_resources(resources: list[dict]) -> dict[str, dict]:
    """Map 'YYYY-MM' to the CKAN resource holding that month's archive."""
    found = {}
    for res in resources:
        for text in (res.get("name") or "", res.get("url") or ""):
            match = MONTH_RE.search(text)
            if match:
                found[f"{match[1]}-{match[2]}"] = res
                break
    return found


def list_resources(dataset: str) -> dict[str, dict]:
    response = requests.get(API, params={"id": dataset}, timeout=30)
    response.raise_for_status()
    found = monthly_resources(response.json()["result"]["resources"])
    if not found:
        raise RuntimeError(f"No monthly .7z resources listed for dataset '{dataset}'")
    return found


def is_7z(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(len(SEVEN_ZIP_MAGIC)) == SEVEN_ZIP_MAGIC


def download(url: str, target: Path) -> None:
    if target.exists() and is_7z(target):
        print(f"cached     {target.name}")
        return
    partial = target.parent / (target.name + ".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                handle.write(chunk)
    if not is_7z(partial):
        partial.unlink()
        raise RuntimeError(f"{url} did not return a 7z archive (error page or login/token wall?)")
    partial.replace(target)
    print(f"downloaded {target.name} ({target.stat().st_size / 1e6:.1f} MB)")


def extractor_command(archive: Path, out_dir: Path) -> list[str]:
    for name in ("7z", "7zz", "7za"):
        if exe := shutil.which(name):
            return [exe, "x", "-y", f"-o{out_dir}", str(archive)]
    for name in ("bsdtar", "tar"):
        exe = shutil.which(name)
        if exe and "bsdtar" in subprocess.run([exe, "--version"], capture_output=True, text=True).stdout:
            return [exe, "-xf", str(archive), "-C", str(out_dir)]
    raise RuntimeError("No 7z extractor found. Install 7-Zip (7z/7zz) or bsdtar.")


def extract(archive: Path) -> None:
    out_dir = archive.parent / archive.stem
    if out_dir.exists():
        print(f"extracted  {out_dir.name}/ (cached)")
        return
    # Extract to a temporary folder so an interrupted run is never mistaken for a complete one.
    tmp_dir = archive.parent / (archive.stem + ".tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir()
    subprocess.run(extractor_command(archive, tmp_dir), check=True, stdout=subprocess.DEVNULL)
    tmp_dir.rename(out_dir)
    print(f"extracted  {out_dir.name}/")


def fetch(months: list[str] | None, latest: int) -> None:
    status = list_resources(DATASETS["status"])
    months = months or sorted(status)[-latest:]
    missing = [m for m in months if m not in status]
    if missing:
        raise RuntimeError(f"Not published: {missing}. Newest available: {sorted(status)[-6:]}")
    catalogue = {"status": status, "information": list_resources(DATASETS["information"])}
    for kind, resources in catalogue.items():
        folder = RAW_DIR / kind
        folder.mkdir(parents=True, exist_ok=True)
        for month in months:
            if month not in resources:
                print(f"WARNING: no {kind} archive for {month}", file=sys.stderr)
                continue
            url = resources[month]["url"]
            name = url.rsplit("/", 1)[-1]
            if not MONTH_RE.search(name):
                name = f"{month.replace('-', '_')}_{kind}.7z"
            download(url, folder / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", metavar="YYYY-MM", help="specific months")
    parser.add_argument("--latest", type=int, default=3, help="newest N months (default: 3)")
    parser.add_argument("--offline", action="store_true", help="only extract archives already in data/raw")
    args = parser.parse_args()
    try:
        if not args.offline:
            fetch(args.months, args.latest)
        archives = sorted(RAW_DIR.glob("*/*.7z"))
        if not archives:
            raise RuntimeError(f"No archives found under {RAW_DIR}")
        for archive in archives:
            extract(archive)
    except (requests.RequestException, RuntimeError, subprocess.CalledProcessError, KeyError, ValueError) as exc:
        sys.exit(f"ERROR: {exc}\nSee README.md for the manual download fallback.")


if __name__ == "__main__":
    main()
