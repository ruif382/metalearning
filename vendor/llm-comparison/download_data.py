"""Download the five reference datasets into ./data/.

Prints the size of each download before fetching so the user can cancel.
Any dataset that fails or is skipped will be replaced by a synthetic
sample at load time — the experiment remains runnable.

Usage:
    python download_data.py              # all
    python download_data.py osm_portugal # single
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from config import DATA_DIR

SOURCES = {
    "osm_portugal": {
        "url": "https://download.geofabrik.de/europe/portugal-latest-free.shp.zip",
        "size": "~200 MB",
        "dest": "osm_portugal",
        "unzip": True,
    },
    "natural_earth": {
        "url": "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip",
        "size": "~5 MB",
        "dest": "natural_earth",
        "unzip": True,
    },
    "nyc_taxi": {
        "url": "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet",
        "size": "~50 MB",
        "dest": "nyc_taxi/yellow_tripdata_2024-01.parquet",
        "unzip": False,
    },
    "ais": {
        # MarineCadastre daily file — one day sample
        "url": "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2023/AIS_2023_01_01.zip",
        "size": "~200 MB",
        "dest": "ais",
        "unzip": True,
    },
    "geonames": {
        "url": "https://download.geonames.org/export/dump/PT.zip",
        "size": "~500 KB",
        "dest": "geonames",
        "unzip": True,
    },
}


def download(name: str, spec: dict):
    data_dir = Path(DATA_DIR)
    dest = data_dir / spec["dest"]
    if spec["unzip"]:
        dest.mkdir(parents=True, exist_ok=True)
        zip_path = dest / "_download.zip"
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        zip_path = dest

    print(f"\n[{name}] {spec['size']} -> {dest}")
    print(f"        {spec['url']}")

    try:
        r = requests.get(spec["url"], stream=True, timeout=60)
        r.raise_for_status()
    except Exception as e:
        print(f"  FAILED: {e}. Loader will use synthetic fallback.")
        return

    total = int(r.headers.get("content-length", 0))
    with open(zip_path, "wb") as f:
        with tqdm(total=total, unit="B", unit_scale=True, desc=name) as pbar:
            for chunk in r.iter_content(chunk_size=1 << 15):
                f.write(chunk)
                pbar.update(len(chunk))

    if spec["unzip"]:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(dest)
        zip_path.unlink()
    print(f"  OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=list(SOURCES.keys()))
    args = parser.parse_args()

    for name in args.datasets:
        if name not in SOURCES:
            print(f"Unknown dataset: {name}", file=sys.stderr)
            continue
        download(name, SOURCES[name])


if __name__ == "__main__":
    main()
