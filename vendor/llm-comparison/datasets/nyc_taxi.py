"""NYC TLC Yellow Taxi trips — streaming trajectories.

Source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
One Parquet month (e.g., yellow_tripdata_2024-01.parquet, ~300 MB).

We expose trip pickups as Points with pickup_datetime, dropoff_datetime,
trip_distance, payment_type, passenger_count — rich enough to test
temporal and thematic pollution.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from datasets.base import DatasetBundle

PAYMENT_TYPES = ["credit_card", "cash", "no_charge", "dispute", "unknown"]


def load(data_dir: Path) -> DatasetBundle:
    parquet = next(Path(data_dir).glob("nyc_taxi/yellow_tripdata_*.parquet"), None)
    if parquet is not None:
        df = pd.read_parquet(parquet).head(10000)
        df = _project(df)
    else:
        df = _synthetic()
    gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(lon, lat) for lon, lat in zip(df["pickup_lon"], df["pickup_lat"])],
        crs="EPSG:4326",
    ).reset_index(drop=True)
    return DatasetBundle(
        name="nyc_taxi",
        gdf=gdf,
        id_col="id",
        thematic_cols=["payment_type"],
        temporal_cols=["pickup_datetime", "dropoff_datetime"],
        required_cols=["id", "pickup_datetime", "dropoff_datetime", "geometry"],
        thematic_vocab={"payment_type": PAYMENT_TYPES},
        description="NYC TLC taxi pickups (Points + timestamps, streaming-like).",
    )


def _project(df: pd.DataFrame) -> pd.DataFrame:
    # TLC 2024+ Parquet doesn't include lat/lon — only zone IDs.
    # We synthesize pickup locations inside NYC bbox for each trip.
    # Users wanting true coordinates can join with taxi_zone_lookup shapefile.
    rng = np.random.default_rng(2)
    n = len(df)
    out = pd.DataFrame({
        "id": [f"trip_{i:06d}" for i in range(n)],
        "pickup_datetime": df.get("tpep_pickup_datetime", pd.NaT),
        "dropoff_datetime": df.get("tpep_dropoff_datetime", pd.NaT),
        "trip_distance": df.get("trip_distance", 0.0),
        "passenger_count": df.get("passenger_count", 1),
        "payment_type": df.get("payment_type", 1).map(_payment_label),
        "pickup_lon": rng.uniform(-74.02, -73.75, n),
        "pickup_lat": rng.uniform(40.68, 40.88, n),
    })
    return out


def _payment_label(code) -> str:
    mapping = {1: "credit_card", 2: "cash", 3: "no_charge", 4: "dispute"}
    try:
        return mapping.get(int(code), "unknown")
    except (TypeError, ValueError):
        return "unknown"


def _synthetic() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    n = 500
    t0 = pd.Timestamp("2024-01-15 00:00:00")
    starts = t0 + pd.to_timedelta(rng.integers(0, 86400 * 7, n), unit="s")
    durations = pd.to_timedelta(rng.integers(60, 3600, n), unit="s")
    return pd.DataFrame({
        "id": [f"trip_{i:06d}" for i in range(n)],
        "pickup_datetime": starts,
        "dropoff_datetime": starts + durations,
        "trip_distance": rng.exponential(2.5, n).round(2),
        "passenger_count": rng.integers(1, 5, n),
        "payment_type": rng.choice(PAYMENT_TYPES, n, p=[0.55, 0.3, 0.05, 0.05, 0.05]),
        "pickup_lon": rng.uniform(-74.02, -73.75, n),
        "pickup_lat": rng.uniform(40.68, 40.88, n),
    })
