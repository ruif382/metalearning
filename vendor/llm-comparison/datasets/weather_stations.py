"""Weather-station observations — lightweight synthetic geo-temporal points.

A self-contained dataset (no download): synthetic meteorological station
readings. Each row is one observation: a station at a fixed location reporting
a temperature at a timestamp. Exercises all five quality dimensions —
completeness (required fields), positional (lat/lon), temporal (timestamp),
thematic (station_type / sensor_status vocab) and logical consistency
(duplicate ids).

If a real CSV is dropped at data/weather_stations/*.csv (columns:
station_id, name, timestamp, lat, lon, temperature_c, elevation_m,
station_type, sensor_status, country) it is loaded instead.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from datasets.base import DatasetBundle

STATION_TYPES = ["airport", "coastal", "mountain", "urban", "rural"]
SENSOR_STATUS = ["operational", "maintenance", "offline", "calibrating"]


def load(data_dir: Path) -> DatasetBundle:
    csv = next(Path(data_dir).glob("weather_stations/*.csv"), None)
    if csv is not None:
        df = pd.read_csv(csv, nrows=10000, parse_dates=["timestamp"])
    else:
        df = _synthetic()

    if "id" not in df.columns:
        df["id"] = df["station_id"].astype(str) + "_" + df["timestamp"].astype(str)

    gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(lon, lat) for lon, lat in zip(df["lon"], df["lat"])],
        crs="EPSG:4326",
    ).reset_index(drop=True)

    return DatasetBundle(
        name="weather_stations",
        gdf=gdf,
        id_col="id",
        thematic_cols=["station_type", "sensor_status"],
        temporal_cols=["timestamp"],
        required_cols=["id", "station_id", "timestamp", "temperature_c", "geometry"],
        thematic_vocab={
            "station_type": STATION_TYPES,
            "sensor_status": SENSOR_STATUS,
        },
        description="Synthetic weather-station observations (geo-temporal points).",
    )


def _synthetic() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n_stations = 40
    n_obs = 15
    t0 = pd.Timestamp("2024-09-01 00:00:00")
    rows = []
    for s in range(n_stations):
        station_id = f"WS{10000 + s}"
        stype = STATION_TYPES[s % len(STATION_TYPES)]
        lat = float(rng.uniform(-60, 70))
        lon = float(rng.uniform(-170, 170))
        elev = {
            "mountain": rng.uniform(1500, 4000),
            "coastal": rng.uniform(0, 50),
        }.get(stype, rng.uniform(0, 800))
        base_temp = 25 - abs(lat) * 0.4 - elev * 0.0065
        for k in range(n_obs):
            ts = t0 + pd.Timedelta(hours=k * 6)
            rows.append({
                "station_id": station_id,
                "name": f"{stype.title()} Station {s:02d}",
                "timestamp": ts,
                "lat": lat,
                "lon": lon,
                "temperature_c": round(base_temp + rng.normal(0, 3), 1),
                "elevation_m": round(float(elev), 1),
                "station_type": stype,
                "sensor_status": "operational",
                "country": f"C{s % 12:02d}",
            })
    return pd.DataFrame(rows)
