"""AIS vessel tracks — streaming geo-temporal.

Source: https://marinecadastre.gov/ais/ (NOAA / US Coast Guard).
Daily CSVs with MMSI, BaseDateTime, LAT, LON, SOG, COG, Heading,
VesselName, VesselType, Status, Length, Width, Draft, Cargo.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from datasets.base import DatasetBundle

VESSEL_TYPES = [
    "cargo", "tanker", "passenger", "fishing",
    "tug", "pleasure_craft", "sailing", "military", "other",
]
NAV_STATUS = [
    "under_way", "at_anchor", "moored", "aground", "fishing", "not_defined",
]


def load(data_dir: Path) -> DatasetBundle:
    csv = next(Path(data_dir).glob("ais/AIS_*.csv"), None)
    if csv is not None:
        df = pd.read_csv(csv, nrows=10000, parse_dates=["BaseDateTime"])
        df = df.rename(columns={
            "MMSI": "mmsi", "BaseDateTime": "timestamp",
            "LAT": "lat", "LON": "lon", "SOG": "speed",
            "VesselType": "vessel_type", "Status": "nav_status",
        })
        df["id"] = df["mmsi"].astype(str) + "_" + df["timestamp"].astype(str)
        df["vessel_type"] = df["vessel_type"].map(_vessel_label)
    else:
        df = _synthetic()
    gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(lon, lat) for lon, lat in zip(df["lon"], df["lat"])],
        crs="EPSG:4326",
    ).reset_index(drop=True)
    return DatasetBundle(
        name="ais",
        gdf=gdf,
        id_col="id",
        thematic_cols=["vessel_type", "nav_status"],
        temporal_cols=["timestamp"],
        required_cols=["id", "mmsi", "timestamp", "geometry"],
        thematic_vocab={
            "vessel_type": VESSEL_TYPES,
            "nav_status": NAV_STATUS,
        },
        description="AIS vessel position reports (streaming geo-temporal).",
    )


def _vessel_label(code) -> str:
    if pd.isna(code):
        return "other"
    code = int(code)
    if 70 <= code <= 79:
        return "cargo"
    if 80 <= code <= 89:
        return "tanker"
    if 60 <= code <= 69:
        return "passenger"
    if code == 30:
        return "fishing"
    if code in (31, 32):
        return "tug"
    if code == 36:
        return "sailing"
    if code == 37:
        return "pleasure_craft"
    if 35 == code:
        return "military"
    return "other"


def _synthetic() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n_vessels = 30
    n_per_vessel = 20
    rows = []
    t0 = pd.Timestamp("2024-06-01 00:00:00")
    for v in range(n_vessels):
        mmsi = 200_000_000 + v
        vt = VESSEL_TYPES[v % len(VESSEL_TYPES)]
        lat = 38 + rng.uniform(-3, 3)
        lon = -10 + rng.uniform(-3, 3)
        for k in range(n_per_vessel):
            lat += rng.normal(0, 0.002)
            lon += rng.normal(0, 0.002)
            ts = t0 + pd.Timedelta(minutes=k * 10)
            rows.append({
                "id": f"{mmsi}_{k:03d}",
                "mmsi": mmsi,
                "timestamp": ts,
                "lat": lat,
                "lon": lon,
                "speed": max(0, rng.normal(8, 2)),
                "vessel_type": vt,
                "nav_status": rng.choice(NAV_STATUS),
            })
    return pd.DataFrame(rows)
