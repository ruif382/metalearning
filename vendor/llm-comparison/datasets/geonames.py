"""GeoNames POIs — thematic-rich point features.

Source: https://download.geonames.org/export/dump/ (PT.zip etc.)
TSV with geonameid, name, latitude, longitude, feature_class,
feature_code, country_code, population, elevation, timezone.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from datasets.base import DatasetBundle

FEATURE_CLASSES = {
    "A": "admin_boundary",
    "H": "hydrographic",
    "L": "area",
    "P": "populated_place",
    "R": "road_railroad",
    "S": "spot_building_farm",
    "T": "hypsographic",
    "U": "undersea",
    "V": "vegetation",
}
GEONAMES_COLS = [
    "geonameid", "name", "asciiname", "alternatenames",
    "latitude", "longitude", "feature_class", "feature_code",
    "country_code", "cc2", "admin1_code", "admin2_code",
    "admin3_code", "admin4_code", "population", "elevation",
    "dem", "timezone", "modification_date",
]


def load(data_dir: Path) -> DatasetBundle:
    tsv = next(Path(data_dir).glob("geonames/*.txt"), None)
    if tsv is not None:
        df = pd.read_csv(
            tsv, sep="\t", names=GEONAMES_COLS, header=None, nrows=10000, low_memory=False,
        )
        df = df[["geonameid", "name", "latitude", "longitude",
                 "feature_class", "feature_code", "country_code",
                 "population", "elevation", "timezone"]].copy()
        df["feature_class_label"] = df["feature_class"].map(FEATURE_CLASSES)
        df = df.rename(columns={"geonameid": "id"})
        df["id"] = df["id"].astype(str)
    else:
        df = _synthetic()
    gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(lon, lat) for lon, lat in zip(df["longitude"], df["latitude"])],
        crs="EPSG:4326",
    ).reset_index(drop=True)
    return DatasetBundle(
        name="geonames",
        gdf=gdf,
        id_col="id",
        thematic_cols=["feature_class_label", "country_code"],
        temporal_cols=[],
        required_cols=["id", "name", "feature_class_label", "geometry"],
        thematic_vocab={"feature_class_label": list(FEATURE_CLASSES.values())},
        description="GeoNames POIs (points, rich thematic classification).",
    )


def _synthetic() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    n = 400
    fc_codes = list(FEATURE_CLASSES.keys())
    rows = []
    for i in range(n):
        code = fc_codes[i % len(fc_codes)]
        rows.append({
            "id": f"gn_{i:06d}",
            "name": f"Place-{i}",
            "latitude": 37 + rng.uniform(0, 5),
            "longitude": -10 + rng.uniform(0, 4),
            "feature_class": code,
            "feature_code": f"{code}XX",
            "feature_class_label": FEATURE_CLASSES[code],
            "country_code": rng.choice(["PT", "ES", "FR"]),
            "population": int(rng.exponential(5000)) if code == "P" else 0,
            "elevation": int(rng.uniform(0, 1500)),
            "timezone": "Europe/Lisbon",
        })
    return pd.DataFrame(rows)
