"""OSM Portugal — roads subset with highway classification.

Source: Geofabrik `portugal-latest-free.shp.zip` (~200 MB download).
We use `gis_osm_roads_free_1.shp` — a LineString layer with `fclass`
(highway type), `name`, `maxspeed`, `oneway`, `osm_id`.

Falls back to a small synthetic sample if the file is missing, so the
pipeline can run end-to-end without the download.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

from datasets.base import DatasetBundle

HIGHWAY_CLASSES = [
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "residential", "service", "unclassified", "footway", "cycleway",
]


def load(data_dir: Path) -> DatasetBundle:
    shp = Path(data_dir) / "osm_portugal" / "gis_osm_roads_free_1.shp"
    if shp.exists():
        gdf = gpd.read_file(shp, rows=5000)
        gdf = gdf[gdf["fclass"].isin(HIGHWAY_CLASSES)].copy()
        gdf = gdf.rename(columns={"fclass": "highway", "osm_id": "id"})
        gdf["id"] = gdf["id"].astype(str)
        keep = ["id", "highway", "name", "maxspeed", "oneway", "geometry"]
        gdf = gdf[[c for c in keep if c in gdf.columns]]
    else:
        gdf = _synthetic()
    gdf = gdf.reset_index(drop=True)
    return DatasetBundle(
        name="osm_portugal",
        gdf=gdf,
        id_col="id",
        thematic_cols=["highway"],
        temporal_cols=[],
        required_cols=["id", "highway", "geometry"],
        thematic_vocab={"highway": HIGHWAY_CLASSES},
        description="OSM Portugal roads (LineStrings, highway classification).",
    )


def _synthetic() -> gpd.GeoDataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(200):
        lon0 = -9.5 + rng.uniform(0, 3.5)
        lat0 = 37.0 + rng.uniform(0, 4.5)
        dlon = rng.normal(0, 0.01)
        dlat = rng.normal(0, 0.01)
        rows.append({
            "id": f"osm_{i:05d}",
            "highway": HIGHWAY_CLASSES[i % len(HIGHWAY_CLASSES)],
            "name": f"Rua {i}" if i % 3 == 0 else None,
            "maxspeed": str(int(rng.choice([30, 50, 70, 90, 120]))),
            "oneway": "yes" if rng.random() < 0.3 else "no",
            "geometry": LineString([(lon0, lat0), (lon0 + dlon, lat0 + dlat)]),
        })
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")
