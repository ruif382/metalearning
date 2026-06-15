"""Natural Earth — Admin-1 states/provinces.

Source: https://www.naturalearthdata.com/downloads/10m-cultural-vectors/
`ne_10m_admin_1_states_provinces.zip`. Polygons with stable attributes
(name, iso_3166_2, admin, type).
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon

from datasets.base import DatasetBundle

ADMIN_TYPES = ["State", "Province", "Region", "District", "Territory"]


def load(data_dir: Path) -> DatasetBundle:
    shp = Path(data_dir) / "natural_earth" / "ne_10m_admin_1_states_provinces.shp"
    if shp.exists():
        gdf = gpd.read_file(shp)
        keep = {
            "adm1_code": "id",
            "name": "name",
            "admin": "country",
            "type_en": "type",
            "iso_3166_2": "iso_code",
            "geometry": "geometry",
        }
        gdf = gdf[[c for c in keep if c in gdf.columns]].rename(columns=keep)
    else:
        gdf = _synthetic()
    gdf = gdf.reset_index(drop=True)
    return DatasetBundle(
        name="natural_earth",
        gdf=gdf,
        id_col="id",
        thematic_cols=["type", "country"],
        temporal_cols=[],
        required_cols=["id", "name", "country", "geometry"],
        thematic_vocab={"type": ADMIN_TYPES},
        description="Natural Earth Admin-1 (polygons, stable canonical reference).",
    )


def _synthetic() -> gpd.GeoDataFrame:
    rng = np.random.default_rng(1)
    rows = []
    countries = ["Portugal", "Spain", "France", "Italy", "Germany"]
    for i in range(60):
        cx = -10 + rng.uniform(0, 20)
        cy = 37 + rng.uniform(0, 10)
        d = 0.5
        poly = Polygon([(cx, cy), (cx + d, cy), (cx + d, cy + d), (cx, cy + d)])
        rows.append({
            "id": f"adm_{i:04d}",
            "name": f"Region-{i}",
            "country": countries[i % len(countries)],
            "type": ADMIN_TYPES[i % len(ADMIN_TYPES)],
            "iso_code": f"{countries[i % len(countries)][:2].upper()}-{i:02d}",
            "geometry": poly,
        })
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")
