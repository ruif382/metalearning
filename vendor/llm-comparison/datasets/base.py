"""Unified dataset interface.

Each dataset loader returns a DatasetBundle: a GeoDataFrame plus metadata
describing which attribute columns carry thematic classification and which
carry timestamps. The pollution engine reads this metadata to decide what
it can corrupt.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import geopandas as gpd


@dataclass
class DatasetBundle:
    name: str
    gdf: gpd.GeoDataFrame
    id_col: str
    thematic_cols: List[str] = field(default_factory=list)
    temporal_cols: List[str] = field(default_factory=list)
    required_cols: List[str] = field(default_factory=list)
    thematic_vocab: Dict[str, List[str]] = field(default_factory=dict)
    crs: Optional[str] = "EPSG:4326"
    description: str = ""

    def sample(self, n: int, seed: int = 42) -> "DatasetBundle":
        if len(self.gdf) <= n:
            sub = self.gdf.reset_index(drop=True)
        else:
            sub = self.gdf.sample(n=n, random_state=seed).reset_index(drop=True)
        return DatasetBundle(
            name=self.name,
            gdf=sub,
            id_col=self.id_col,
            thematic_cols=self.thematic_cols,
            temporal_cols=self.temporal_cols,
            required_cols=self.required_cols,
            thematic_vocab=self.thematic_vocab,
            crs=self.crs,
            description=self.description,
        )


def load_dataset(name: str, data_dir) -> DatasetBundle:
    from datasets import osm, osm_delaware, natural_earth, nyc_taxi, ais, geonames, weather_stations, synthetic

    loaders = {
        "osm_portugal": osm.load,
        "osm_delaware": osm_delaware.load,
        "natural_earth": natural_earth.load,
        "nyc_taxi": nyc_taxi.load,
        "ais": ais.load,
        "geonames": geonames.load,
        "weather_stations": weather_stations.load,
    }
    if name in loaders:
        return loaders[name](data_dir)

    # Fallback: a persisted synthetic dataset under data/synthetic/{name}/
    if synthetic.exists(Path(data_dir), name):
        return synthetic.load(name, Path(data_dir)).bundle

    raise ValueError(
        f"Unknown dataset: {name}. Available base datasets: {list(loaders)}; "
        f"or place a synthetic dataset under {Path(data_dir) / 'synthetic' / name}."
    )
