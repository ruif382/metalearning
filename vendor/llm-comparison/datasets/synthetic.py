"""Persistence layer for pre-polluted synthetic datasets.

Each synthetic dataset lives at:
    data/synthetic/{name}/
        polluted.parquet     # GeoDataFrame (parquet preserves dtypes + invalid geoms)
        ground_truth.csv     # __id__, is_defective, defect_subtype
        metadata.json        # bundle metadata + provenance (parent, dimension, subtype, seed, rate)

Naming convention:
  - dimension-only (default):  {parent_dataset}_{dimension}        e.g. osm_delaware_completeness
  - subtype-restricted:        {parent_dataset}_{subtype}_{dimension}  e.g. osm_delaware_missing_geometry_completeness

The default flow mixes subtypes within a dimension (matches the
metalearning Task convention); per-row defect subtypes are still
recorded in ground_truth.csv.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional

import geopandas as gpd
import numpy as np
import pandas as pd

from datasets.base import DatasetBundle


def synthetic_dir(data_dir: Path, name: str) -> Path:
    return Path(data_dir) / "synthetic" / name


def exists(data_dir: Path, name: str) -> bool:
    d = synthetic_dir(data_dir, name)
    return (d / "metadata.json").exists() and (d / "polluted.parquet").exists()


@dataclass
class SyntheticBundle:
    bundle: DatasetBundle
    mask: np.ndarray
    defect_types: List[Optional[str]]
    dimension: str
    subtype: Optional[str]
    parent_dataset: str
    seed: int
    pollution_rate: float


def materialize(
    base_bundle: DatasetBundle,
    dimension: str,
    rate: float,
    seed: int,
    data_dir: Path,
    subtype: Optional[str] = None,
) -> str:
    """Apply the polluter, write polluted GDF + ground-truth + metadata. Return the synthetic name.

    When subtype is None (default), the polluter mixes all subtypes within the dimension
    and the synthetic dataset is named {base}_{dimension}. Per-row subtype info is still
    recorded in ground_truth.csv. When subtype is set, the polluter is restricted to that
    subtype and the dataset is named {base}_{subtype}_{dimension}.
    """
    from pollution import pollute

    if subtype is None:
        name = f"{base_bundle.name}_{dimension}"
    else:
        name = f"{base_bundle.name}_{subtype}_{dimension}"
    out = synthetic_dir(data_dir, name)
    result = pollute(dimension, base_bundle, rate=rate, seed=seed, subtype=subtype)

    out.mkdir(parents=True, exist_ok=True)

    gdf = result.polluted.gdf.copy()
    if gdf.crs is None and base_bundle.crs:
        gdf.set_crs(base_bundle.crs, inplace=True)
    gdf.to_parquet(out / "polluted.parquet", index=False)

    id_col = base_bundle.id_col
    gt = pd.DataFrame({
        "__id__": gdf[id_col].astype(str).tolist(),
        "is_defective": result.mask.tolist(),
        "defect_subtype": [d if d is not None else "" for d in result.defect_types],
    })
    gt.to_csv(out / "ground_truth.csv", index=False)

    meta = {
        "name": name,
        "parent_dataset": base_bundle.name,
        "dimension": dimension,
        "subtype": subtype,
        "seed": seed,
        "pollution_rate": rate,
        "n_rows": int(len(gdf)),
        "n_corrupted": int(result.mask.sum()),
        "id_col": base_bundle.id_col,
        "thematic_cols": list(base_bundle.thematic_cols),
        "temporal_cols": list(base_bundle.temporal_cols),
        "required_cols": list(base_bundle.required_cols),
        "thematic_vocab": {k: list(v) for k, v in base_bundle.thematic_vocab.items()},
        "crs": base_bundle.crs,
        "description": base_bundle.description,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return name


def load(name: str, data_dir: Path) -> SyntheticBundle:
    d = synthetic_dir(data_dir, name)
    if not (d / "metadata.json").exists():
        raise FileNotFoundError(f"Synthetic dataset not found: {d}")

    meta = json.loads((d / "metadata.json").read_text())
    gdf: gpd.GeoDataFrame = gpd.read_parquet(d / "polluted.parquet")

    # Restore temporal columns to pandas datetime (parquet preserves, but be defensive)
    for c in meta.get("temporal_cols", []):
        if c in gdf.columns and not pd.api.types.is_datetime64_any_dtype(gdf[c]):
            gdf[c] = pd.to_datetime(gdf[c], errors="coerce")

    bundle = DatasetBundle(
        name=name,
        gdf=gdf.reset_index(drop=True),
        id_col=meta["id_col"],
        thematic_cols=meta.get("thematic_cols", []),
        temporal_cols=meta.get("temporal_cols", []),
        required_cols=meta.get("required_cols", []),
        thematic_vocab=meta.get("thematic_vocab", {}),
        crs=meta.get("crs", "EPSG:4326"),
        description=meta.get("description", ""),
    )

    gt = pd.read_csv(d / "ground_truth.csv")
    mask = gt["is_defective"].astype(bool).to_numpy()
    defect_types = [s if isinstance(s, str) and s else None for s in gt["defect_subtype"].tolist()]

    return SyntheticBundle(
        bundle=bundle,
        mask=mask,
        defect_types=defect_types,
        dimension=meta["dimension"],
        subtype=meta.get("subtype"),
        parent_dataset=meta["parent_dataset"],
        seed=meta["seed"],
        pollution_rate=meta["pollution_rate"],
    )
