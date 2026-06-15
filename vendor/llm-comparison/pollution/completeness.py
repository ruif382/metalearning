"""Completeness pollution: null required attributes and drop geometries.

Defect subtypes:
  - null_required_attr: a required attribute column set to None
  - missing_geometry:   geometry set to None
"""

from dataclasses import replace
from typing import List, Optional

import numpy as np

from datasets.base import DatasetBundle
from pollution.base import PollutionResult, UnsupportedSubtypeError, _pick_targets


def apply(
    bundle: DatasetBundle,
    rate: float,
    seed: int,
    subtype: Optional[str] = None,
) -> PollutionResult:
    gdf = bundle.gdf.copy()
    n = len(gdf)
    targets = _pick_targets(n, rate, seed)
    rng = np.random.default_rng(seed + 1)

    mask = np.zeros(n, dtype=bool)
    defects: List[Optional[str]] = [None] * n

    required = [c for c in bundle.required_cols if c in gdf.columns]
    required_non_geom = [c for c in required if c not in ("geometry", bundle.id_col)]

    if subtype == "missing_geometry" and "geometry" not in gdf.columns:
        raise UnsupportedSubtypeError(
            f"completeness/missing_geometry: '{bundle.name}' has no geometry column"
        )
    if subtype == "null_required_attr" and not required_non_geom:
        raise UnsupportedSubtypeError(
            f"completeness/null_required_attr: '{bundle.name}' has no required non-geometry columns"
        )

    for i in targets:
        if subtype == "missing_geometry":
            gdf.at[i, "geometry"] = None
            defects[i] = "missing_geometry"
            mask[i] = True
        elif subtype == "null_required_attr":
            col = rng.choice(required_non_geom)
            gdf.at[i, col] = None
            defects[i] = "null_required_attr"
            mask[i] = True
        else:
            if rng.random() < 0.5 and "geometry" in gdf.columns:
                gdf.at[i, "geometry"] = None
                defects[i] = "missing_geometry"
                mask[i] = True
            elif required_non_geom:
                col = rng.choice(required_non_geom)
                gdf.at[i, col] = None
                defects[i] = "null_required_attr"
                mask[i] = True

    if subtype is not None and not mask.any():
        raise UnsupportedSubtypeError(
            f"completeness/{subtype}: no rows could be polluted on '{bundle.name}'"
        )

    polluted = replace(bundle, gdf=gdf)
    return PollutionResult(
        dimension="completeness",
        reference=bundle,
        polluted=polluted,
        mask=mask,
        defect_types=defects,
    )
