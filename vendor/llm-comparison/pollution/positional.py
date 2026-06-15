"""Positional accuracy pollution.

Defect subtypes:
  - jitter_small:       Gaussian noise ~10 m
  - jitter_large:       Gaussian noise ~1 km
  - coord_swap:         lon/lat swapped
  - out_of_bounds:      coordinates outside [-180,180] / [-90,90]
"""

from dataclasses import replace
from typing import List, Optional

import numpy as np
from shapely.affinity import translate
from shapely.geometry import Point

from datasets.base import DatasetBundle
from pollution.base import PollutionResult, UnsupportedSubtypeError, _pick_targets

METER_DEG = 1 / 111_000.0  # rough degrees-per-meter at the equator


def _swap_geom(geom):
    from shapely.ops import transform
    return transform(lambda x, y, z=None: (y, x), geom)


def apply(
    bundle: DatasetBundle,
    rate: float,
    seed: int,
    subtype: Optional[str] = None,
) -> PollutionResult:
    gdf = bundle.gdf.copy()
    n = len(gdf)
    targets = _pick_targets(n, rate, seed)
    rng = np.random.default_rng(seed + 3)

    mask = np.zeros(n, dtype=bool)
    defects: List[Optional[str]] = [None] * n

    for i in targets:
        if "geometry" not in gdf.columns or gdf.at[i, "geometry"] is None:
            continue
        geom = gdf.at[i, "geometry"]

        if subtype == "jitter_small":
            dx = rng.normal(0, 10 * METER_DEG)
            dy = rng.normal(0, 10 * METER_DEG)
            gdf.at[i, "geometry"] = translate(geom, xoff=dx, yoff=dy)
            defects[i] = "jitter_small"
            mask[i] = True
        elif subtype == "jitter_large":
            dx = rng.normal(0, 1000 * METER_DEG)
            dy = rng.normal(0, 1000 * METER_DEG)
            gdf.at[i, "geometry"] = translate(geom, xoff=dx, yoff=dy)
            defects[i] = "jitter_large"
            mask[i] = True
        elif subtype == "coord_swap":
            gdf.at[i, "geometry"] = _swap_geom(geom)
            defects[i] = "coord_swap"
            mask[i] = True
        elif subtype == "out_of_bounds":
            c = geom.centroid
            gdf.at[i, "geometry"] = Point(c.x + 500, c.y + 500)
            defects[i] = "out_of_bounds"
            mask[i] = True
        else:
            choice = rng.integers(0, 4)
            if choice == 0:
                dx = rng.normal(0, 10 * METER_DEG)
                dy = rng.normal(0, 10 * METER_DEG)
                gdf.at[i, "geometry"] = translate(geom, xoff=dx, yoff=dy)
                defects[i] = "jitter_small"
            elif choice == 1:
                dx = rng.normal(0, 1000 * METER_DEG)
                dy = rng.normal(0, 1000 * METER_DEG)
                gdf.at[i, "geometry"] = translate(geom, xoff=dx, yoff=dy)
                defects[i] = "jitter_large"
            elif choice == 2:
                gdf.at[i, "geometry"] = _swap_geom(geom)
                defects[i] = "coord_swap"
            else:
                c = geom.centroid
                gdf.at[i, "geometry"] = Point(c.x + 500, c.y + 500)
                defects[i] = "out_of_bounds"
            mask[i] = True

    if subtype is not None and not mask.any():
        raise UnsupportedSubtypeError(
            f"positional_accuracy/{subtype}: no rows could be polluted on '{bundle.name}'"
        )

    polluted = replace(bundle, gdf=gdf)
    return PollutionResult(
        dimension="positional_accuracy",
        reference=bundle,
        polluted=polluted,
        mask=mask,
        defect_types=defects,
    )
