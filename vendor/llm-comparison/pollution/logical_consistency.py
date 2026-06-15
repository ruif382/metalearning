"""Logical consistency pollution.

Defect subtypes:
  - duplicate_id:       two features share an ID
  - self_intersection:  geometry is a bowtie polygon / crossing line
  - degenerate_geom:    LineString with one point / zero-area polygon
  - invalid_combo:      oneway=yes but highway=footway, etc. (domain rule)
"""

from dataclasses import replace
from typing import List, Optional

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from datasets.base import DatasetBundle
from pollution.base import PollutionResult, UnsupportedSubtypeError, _pick_targets


def _apply_duplicate_id(gdf, i, n, bundle):
    if n <= 1:
        return False
    donor = (i + 1) % n
    gdf.at[i, bundle.id_col] = gdf.at[donor, bundle.id_col]
    return True


def _apply_self_intersection(gdf, i, geom):
    if geom is None:
        return False
    if geom.geom_type == "Polygon":
        x, y = geom.centroid.x, geom.centroid.y
        gdf.at[i, "geometry"] = Polygon([(x, y), (x + 1, y + 1), (x + 1, y), (x, y + 1)])
        return True
    if geom.geom_type == "LineString":
        coords = list(geom.coords)
        if len(coords) >= 2:
            gdf.at[i, "geometry"] = LineString([coords[0], coords[-1], coords[1], coords[0]])
            return True
    return False


def _apply_degenerate(gdf, i, geom):
    if geom is None:
        return False
    if geom.geom_type == "LineString":
        p = Point(geom.coords[0])
        gdf.at[i, "geometry"] = LineString([p.coords[0], p.coords[0]])
        return True
    if geom.geom_type == "Polygon":
        c = geom.centroid
        gdf.at[i, "geometry"] = Polygon([(c.x, c.y)] * 3)
        return True
    return False


def _apply_invalid_combo(gdf, i):
    if "oneway" in gdf.columns and "highway" in gdf.columns:
        gdf.at[i, "oneway"] = "yes"
        gdf.at[i, "highway"] = "footway"
        return True
    if "passenger_count" in gdf.columns and "trip_distance" in gdf.columns:
        gdf.at[i, "passenger_count"] = 0
        gdf.at[i, "trip_distance"] = 50.0
        return True
    if "population" in gdf.columns and "feature_class" in gdf.columns:
        gdf.at[i, "feature_class"] = "H"
        gdf.at[i, "population"] = 1_000_000
        return True
    return False


def apply(
    bundle: DatasetBundle,
    rate: float,
    seed: int,
    subtype: Optional[str] = None,
) -> PollutionResult:
    gdf = bundle.gdf.copy()
    n = len(gdf)
    targets = _pick_targets(n, rate, seed)
    rng = np.random.default_rng(seed + 2)

    mask = np.zeros(n, dtype=bool)
    defects: List[Optional[str]] = [None] * n

    if subtype == "invalid_combo":
        if not (
            ("oneway" in gdf.columns and "highway" in gdf.columns)
            or ("passenger_count" in gdf.columns and "trip_distance" in gdf.columns)
            or ("population" in gdf.columns and "feature_class" in gdf.columns)
        ):
            raise UnsupportedSubtypeError(
                f"logical_consistency/invalid_combo: '{bundle.name}' has no recognized domain-rule columns"
            )

    for i in targets:
        geom = gdf.at[i, "geometry"] if "geometry" in gdf.columns else None
        applied = False

        if subtype == "duplicate_id":
            applied = _apply_duplicate_id(gdf, i, n, bundle)
            if applied:
                defects[i] = "duplicate_id"
        elif subtype == "self_intersection":
            applied = _apply_self_intersection(gdf, i, geom)
            if applied:
                defects[i] = "self_intersection"
        elif subtype == "degenerate_geom":
            applied = _apply_degenerate(gdf, i, geom)
            if applied:
                defects[i] = "degenerate_geom"
        elif subtype == "invalid_combo":
            applied = _apply_invalid_combo(gdf, i)
            if applied:
                defects[i] = "invalid_combo"
        else:
            choice = rng.integers(0, 4)
            if choice == 0:
                applied = _apply_duplicate_id(gdf, i, n, bundle)
                if applied:
                    defects[i] = "duplicate_id"
            elif choice == 1:
                applied = _apply_self_intersection(gdf, i, geom)
                if applied:
                    defects[i] = "self_intersection"
            elif choice == 2:
                applied = _apply_degenerate(gdf, i, geom)
                if applied:
                    defects[i] = "degenerate_geom"
            else:
                applied = _apply_invalid_combo(gdf, i)
                if applied:
                    defects[i] = "invalid_combo"

        if applied:
            mask[i] = True

    if subtype is not None and not mask.any():
        raise UnsupportedSubtypeError(
            f"logical_consistency/{subtype}: no rows could be polluted on '{bundle.name}'"
        )

    polluted = replace(bundle, gdf=gdf)
    return PollutionResult(
        dimension="logical_consistency",
        reference=bundle,
        polluted=polluted,
        mask=mask,
        defect_types=defects,
    )
