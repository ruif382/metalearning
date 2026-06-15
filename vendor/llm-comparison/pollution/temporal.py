"""Temporal quality pollution.

Defect subtypes:
  - future_timestamp:   date far in the future
  - out_of_order:       dropoff before pickup (or timestamp before predecessor)
  - huge_gap:           value shifted +365 days
  - null_timestamp:     timestamp null
"""

from dataclasses import replace
from typing import List, Optional

import numpy as np
import pandas as pd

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

    if not bundle.temporal_cols:
        if subtype is not None:
            raise UnsupportedSubtypeError(
                f"temporal_quality/{subtype}: '{bundle.name}' has no temporal columns"
            )
        return PollutionResult(
            dimension="temporal_quality",
            reference=bundle,
            polluted=replace(bundle, gdf=gdf),
            mask=np.zeros(n, dtype=bool),
            defect_types=[None] * n,
        )

    primary = bundle.temporal_cols[0]
    secondary = bundle.temporal_cols[1] if len(bundle.temporal_cols) > 1 else None

    if subtype == "out_of_order" and secondary is None:
        raise UnsupportedSubtypeError(
            f"temporal_quality/out_of_order: '{bundle.name}' has only one temporal column"
        )

    targets = _pick_targets(n, rate, seed)
    rng = np.random.default_rng(seed + 4)

    mask = np.zeros(n, dtype=bool)
    defects: List[Optional[str]] = [None] * n

    for i in targets:
        if subtype == "future_timestamp":
            gdf.at[i, primary] = pd.Timestamp("2099-12-31T23:59:59")
            defects[i] = "future_timestamp"
            mask[i] = True
        elif subtype == "out_of_order":
            pick = gdf.at[i, primary]
            drop = gdf.at[i, secondary]
            if pd.notna(pick) and pd.notna(drop):
                gdf.at[i, secondary] = pick - pd.Timedelta(hours=1)
                defects[i] = "out_of_order"
                mask[i] = True
        elif subtype == "huge_gap":
            val = gdf.at[i, primary]
            if pd.notna(val):
                gdf.at[i, primary] = pd.Timestamp(val) + pd.Timedelta(days=365)
                defects[i] = "huge_gap"
                mask[i] = True
        elif subtype == "null_timestamp":
            gdf.at[i, primary] = pd.NaT
            defects[i] = "null_timestamp"
            mask[i] = True
        else:
            choice = rng.integers(0, 4)
            if choice == 0:
                gdf.at[i, primary] = pd.Timestamp("2099-12-31T23:59:59")
                defects[i] = "future_timestamp"
            elif choice == 1 and secondary is not None:
                pick = gdf.at[i, primary]
                drop = gdf.at[i, secondary]
                if pd.notna(pick) and pd.notna(drop):
                    gdf.at[i, secondary] = pick - pd.Timedelta(hours=1)
                    defects[i] = "out_of_order"
                else:
                    gdf.at[i, primary] = pd.Timestamp("2099-12-31T23:59:59")
                    defects[i] = "future_timestamp"
            elif choice == 2:
                val = gdf.at[i, primary]
                if pd.notna(val):
                    gdf.at[i, primary] = pd.Timestamp(val) + pd.Timedelta(days=365)
                    defects[i] = "huge_gap"
                else:
                    gdf.at[i, primary] = pd.Timestamp("2099-12-31T23:59:59")
                    defects[i] = "future_timestamp"
            else:
                gdf.at[i, primary] = pd.NaT
                defects[i] = "null_timestamp"
            mask[i] = True

    if subtype is not None and not mask.any():
        raise UnsupportedSubtypeError(
            f"temporal_quality/{subtype}: no rows could be polluted on '{bundle.name}'"
        )

    polluted = replace(bundle, gdf=gdf)
    return PollutionResult(
        dimension="temporal_quality",
        reference=bundle,
        polluted=polluted,
        mask=mask,
        defect_types=defects,
    )
