"""Thematic accuracy pollution.

Defect subtypes:
  - wrong_class:       label replaced by a different valid label
  - out_of_vocab:      label set to a value outside the vocabulary
  - class_flip:        label swapped with a semantically-opposite partner
"""

from dataclasses import replace
from typing import List, Optional

import numpy as np

from datasets.base import DatasetBundle
from pollution.base import PollutionResult, UnsupportedSubtypeError, _pick_targets

FLIP_PAIRS = {
    "motorway": "footway",
    "footway": "motorway",
    "cargo": "pleasure_craft",
    "pleasure_craft": "cargo",
    "populated_place": "hydrographic",
    "hydrographic": "populated_place",
    "credit_card": "no_charge",
    "no_charge": "credit_card",
    "State": "District",
    "District": "State",
}


def apply(
    bundle: DatasetBundle,
    rate: float,
    seed: int,
    subtype: Optional[str] = None,
) -> PollutionResult:
    gdf = bundle.gdf.copy()
    n = len(gdf)

    if not bundle.thematic_cols:
        if subtype is not None:
            raise UnsupportedSubtypeError(
                f"thematic_accuracy/{subtype}: '{bundle.name}' has no thematic columns"
            )
        return PollutionResult(
            dimension="thematic_accuracy",
            reference=bundle,
            polluted=replace(bundle, gdf=gdf),
            mask=np.zeros(n, dtype=bool),
            defect_types=[None] * n,
        )

    col = bundle.thematic_cols[0]
    vocab = bundle.thematic_vocab.get(col, [])

    if subtype == "wrong_class" and not vocab:
        raise UnsupportedSubtypeError(
            f"thematic_accuracy/wrong_class: '{bundle.name}' has no thematic vocabulary"
        )

    targets = _pick_targets(n, rate, seed)
    rng = np.random.default_rng(seed + 5)

    mask = np.zeros(n, dtype=bool)
    defects: List[Optional[str]] = [None] * n

    for i in targets:
        original = gdf.at[i, col]

        if subtype == "wrong_class":
            pool = [v for v in vocab if v != original]
            if pool:
                gdf.at[i, col] = rng.choice(pool)
                defects[i] = "wrong_class"
                mask[i] = True
        elif subtype == "out_of_vocab":
            gdf.at[i, col] = "__INVALID_CATEGORY__"
            defects[i] = "out_of_vocab"
            mask[i] = True
        elif subtype == "class_flip":
            flipped = FLIP_PAIRS.get(str(original))
            if flipped:
                gdf.at[i, col] = flipped
                defects[i] = "class_flip"
                mask[i] = True
        else:
            choice = rng.integers(0, 3)
            if choice == 0 and vocab:
                pool = [v for v in vocab if v != original]
                if pool:
                    gdf.at[i, col] = rng.choice(pool)
                    defects[i] = "wrong_class"
                    mask[i] = True
            elif choice == 1:
                gdf.at[i, col] = "__INVALID_CATEGORY__"
                defects[i] = "out_of_vocab"
                mask[i] = True
            else:
                flipped = FLIP_PAIRS.get(str(original))
                if flipped:
                    gdf.at[i, col] = flipped
                    defects[i] = "class_flip"
                    mask[i] = True
                elif vocab:
                    pool = [v for v in vocab if v != original]
                    if pool:
                        gdf.at[i, col] = rng.choice(pool)
                        defects[i] = "wrong_class"
                        mask[i] = True

    if subtype is not None and not mask.any():
        raise UnsupportedSubtypeError(
            f"thematic_accuracy/{subtype}: no rows could be polluted on '{bundle.name}'"
        )

    polluted = replace(bundle, gdf=gdf)
    return PollutionResult(
        dimension="thematic_accuracy",
        reference=bundle,
        polluted=polluted,
        mask=mask,
        defect_types=defects,
    )
