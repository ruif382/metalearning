"""Pollution dispatcher and result container.

Every polluter takes a DatasetBundle and returns a PollutionResult with:
  - polluted:  a copy of the GeoDataFrame with corrupted rows
  - mask:      ndarray[bool] of shape (len,) — True = this row is corrupted
  - defect_types: list[str|None] — per-row defect subtype (None if clean)
  - dimension: the quality dimension we corrupted
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from datasets.base import DatasetBundle


SUBTYPES_BY_DIMENSION = {
    "completeness": ["missing_geometry", "null_required_attr"],
    "logical_consistency": ["duplicate_id", "self_intersection", "degenerate_geom", "invalid_combo"],
    "positional_accuracy": ["jitter_small", "jitter_large", "coord_swap", "out_of_bounds"],
    "temporal_quality": ["null_timestamp", "future_timestamp", "out_of_order", "huge_gap"],
    "thematic_accuracy": ["out_of_vocab", "wrong_class", "class_flip"],
}


class UnsupportedSubtypeError(Exception):
    """Raised when a (dimension, subtype) combination cannot be applied to a bundle.

    e.g. null_required_attr on a dataset with no required non-geometry columns,
    or out_of_order on a dataset with no temporal columns.
    """


@dataclass
class PollutionResult:
    dimension: str
    reference: DatasetBundle
    polluted: DatasetBundle
    mask: np.ndarray
    defect_types: List[Optional[str]]

    @property
    def n_corrupted(self) -> int:
        return int(self.mask.sum())


def pollute(
    dimension: str,
    bundle: DatasetBundle,
    rate: float = 0.2,
    seed: int = 42,
    subtype: Optional[str] = None,
) -> PollutionResult:
    from pollution import completeness, logical_consistency, positional, temporal, thematic

    polluters = {
        "completeness": completeness.apply,
        "logical_consistency": logical_consistency.apply,
        "positional_accuracy": positional.apply,
        "temporal_quality": temporal.apply,
        "thematic_accuracy": thematic.apply,
    }
    if dimension not in polluters:
        raise ValueError(f"Unknown dimension: {dimension}")
    if subtype is not None:
        allowed = SUBTYPES_BY_DIMENSION.get(dimension, [])
        if subtype not in allowed:
            raise ValueError(
                f"Unknown subtype '{subtype}' for dimension '{dimension}'. "
                f"Allowed: {allowed}"
            )
    return polluters[dimension](bundle, rate=rate, seed=seed, subtype=subtype)


def _pick_targets(n: int, rate: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = max(1, int(round(n * rate)))
    return rng.choice(n, size=k, replace=False)
