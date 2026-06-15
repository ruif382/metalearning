"""Per-dimension system prompts and batch formatter.

The LLM always receives:
  - A system prompt describing *one* quality dimension
  - A JSON array of features

It must return a JSON array aligned 1:1 with the inputs:
  [{"id": ..., "is_defective": bool, "defect_type": "...", "severity": 1-5, "explanation": "..."}]
"""

import json
from typing import Dict, List

import pandas as pd
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from datasets.base import DatasetBundle

_COMMON_TAIL = """
Respond ONLY with a JSON object of the form:
{"results": [ {per-feature-judgment}, ... ]}

The "results" array MUST have one entry PER INPUT FEATURE, in the same order,
and MUST include EVERY feature (even clean ones — set "is_defective": false).
Schema per entry:
{
  "id": string,                    // must equal the input feature's __id__
  "is_defective": boolean,
  "defect_type": string,           // one of the defect subtypes listed above, or "none"
  "severity": integer,             // 1=info .. 5=critical
  "explanation": string            // max 120 chars
}
Do not include markdown, comments, or extra keys.
"""

PROMPTS: Dict[str, str] = {
    "completeness": (
        "You are a geospatial data quality auditor. For each feature, judge whether "
        "it has a COMPLETENESS defect: a required attribute or geometry is missing/null. "
        "Defect subtypes: missing_geometry, null_required_attr, none." + _COMMON_TAIL
    ),
    "logical_consistency": (
        "You are a geospatial data quality auditor. For each feature, judge whether "
        "it has a LOGICAL CONSISTENCY defect: geometry self-intersection or degeneracy, "
        "duplicate identifier with another feature in the same batch, or an attribute "
        "combination that violates a domain rule (e.g. motorway + oneway=no is OK, but "
        "footway + oneway=yes is suspicious). "
        "Defect subtypes: duplicate_id, self_intersection, degenerate_geom, invalid_combo, none."
        + _COMMON_TAIL
    ),
    "positional_accuracy": (
        "You are a geospatial data quality auditor. For each feature, judge whether "
        "it has a POSITIONAL ACCURACY defect: coordinates out of valid range, lon/lat "
        "swapped, or the location is clearly inconsistent with the feature's country/"
        "context (use the expected region given at the top of the batch). "
        "Defect subtypes: out_of_bounds, coord_swap, jitter_large, jitter_small, none."
        + _COMMON_TAIL
    ),
    "temporal_quality": (
        "You are a geospatial data quality auditor. For each feature, judge whether "
        "it has a TEMPORAL QUALITY defect: timestamp null, in the far future, "
        "inconsistent ordering (dropoff before pickup), or an implausible gap. "
        "Defect subtypes: null_timestamp, future_timestamp, out_of_order, huge_gap, none."
        + _COMMON_TAIL
    ),
    "thematic_accuracy": (
        "You are a geospatial data quality auditor. For each feature, judge whether "
        "it has a THEMATIC ACCURACY defect: the class label is out-of-vocabulary, "
        "or clearly incompatible with the other attributes/geometry (e.g. a 1 km-long "
        "LineString classified as 'footway'). The valid vocabulary is given below. "
        "Defect subtypes: out_of_vocab, wrong_class, class_flip, none." + _COMMON_TAIL
    ),
}


def _geom_brief(geom: BaseGeometry | None) -> dict | None:
    if geom is None:
        return None
    try:
        gj = mapping(geom)
    except Exception:
        return {"type": "invalid"}
    # Truncate coordinates to keep prompts small
    def trunc(coords, depth=0):
        if isinstance(coords, (list, tuple)):
            if coords and isinstance(coords[0], (int, float)):
                return [round(float(c), 6) for c in coords]
            return [trunc(x) for x in coords]
        return coords
    gj["coordinates"] = trunc(gj.get("coordinates"))
    return gj


def feature_to_dict(row: pd.Series, id_col: str) -> dict:
    out = {}
    for k, v in row.items():
        if k == "geometry":
            out["geometry"] = _geom_brief(v)
        elif isinstance(v, pd.Timestamp):
            out[k] = None if pd.isna(v) else v.isoformat()
        elif pd.isna(v) if not isinstance(v, (list, dict)) else False:
            out[k] = None
        else:
            out[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
    out["__id__"] = str(row[id_col])
    return out


def build_batch_message(
    dimension: str,
    bundle: DatasetBundle,
    batch_rows: List[pd.Series],
) -> tuple[str, str]:
    """Return (system_prompt, user_content) for one batch."""
    system = PROMPTS[dimension]

    context = {
        "dataset": bundle.name,
        "description": bundle.description,
        "expected_crs": bundle.crs,
        "id_field": "__id__",
    }
    if dimension == "thematic_accuracy" and bundle.thematic_cols:
        col = bundle.thematic_cols[0]
        context["thematic_field"] = col
        context["valid_vocabulary"] = bundle.thematic_vocab.get(col, [])
    if dimension == "positional_accuracy":
        context["hint"] = "Coordinates should be in degrees (lon, lat). Flag obvious outliers."

    features = [feature_to_dict(r, bundle.id_col) for r in batch_rows]
    user = json.dumps({"context": context, "features": features}, default=str)
    return system, user


def parse_llm_output(text: str, batch_rows: List[pd.Series], id_col: str) -> List[dict]:
    """Parse LLM response into one judgment per row. Falls back to 'no defect' on parse failure."""
    text = text.strip()
    # Strip markdown fences
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.rsplit("```", 1)[0]
    text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
        for opener, closer in (("{", "}"), ("[", "]")):
            s, e = text.find(opener), text.rfind(closer)
            if s >= 0 and e > s:
                try:
                    data = json.loads(text[s : e + 1])
                    break
                except json.JSONDecodeError:
                    continue

    items: list = []
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        if isinstance(data.get("results"), list):
            items = data["results"]
        elif "id" in data:
            items = [data]

    by_id: dict[str, dict] = {}
    # Fallback: if exactly one item + one row, align by position
    if len(items) == 1 and len(batch_rows) == 1:
        by_id[str(batch_rows[0][id_col])] = items[0]
    else:
        for item in items:
            if isinstance(item, dict) and "id" in item:
                by_id[str(item["id"])] = item
        # Positional fallback if IDs don't match
        if not by_id and len(items) == len(batch_rows):
            for r, item in zip(batch_rows, items):
                if isinstance(item, dict):
                    by_id[str(r[id_col])] = item

    results: List[dict] = []
    for r in batch_rows:
        rid = str(r[id_col])
        item = by_id.get(rid)
        if item is None:
            results.append({
                "id": rid, "is_defective": False, "defect_type": "none",
                "severity": 1, "explanation": "parse_failed_or_missing",
            })
        else:
            results.append({
                "id": rid,
                "is_defective": bool(item.get("is_defective", False)),
                "defect_type": str(item.get("defect_type", "none")),
                "severity": int(item.get("severity", 1)) if str(item.get("severity", 1)).isdigit() else 1,
                "explanation": str(item.get("explanation", ""))[:200],
            })
    return results
