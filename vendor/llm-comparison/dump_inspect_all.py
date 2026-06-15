"""Dump clean/polluted/diff CSVs for every (dataset, dimension) pair.

Writes to results/inspect/<dataset>/<dimension>/{clean,polluted,diff}.csv
using the same seed / sample-size / pollution-rate as the experiment.
"""

import sys
from pathlib import Path

import pandas as pd

from config import DATA_DIR, DATASETS, DIMENSIONS, ExperimentConfig
from datasets import load_dataset
from pollution import pollute
from inspect_data import _fmt_geom, diff_row, _row_view


def dump_pair(dataset: str, dimension: str, cfg: ExperimentConfig, out_root: Path):
    bundle = load_dataset(dataset, DATA_DIR).sample(cfg.sample_size, seed=cfg.seed)
    result = pollute(dimension, bundle, rate=cfg.pollution_rate, seed=cfg.seed)
    ref_gdf = result.reference.gdf.reset_index(drop=True)
    pol_gdf = result.polluted.gdf.reset_index(drop=True)
    id_col = result.polluted.id_col

    diff_rows = []
    for i in range(len(pol_gdf)):
        corrupt = bool(result.mask[i])
        ref = _row_view(ref_gdf, i)
        pol = _row_view(pol_gdf, i)
        changes = diff_row(ref, pol) if corrupt else {}
        diff_rows.append({
            "idx": i,
            "id": ref[id_col],
            "is_defective": corrupt,
            "defect_type": result.defect_types[i],
            "changes": {k: {"before": v[0], "after": v[1]} for k, v in changes.items()},
        })

    out = out_root / dataset / dimension
    out.mkdir(parents=True, exist_ok=True)

    ref_gdf.drop(columns=["geometry"], errors="ignore").assign(
        geometry=ref_gdf["geometry"].apply(_fmt_geom)
    ).to_csv(out / "clean.csv", index=False)

    pol_gdf.drop(columns=["geometry"], errors="ignore").assign(
        geometry=pol_gdf["geometry"].apply(_fmt_geom),
        _is_defective=result.mask,
        _defect_type=result.defect_types,
    ).to_csv(out / "polluted.csv", index=False)

    pd.DataFrame(diff_rows).to_csv(out / "diff.csv", index=False)

    n_corr = int(result.mask.sum())
    subtypes = pd.Series([d for d in result.defect_types if d]).value_counts().to_dict()
    return n_corr, len(pol_gdf), subtypes


def main():
    cfg = ExperimentConfig()
    # Default runner used sample_size=30 (the 2x5x5 in-flight run). Override here
    # to keep inspection aligned with the cells already in raw.json.
    cfg.sample_size = 30

    out_root = Path("results/inspect")
    out_root.mkdir(parents=True, exist_ok=True)

    summary = []
    for ds in DATASETS:
        for dim in DIMENSIONS:
            try:
                n_corr, n_total, subtypes = dump_pair(ds, dim, cfg, out_root)
                summary.append({
                    "dataset": ds, "dimension": dim,
                    "n_corrupt": n_corr, "n_total": n_total,
                    "subtypes": subtypes,
                })
                print(f"{ds:>14} / {dim:<22}  {n_corr:>2}/{n_total}  {subtypes}")
            except Exception as e:
                print(f"{ds:>14} / {dim:<22}  ERROR  {e}")
                summary.append({
                    "dataset": ds, "dimension": dim, "error": str(e),
                })

    pd.DataFrame(summary).to_csv(out_root / "summary.csv", index=False)
    print(f"\nWrote {out_root}/summary.csv")
    print(f"Per-pair files: {out_root}/<dataset>/<dimension>/{{clean,polluted,diff}}.csv")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
