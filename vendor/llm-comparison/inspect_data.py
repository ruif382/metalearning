"""Inspect a single (dataset, dimension) cell: show clean vs polluted rows.

Uses the same seed / sample-size / pollution-rate as the experiment, so the
rows printed here are exactly what the LLM was asked to judge.

Examples:
    python inspect_data.py --dataset geonames --dimension completeness
    python inspect_data.py --dataset natural_earth --dimension positional_accuracy --only-corrupt
    python inspect_data.py --dataset natural_earth --dimension completeness --model phi3.5:3.8b
    python inspect_data.py --dataset natural_earth --dimension completeness --model all
    python inspect_data.py --dataset osm_portugal --dimension thematic_accuracy \
        --sample-size 30 --save results/inspect
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from config import DATA_DIR, RESULTS_DIR, ExperimentConfig
from datasets import load_dataset
from pollution import pollute


def _fmt_geom(g):
    if g is None:
        return "<NULL>"
    s = g.wkt
    return s if len(s) <= 80 else s[:77] + "..."


def _row_view(gdf, i):
    row = gdf.iloc[i].to_dict()
    row["geometry"] = _fmt_geom(row.get("geometry"))
    return row


def diff_row(ref_row, pol_row):
    """Return {col: (before, after)} for cols that changed."""
    changed = {}
    keys = set(ref_row) | set(pol_row)
    for k in keys:
        a, b = ref_row.get(k), pol_row.get(k)
        if _is_different(a, b):
            changed[k] = (a, b)
    return changed


def _is_different(a, b):
    # Treat NaN == NaN, None == None
    if a is None and b is None:
        return False
    try:
        if pd.isna(a) and pd.isna(b):
            return False
    except (TypeError, ValueError):
        pass
    return a != b


def _load_predictions(dataset: str, dimension: str, requested_models):
    """Return {model: {id: prediction_dict}} for models present in raw.json."""
    raw_path = Path(RESULTS_DIR) / "raw.json"
    if not raw_path.exists():
        print(f"# WARN: {raw_path} not found — no predictions to compare against")
        return {}
    raw = json.loads(raw_path.read_text())

    available = [
        key.split("|")[0]
        for key in raw
        if key.endswith(f"|{dataset}|{dimension}")
    ]
    if not available:
        print(f"# WARN: no cells in raw.json for {dataset}/{dimension}")
        return {}

    if requested_models == ["all"]:
        models = available
    else:
        models = []
        for m in requested_models:
            if m in available:
                models.append(m)
            else:
                print(f"# WARN: no cell for model {m} on {dataset}/{dimension} "
                      f"(available: {available})")
    if not models:
        return {}

    out = {}
    for m in models:
        cell = raw[f"{m}|{dataset}|{dimension}"]
        out[m] = {p["id"]: p for p in (cell.get("predictions") or []) if p}
    return out


def _summarize(model: str, gt_mask, gt_subtypes, preds_by_id, ids):
    tp = fp = fn = tn = 0
    subtype_correct = subtype_total = 0
    wrong_ids = []
    for i, rid in enumerate(ids):
        truth = bool(gt_mask[i])
        p = preds_by_id.get(str(rid))
        pred = bool(p["is_defective"]) if p else False
        if truth and pred:
            tp += 1
            if p and p.get("defect_type") == gt_subtypes[i]:
                subtype_correct += 1
            subtype_total += 1
        elif truth and not pred:
            fn += 1
            wrong_ids.append((rid, "FN"))
        elif not truth and pred:
            fp += 1
            wrong_ids.append((rid, "FP"))
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    sub_acc = subtype_correct / subtype_total if subtype_total else 0.0
    print(f"\n=== {model}  confusion ===")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"  precision={prec:.3f}  recall={rec:.3f}  f1={f1:.3f}  subtype_acc={sub_acc:.3f}")
    if wrong_ids:
        print(f"  wrong rows: {wrong_ids}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True,
                   choices=["osm_portugal", "natural_earth", "nyc_taxi", "ais", "geonames"])
    p.add_argument("--dimension", required=True,
                   choices=["completeness", "logical_consistency", "positional_accuracy",
                            "temporal_quality", "thematic_accuracy"])
    p.add_argument("--sample-size", type=int, default=30,
                   help="features to sample (default: 30, matches in-flight run)")
    p.add_argument("--pollution-rate", type=float, default=None,
                   help="override pollution rate (default: from config)")
    p.add_argument("--seed", type=int, default=None,
                   help="override seed (default: from config)")
    p.add_argument("--only-corrupt", action="store_true",
                   help="only show the rows that were polluted")
    p.add_argument("--model", nargs="*", default=None,
                   help="compare LLM predictions from results/raw.json. "
                        "Pass one or more model names, or 'all' for every model with a cell.")
    p.add_argument("--only-wrong", action="store_true",
                   help="with --model, only show rows where the model disagreed with ground truth")
    p.add_argument("--save", metavar="PREFIX",
                   help="save CSVs: <PREFIX>_clean.csv, <PREFIX>_polluted.csv, <PREFIX>_diff.csv")
    args = p.parse_args()

    cfg = ExperimentConfig()
    rate = args.pollution_rate if args.pollution_rate is not None else cfg.pollution_rate
    seed = args.seed if args.seed is not None else cfg.seed

    print(f"# Dataset:    {args.dataset}")
    print(f"# Dimension:  {args.dimension}")
    print(f"# Sample:     {args.sample_size}  rate={rate}  seed={seed}")
    print()

    bundle = load_dataset(args.dataset, DATA_DIR)
    src = "real file" if any(Path(DATA_DIR).glob(f"**/*{args.dataset}*")) else "synthetic fallback"
    print(f"# Source:     {src}")
    print(f"# id_col:     {bundle.id_col}")
    print(f"# required:   {bundle.required_cols}")
    print(f"# thematic:   {bundle.thematic_cols}   vocab={list(bundle.thematic_vocab)}")
    print(f"# temporal:   {bundle.temporal_cols}")
    print(f"# total rows in loader: {len(bundle.gdf)}")
    print()

    bundle = bundle.sample(args.sample_size, seed=seed)
    result = pollute(args.dimension, bundle, rate=rate, seed=seed)

    ref_gdf = result.reference.gdf.reset_index(drop=True)
    pol_gdf = result.polluted.gdf.reset_index(drop=True)
    id_col = result.polluted.id_col

    n_corr = int(result.mask.sum())
    print(f"# {n_corr} / {len(pol_gdf)} rows corrupted")
    subtype_counts = pd.Series([d for d in result.defect_types if d]).value_counts().to_dict()
    print(f"# defect subtypes: {subtype_counts}")

    preds_by_model = _load_predictions(args.dataset, args.dimension, args.model) if args.model else {}
    if preds_by_model:
        print(f"# comparing against predictions from: {list(preds_by_model)}")
    print()

    diff_rows = []
    ids = [_row_view(ref_gdf, i)[id_col] for i in range(len(pol_gdf))]

    for i in range(len(pol_gdf)):
        corrupt = bool(result.mask[i])
        rid = ids[i]

        row_preds = {m: preds.get(str(rid)) for m, preds in preds_by_model.items()}
        any_wrong = any(
            bool(p["is_defective"]) != corrupt if p else corrupt
            for p in row_preds.values()
        ) if row_preds else False
        if args.only_corrupt and not corrupt:
            continue
        if args.only_wrong and preds_by_model and not any_wrong:
            continue

        ref = _row_view(ref_gdf, i)
        pol = _row_view(pol_gdf, i)
        changes = diff_row(ref, pol)
        tag = f"[BAD: {result.defect_types[i]}]" if corrupt else "[ OK ]"
        print(f"--- row {i:>3}  id={rid}  {tag}")
        if corrupt and changes:
            for col, (before, after) in changes.items():
                print(f"    {col}:  {before!r}  ->  {after!r}")
        elif corrupt:
            print("    (mask says corrupt but no diff detected — check polluter)")
        else:
            preview = {k: pol[k] for k in list(pol)[:4]}
            print(f"    {preview}")

        for m, p in row_preds.items():
            if p is None:
                print(f"    [{m}] (no prediction for this id)")
                continue
            pred_def = bool(p["is_defective"])
            mark = "OK " if pred_def == corrupt else "!! "
            print(f"    [{m}] {mark}pred is_defective={pred_def}  "
                  f"defect_type={p.get('defect_type')!r}  "
                  f"expl={str(p.get('explanation', ''))[:60]!r}")

        diff_rows.append({
            "idx": i,
            "id": rid,
            "is_defective": corrupt,
            "defect_type": result.defect_types[i],
            "changes": {k: {"before": v[0], "after": v[1]} for k, v in changes.items()},
            **{f"pred_{m}_is_defective": (bool(p["is_defective"]) if p else None)
               for m, p in row_preds.items()},
            **{f"pred_{m}_defect_type": (p.get("defect_type") if p else None)
               for m, p in row_preds.items()},
        })

    for m, preds in preds_by_model.items():
        _summarize(m, result.mask, result.defect_types, preds, ids)

    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        ref_gdf.drop(columns=["geometry"], errors="ignore").assign(
            geometry=ref_gdf["geometry"].apply(_fmt_geom)
        ).to_csv(f"{out}_clean.csv", index=False)
        pol_gdf.drop(columns=["geometry"], errors="ignore").assign(
            geometry=pol_gdf["geometry"].apply(_fmt_geom),
            _is_defective=result.mask,
            _defect_type=result.defect_types,
        ).to_csv(f"{out}_polluted.csv", index=False)
        pd.DataFrame(diff_rows).to_csv(f"{out}_diff.csv", index=False)
        print()
        print(f"# wrote {out}_clean.csv, {out}_polluted.csv, {out}_diff.csv")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
