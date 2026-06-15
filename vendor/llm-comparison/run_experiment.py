"""Main experiment orchestrator.

Standard mode — for each (model, dataset, dimension) cell:
  1. Load reference dataset, sample N features
  2. Pollute according to dimension
  3. Batch the polluted dataset, send to LLM
  4. Parse responses, compute metrics
  5. Checkpoint to results/raw.json after every cell (resumable)

Metalearning mode (--metalearning):
  Pre-generation phase pollutes once per (base, dimension, subtype) and
  persists the result under data/synthetic/{base}_{subtype}_{dimension}/.
  The matrix axes collapse to (model x synthetic_dataset); the dimension
  is recovered from each synthetic dataset's metadata.

Usage:
    python run_experiment.py                # full matrix (standard mode)
    python run_experiment.py --models llama3.1:8b qwen2.5:7b
    python run_experiment.py --datasets osm_portugal --dimensions completeness
    python run_experiment.py --sample-size 50   # smoke test
    python run_experiment.py --metalearning --datasets osm_delaware
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

from tqdm import tqdm

from config import DATA_DIR, RESULTS_DIR, ExperimentConfig
from datasets import load_dataset
from datasets import synthetic as synthetic_io
from evaluation import ResultsMatrix, evaluate_predictions
from llm import OllamaClient
from llm.prompts import build_batch_message, parse_llm_output
from pollution import pollute


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def dump_polluted(result, artifacts_dir: Path):
    """Write the polluted GeoDataFrame plus ground truth alongside the run."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    gdf = result.polluted.gdf.copy()
    gdf["_gt_is_defective"] = result.mask.tolist()
    gdf["_gt_defect_subtype"] = result.defect_types

    csv_cols = [c for c in gdf.columns if c != "geometry"]
    gdf[csv_cols].assign(_geom_wkt=gdf["geometry"].astype(str)) \
        .to_csv(artifacts_dir / "polluted.csv", index=False)

    try:
        out = gdf.copy()
        if out.crs is None:
            out.set_crs("EPSG:4326", inplace=True)
        out.to_file(artifacts_dir / "polluted.geojson", driver="GeoJSON")
    except Exception as e:
        (artifacts_dir / "polluted_geojson_error.txt").write_text(str(e))


def iter_batches(rows, batch_size: int):
    for i in range(0, len(rows), batch_size):
        yield i, rows[i : i + batch_size]


def _run_llm_loop(model: str, dimension: str, bundle, mask, defect_types, cfg, batches_dir):
    """Common LLM loop shared by standard and synthetic cells."""
    client = OllamaClient(
        model=model,
        base_url=cfg.ollama_base_url,
        timeout=cfg.request_timeout_s,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
    )

    predictions = [None] * len(bundle.gdf)
    latencies = []
    parse_failures = 0

    rows = [row for _, row in bundle.gdf.iterrows()]
    id_col = bundle.id_col

    for start, batch in iter_batches(rows, cfg.batch_size):
        system, user = build_batch_message(dimension, bundle, batch)
        resp = client.chat(system, user)
        latencies.append(resp.latency_s)

        if batches_dir is not None:
            (batches_dir / f"batch_{start:04d}.json").write_text(json.dumps({
                "row_range": [start, start + len(batch)],
                "system": system,
                "user": json.loads(user),
                "response_text": resp.text,
                "response_error": resp.error,
                "latency_s": resp.latency_s,
            }, indent=2, default=str))

        if resp.error:
            parse_failures += len(batch)
            for j, r in enumerate(batch):
                predictions[start + j] = {
                    "id": str(r[id_col]), "is_defective": False,
                    "defect_type": "none", "severity": 1,
                    "explanation": f"llm_error: {resp.error[:80]}",
                }
            continue

        parsed = parse_llm_output(resp.text, batch, id_col)
        for j, p in enumerate(parsed):
            if p["explanation"] == "parse_failed_or_missing":
                parse_failures += 1
            predictions[start + j] = p

    metrics = evaluate_predictions(
        predictions=predictions,
        ground_truth_mask=mask,
        ground_truth_subtypes=defect_types,
        latencies_s=latencies,
        parse_failures=parse_failures,
    )

    return {
        "predictions": predictions,
        "ground_truth_mask": mask.tolist(),
        "ground_truth_subtypes": defect_types,
        "metrics": metrics.to_dict(),
    }


def run_cell(
    model: str,
    dataset_name: str,
    dimension: str,
    cfg: ExperimentConfig,
    artifacts_dir: Path | None = None,
) -> dict:
    bundle = load_dataset(dataset_name, DATA_DIR)
    bundle = bundle.sample(cfg.sample_size, seed=cfg.seed)
    result = pollute(dimension, bundle, rate=cfg.pollution_rate, seed=cfg.seed)

    if artifacts_dir is not None:
        dump_polluted(result, artifacts_dir)
        batches_dir = artifacts_dir / "batches"
        batches_dir.mkdir(parents=True, exist_ok=True)
    else:
        batches_dir = None

    return _run_llm_loop(
        model=model,
        dimension=dimension,
        bundle=result.polluted,
        mask=result.mask,
        defect_types=result.defect_types,
        cfg=cfg,
        batches_dir=batches_dir,
    )


def _dump_synthetic_artifacts(syn, artifacts_dir: Path) -> None:
    """Write polluted CSV/GeoJSON + ground_truth.csv into the cell artifacts dir."""
    gdf = syn.bundle.gdf.copy()
    gdf["_gt_is_defective"] = syn.mask.tolist()
    gdf["_gt_defect_subtype"] = syn.defect_types

    csv_cols = [c for c in gdf.columns if c != "geometry"]
    gdf[csv_cols].assign(_geom_wkt=gdf["geometry"].astype(str)) \
        .to_csv(artifacts_dir / "polluted.csv", index=False)

    id_col = syn.bundle.id_col
    import pandas as pd  # local import; pandas already a project dep
    pd.DataFrame({
        "__id__": gdf[id_col].astype(str).tolist(),
        "is_defective": syn.mask.tolist(),
        "defect_subtype": [d if d is not None else "" for d in syn.defect_types],
    }).to_csv(artifacts_dir / "ground_truth.csv", index=False)

    try:
        out = gdf.copy()
        if out.crs is None:
            out.set_crs("EPSG:4326", inplace=True)
        out.to_file(artifacts_dir / "polluted.geojson", driver="GeoJSON")
    except Exception as e:
        (artifacts_dir / "polluted_geojson_error.txt").write_text(str(e))


def run_synthetic_cell(
    model: str,
    synthetic_name: str,
    cfg: ExperimentConfig,
    artifacts_dir: Path | None = None,
) -> tuple[dict, str]:
    """Run one (model, synthetic_dataset) cell. Returns (payload, dimension)."""
    syn = synthetic_io.load(synthetic_name, DATA_DIR)

    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        _dump_synthetic_artifacts(syn, artifacts_dir)
        batches_dir = artifacts_dir / "batches"
        batches_dir.mkdir(parents=True, exist_ok=True)
    else:
        batches_dir = None

    payload = _run_llm_loop(
        model=model,
        dimension=syn.dimension,
        bundle=syn.bundle,
        mask=syn.mask,
        defect_types=syn.defect_types,
        cfg=cfg,
        batches_dir=batches_dir,
    )
    payload["synthetic"] = {
        "parent_dataset": syn.parent_dataset,
        "subtype": syn.subtype,
        "dimension": syn.dimension,
        "seed": syn.seed,
        "pollution_rate": syn.pollution_rate,
    }
    return payload, syn.dimension


def materialize_synthetic_datasets(cfg: ExperimentConfig) -> list[str]:
    """Pre-generate one synthetic dataset per (base, dimension). Idempotent.

    Each synthetic dataset mixes the dimension's subtypes (matches the
    metalearning Task convention {base}_{dimension}). Per-row subtype info
    is still recorded in ground_truth.csv.
    """
    names: list[str] = []
    skipped: list[tuple[str, str, str]] = []  # (base, dim, reason)

    for base in cfg.datasets:
        try:
            base_bundle = load_dataset(base, DATA_DIR).sample(cfg.sample_size, seed=cfg.seed)
        except Exception as e:
            print(f"  [skip base] {base}: {e}", file=sys.stderr)
            continue

        for dimension in cfg.dimensions:
            name = f"{base}_{dimension}"
            if synthetic_io.exists(DATA_DIR, name):
                names.append(name)
                continue
            try:
                synthetic_io.materialize(
                    base_bundle, dimension,
                    cfg.pollution_rate, cfg.seed, DATA_DIR,
                )
                names.append(name)
                print(f"  [gen] {name}")
            except Exception as e:
                skipped.append((base, dimension, repr(e)))
                print(f"  [error] {name}: {e}", file=sys.stderr)

    if skipped:
        print(f"\nSkipped {len(skipped)} (base, dim) combinations.")
    return names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*")
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--dimensions", nargs="*")
    p.add_argument("--sample-size", type=int)
    p.add_argument("--pollution-rate", type=float)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--force", action="store_true", help="re-run cached cells")
    p.add_argument("--check", action="store_true", help="verify Ollama + models, exit")
    p.add_argument("--results-dir", type=str, help="override output directory")
    p.add_argument(
        "--metalearning", action="store_true",
        help="generate one synthetic dataset per (base, dimension, subtype) and "
             "run the matrix as (model x synthetic_dataset)",
    )
    args = p.parse_args()

    cfg = ExperimentConfig()
    if args.models: cfg.models = args.models
    if args.datasets: cfg.datasets = args.datasets
    if args.dimensions: cfg.dimensions = args.dimensions
    if args.sample_size: cfg.sample_size = args.sample_size
    if args.pollution_rate: cfg.pollution_rate = args.pollution_rate
    if args.batch_size: cfg.batch_size = args.batch_size
    if args.metalearning: cfg.metalearning = True

    probe = OllamaClient("", base_url=cfg.ollama_base_url)
    try:
        installed = probe.list_models()
    except Exception as e:
        print(f"Ollama not reachable at {cfg.ollama_base_url}: {e}", file=sys.stderr)
        print("Install: https://ollama.com/download, then: ollama serve", file=sys.stderr)
        sys.exit(1)

    print(f"Ollama OK. Installed models: {', '.join(installed) or '(none)'}")
    missing = [m for m in cfg.models if not any(m in i or i.startswith(m) for i in installed)]
    if missing:
        print("\nMissing models. Run:")
        for m in missing:
            print(f"  ollama pull {m}")
        if not args.check:
            sys.exit(2)

    if args.check:
        return

    results_dir = Path(args.results_dir) if args.results_dir else RESULTS_DIR
    matrix = ResultsMatrix(results_dir)

    if cfg.metalearning:
        print("\nMetalearning mode: materializing synthetic datasets...")
        synthetic_names = materialize_synthetic_datasets(cfg)
        if not synthetic_names:
            print("No synthetic datasets generated. Aborting.", file=sys.stderr)
            sys.exit(3)

        total = len(cfg.models) * len(synthetic_names)
        pbar = tqdm(total=total, desc="cells")
        for model in cfg.models:
            for synthetic_name in synthetic_names:
                # Cache key uses dimension recovered from disk; peek metadata cheaply.
                meta_path = synthetic_io.synthetic_dir(DATA_DIR, synthetic_name) / "metadata.json"
                dim = json.loads(meta_path.read_text())["dimension"]

                if not args.force and matrix.has(model, synthetic_name, dim):
                    pbar.update(1)
                    continue
                pbar.set_description(f"{model} / {synthetic_name}")
                t0 = time.time()
                cell_artifacts = (
                    results_dir / "artifacts"
                    / f"{_slug(model)}__{_slug(synthetic_name)}"
                )
                try:
                    payload, dimension = run_synthetic_cell(
                        model, synthetic_name, cfg, cell_artifacts,
                    )
                    payload["runtime_s"] = time.time() - t0
                    payload["artifacts_dir"] = str(cell_artifacts)
                    matrix.put(model, synthetic_name, dimension, payload)
                except Exception as e:
                    matrix.put(model, synthetic_name, dim, {
                        "error": str(e), "metrics": {},
                        "runtime_s": time.time() - t0,
                    })
                pbar.update(1)
        pbar.close()
    else:
        total = len(cfg.models) * len(cfg.datasets) * len(cfg.dimensions)
        pbar = tqdm(total=total, desc="cells")
        for model in cfg.models:
            for dataset in cfg.datasets:
                for dimension in cfg.dimensions:
                    if not args.force and matrix.has(model, dataset, dimension):
                        pbar.update(1)
                        continue
                    pbar.set_description(f"{model} / {dataset} / {dimension}")
                    t0 = time.time()
                    cell_artifacts = (
                        results_dir / "artifacts"
                        / f"{_slug(model)}__{_slug(dataset)}__{_slug(dimension)}"
                    )
                    try:
                        payload = run_cell(model, dataset, dimension, cfg, cell_artifacts)
                        payload["runtime_s"] = time.time() - t0
                        payload["artifacts_dir"] = str(cell_artifacts)
                        matrix.put(model, dataset, dimension, payload)
                    except Exception as e:
                        matrix.put(model, dataset, dimension, {
                            "error": str(e), "metrics": {},
                            "runtime_s": time.time() - t0,
                        })
                    pbar.update(1)
        pbar.close()

    df = matrix.write_matrix()
    matrix.write_report(df)
    print(f"\nWrote {matrix.matrix_path}")
    print(f"Wrote {matrix.report_path}")


if __name__ == "__main__":
    main()
